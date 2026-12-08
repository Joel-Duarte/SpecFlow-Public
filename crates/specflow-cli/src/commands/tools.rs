use std::path::PathBuf;

use clap::{Args, Subcommand};
use serde::Serialize;

use crate::commands::{CliResult, load_config, load_policy, resolve_policy_path};

#[derive(Debug, Args)]
pub struct ToolsArgs {
    #[command(subcommand)]
    pub command: ToolsSubcommand,
}

#[derive(Debug, Subcommand)]
pub enum ToolsSubcommand {
    List(ToolsListArgs),
}

#[derive(Debug, Args)]
pub struct ToolsListArgs {
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub policy: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct ToolSummary {
    tool: String,
    effect: String,
    speculate: bool,
    cache: bool,
    sync: bool,
    context_injection: bool,
    max_ttl_ms: u64,
    max_parallel: usize,
    requires: Vec<String>,
}

pub fn run(args: ToolsArgs) -> CliResult<()> {
    match args.command {
        ToolsSubcommand::List(list_args) => run_list(list_args),
    }
}

fn run_list(args: ToolsListArgs) -> CliResult<()> {
    let policy_path = if let Some(p) = args.policy {
        p
    } else if let Some(cfg_path) = args.config.as_deref() {
        let cfg = load_config(cfg_path)?;
        resolve_policy_path(Some(cfg_path), &cfg.speculation.policy_file)
    } else {
        let default_local = PathBuf::from("tool-policy.toml");
        if default_local.exists() {
            default_local
        } else {
            PathBuf::from("examples/tool-policy.toml")
        }
    };

    let policy = load_policy(&policy_path)?;
    let summaries: Vec<ToolSummary> = policy
        .iter_tools()
        .map(|(id, p)| ToolSummary {
            tool: id.as_str().to_owned(),
            effect: format!("{:?}", p.effect).to_lowercase(),
            speculate: p.speculate,
            cache: p.cache,
            sync: p.sync,
            context_injection: p.context_injection,
            max_ttl_ms: p.max_ttl_ms,
            max_parallel: p.max_parallel,
            requires: p.requires.iter().cloned().collect(),
        })
        .collect();

    if args.json {
        println!("{}", serde_json::to_string_pretty(&summaries)?);
        return Ok(());
    }

    println!(
        "Policy: {} (epoch {}, {} tools)",
        policy_path.display(),
        policy.epoch().0,
        summaries.len()
    );
    println!(
        "{:<24} {:<12} {:<10} {:<6} {:<6} {:<7} {:<8} REQUIRES",
        "TOOL", "EFFECT", "SPECULATE", "CACHE", "SYNC", "INJECT", "TTL_MS"
    );
    for item in &summaries {
        let reqs = if item.requires.is_empty() {
            "-".to_owned()
        } else {
            item.requires.join(",")
        };
        println!(
            "{:<24} {:<12} {:<10} {:<6} {:<6} {:<7} {:<8} {}",
            item.tool,
            item.effect,
            item.speculate,
            item.cache,
            item.sync,
            item.context_injection,
            item.max_ttl_ms,
            reqs
        );
    }

    Ok(())
}
