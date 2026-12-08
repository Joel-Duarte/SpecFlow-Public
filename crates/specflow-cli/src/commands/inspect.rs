use std::path::PathBuf;

use clap::Args;
use serde::Serialize;
use specflow_core::traits::WriteLedger;
use specflow_memory::SqliteWriteLedger;

use crate::commands::{CliResult, load_config};

#[derive(Debug, Args)]
pub struct InspectArgs {
    #[arg(long)]
    pub session: String,
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true")]
    pub redact: bool,
    #[arg(long)]
    pub db: Option<PathBuf>,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
struct InspectedAction {
    action_id: String,
    tool: String,
    state: String,
    plan_hash: String,
    policy_epoch: u64,
    human_preview: String,
    canonical_args: String,
    created_at: String,
    expires_at: String,
}

#[derive(Debug, Serialize)]
struct InspectReport {
    session: String,
    redacted: bool,
    db_path: Option<String>,
    unresolved_actions: Vec<InspectedAction>,
}

pub async fn run(args: InspectArgs) -> CliResult<()> {
    let db_path = if let Some(path) = args.db {
        Some(path)
    } else if let Some(cfg_path) = args.config.as_deref() {
        load_config(cfg_path)?.memory.storage_path
    } else {
        None
    };

    let unresolved_actions = if let Some(path) = db_path.as_deref() {
        let ledger = SqliteWriteLedger::open(path)?;
        let rows = ledger.list_unresolved().await?;
        rows.into_iter()
            .map(|r| InspectedAction {
                action_id: r.action_id.0,
                tool: r.tool.0,
                state: format!("{:?}", r.state),
                plan_hash: r.plan_hash,
                policy_epoch: r.policy_epoch.0,
                human_preview: if args.redact {
                    "[REDACTED]".to_owned()
                } else {
                    r.human_preview
                },
                canonical_args: if args.redact {
                    "[REDACTED]".to_owned()
                } else {
                    r.canonical_args.as_str().to_owned()
                },
                created_at: r.created_at.to_rfc3339(),
                expires_at: r.expires_at.to_rfc3339(),
            })
            .collect()
    } else {
        Vec::new()
    };

    let report = InspectReport {
        session: args.session,
        redacted: args.redact,
        db_path: db_path.map(|p| p.display().to_string()),
        unresolved_actions,
    };

    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("Session:  {}", report.session);
    println!("Redacted: {}", report.redacted);
    println!(
        "Ledger:   {}",
        report.db_path.as_deref().unwrap_or("none (in-memory only)")
    );
    println!(
        "Unresolved write actions: {}",
        report.unresolved_actions.len()
    );
    for action in &report.unresolved_actions {
        println!(
            "  - {} tool={} state={} epoch={} hash={} preview={}",
            action.action_id,
            action.tool,
            action.state,
            action.policy_epoch,
            action.plan_hash,
            action.human_preview
        );
    }

    Ok(())
}
