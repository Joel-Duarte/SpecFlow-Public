mod bench;
mod commands;
mod fast_path_templates;
mod sidecar_ipc;
mod trace_output;

use clap::{Parser, Subcommand};
use tracing_subscriber::EnvFilter;

use crate::bench::BenchArgs;
use crate::commands::CliResult;
use crate::commands::doctor::DoctorArgs;
use crate::commands::eval_predictor::EvalPredictorArgs;
use crate::commands::inspect::InspectArgs;
use crate::commands::mock_server::MockServerArgs;
use crate::commands::serve::ServeArgs;
use crate::commands::tools::ToolsArgs;
use crate::commands::train::TrainL1Args;

#[derive(Debug, Parser)]
#[command(
    name = "specflow",
    version,
    about = "SpecFlow Micro CLI and sidecar daemon"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    Serve(Box<ServeArgs>),
    MockServer(MockServerArgs),
    EvalPredictor(EvalPredictorArgs),
    Doctor(DoctorArgs),
    Tools(ToolsArgs),
    Inspect(InspectArgs),
    TraceView(trace_output::TraceViewArgs),
    TrainL1(TrainL1Args),
    Bench(BenchArgs),
}

#[tokio::main]
async fn main() {
    init_tracing();
    let cli = Cli::parse();
    if let Err(err) = dispatch(cli).await {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

async fn dispatch(cli: Cli) -> CliResult<()> {
    match cli.command {
        Command::Serve(args) => commands::serve::run(*args).await,
        Command::MockServer(args) => commands::mock_server::run(args).await,
        Command::EvalPredictor(args) => commands::eval_predictor::run(args),
        Command::Doctor(args) => commands::doctor::run(args).await,
        Command::Tools(args) => commands::tools::run(args),
        Command::Inspect(args) => commands::inspect::run(args).await,
        Command::TraceView(args) => trace_output::view(args),
        Command::TrainL1(args) => commands::train::run(args),
        Command::Bench(args) => {
            bench::run_bench(args).await?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use clap::Parser;
    use specflow_core::config::SpecflowConfig;
    use specflow_core::policy::PolicyEngine;

    use super::*;
    use crate::commands::doctor::DeviceArg;
    use crate::commands::tools::ToolsSubcommand;

    #[test]
    fn cli_parses_all_subcommands() {
        let cli = Cli::try_parse_from(["specflow", "doctor", "--device", "cpu"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Doctor(DoctorArgs {
                device: DeviceArg::Cpu,
                ..
            })
        ));

        let cli = Cli::try_parse_from(["specflow", "tools", "list"]).unwrap();
        assert!(matches!(
            cli.command,
            Command::Tools(ToolsArgs {
                command: ToolsSubcommand::List(_)
            })
        ));

        let cli =
            Cli::try_parse_from(["specflow", "inspect", "--session", "demo", "--redact"]).unwrap();
        assert!(matches!(cli.command, Command::Inspect(_)));

        let cli =
            Cli::try_parse_from(["specflow", "train-l1", "--output", "out/weights.json"]).unwrap();
        assert!(matches!(cli.command, Command::TrainL1(_)));

        let cli = Cli::try_parse_from([
            "specflow",
            "serve",
            "--config",
            "examples/specflow.toml",
            "--mode",
            "inject",
            "--mcp-bind",
            "127.0.0.1:8787",
            "--upstream-http",
            "http://127.0.0.1:8790/mcp",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Serve(_)));

        let cli = Cli::try_parse_from([
            "specflow",
            "mock-server",
            "--bind",
            "127.0.0.1:8790",
            "--proxy-bind",
            "127.0.0.1:8791",
            "--seed",
            "99",
            "--latency-profile",
            "heavy-tailed",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::MockServer(_)));

        let cli = Cli::try_parse_from([
            "specflow",
            "eval-predictor",
            "--seed",
            "7",
            "--threshold",
            "0.5",
            "--out-json",
            "out/eval.json",
            "--out-md",
            "out/eval.md",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::EvalPredictor(_)));

        let cli = Cli::try_parse_from([
            "specflow",
            "bench",
            "--variants",
            "A,C",
            "--latencies",
            "0,100",
            "--runs",
            "1",
        ])
        .unwrap();
        assert!(matches!(cli.command, Command::Bench(_)));
    }

    #[test]
    fn examples_toml_files_validate_cleanly() {
        let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root")
            .to_path_buf();

        let cfg_raw = std::fs::read_to_string(workspace_root.join("examples/specflow.toml"))
            .expect("read examples/specflow.toml");
        let cfg = SpecflowConfig::from_toml_str(&cfg_raw).expect("valid examples/specflow.toml");
        assert_eq!(
            cfg.speculation.policy_file,
            PathBuf::from("tool-policy.toml")
        );

        let pol_raw = std::fs::read_to_string(workspace_root.join("examples/tool-policy.toml"))
            .expect("read examples/tool-policy.toml");
        let pol = PolicyEngine::from_toml_str(&pol_raw).expect("valid examples/tool-policy.toml");
        assert_eq!(pol.iter_tools().count(), 3);
    }
}
