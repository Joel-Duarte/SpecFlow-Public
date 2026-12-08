use std::path::PathBuf;

use clap::Args;
use specflow_core::predict::eval::{
    EvalConfig, EvalDataset, evaluate_default_benchmark, evaluate_predictor,
};
use specflow_core::predict::trainer::TrainConfig;

use crate::commands::{CliError, CliResult};

#[derive(Debug, Args)]
pub struct EvalPredictorArgs {
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, default_value_t = 40)]
    pub epochs: usize,
    #[arg(long, default_value_t = 0.45)]
    pub threshold: f32,
    #[arg(long)]
    pub dataset: Option<PathBuf>,
    #[arg(long)]
    pub out_json: Option<PathBuf>,
    #[arg(long)]
    pub out_md: Option<PathBuf>,
}

pub fn run(args: EvalPredictorArgs) -> CliResult<()> {
    if !(0.0..=1.0).contains(&args.threshold) {
        return Err(CliError::Message(format!(
            "--threshold must be in [0.0, 1.0], got {}",
            args.threshold
        )));
    }

    let config = EvalConfig {
        train_config: TrainConfig {
            seed: args.seed,
            epochs: args.epochs,
            ..TrainConfig::default()
        },
        speculation_threshold: args.threshold,
        ..EvalConfig::default()
    };

    let report = match &args.dataset {
        Some(path) => {
            let raw = std::fs::read_to_string(path)?;
            let dataset = EvalDataset::from_json_str(&raw)?;
            evaluate_predictor(&dataset, &config).map_err(CliError::Message)?
        }
        None => evaluate_default_benchmark(&config).map_err(CliError::Message)?,
    };

    let json_body = report.to_json_pretty()?;
    let md_body = report.to_markdown();

    if let Some(json_path) = &args.out_json {
        if let Some(parent) = json_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(json_path, &json_body)?;
        println!(
            "Saved predictor eval JSON report to {} ({} bytes)",
            json_path.display(),
            json_body.len()
        );
    }

    if let Some(md_path) = &args.out_md {
        if let Some(parent) = md_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(md_path, &md_body)?;
        println!(
            "Saved predictor eval Markdown report to {} ({} bytes)",
            md_path.display(),
            md_body.len()
        );
    }

    if args.out_json.is_none() && args.out_md.is_none() {
        print!("{md_body}");
    } else {
        println!(
            "Eval complete: seed={} threshold={:.2} leakage_verified={} splits=({}/{}/{}/{})",
            report.seed,
            report.speculation_threshold,
            report.leakage_verified,
            report.split_counts.train,
            report.split_counts.val,
            report.split_counts.held_out_test,
            report.split_counts.unseen_tools
        );
    }

    Ok(())
}
