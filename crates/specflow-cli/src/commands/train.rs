use std::path::PathBuf;

use clap::Args;
use specflow_core::predict::trainer::{TrainConfig, train_l1_model};

use crate::commands::CliResult;

#[derive(Debug, Args)]
pub struct TrainL1Args {
    #[arg(long)]
    pub output: PathBuf,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, default_value_t = 40)]
    pub epochs: usize,
}

pub fn run(args: TrainL1Args) -> CliResult<()> {
    let config = TrainConfig {
        seed: args.seed,
        epochs: args.epochs,
        ..TrainConfig::default()
    };
    let report = train_l1_model(&config);

    if let Some(parent) = args.output.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let encoded = serde_json::to_vec(&report.weights)?;
    std::fs::write(&args.output, &encoded)?;

    let m = &report.metrics;
    println!(
        "Saved L1 weights to {} ({} bytes)",
        args.output.display(),
        encoded.len()
    );
    println!("  train_examples: {}", m.train_examples);
    println!("  val_examples:   {}", m.val_examples);
    println!("  top1_precision: {:.4}", m.top1_accuracy);
    println!("  top2_recall:    {:.4}", m.top2_recall);
    println!("  brier_score:    {:.4}", m.brier_score);
    println!("  ece:            {:.4}", m.ece);
    println!("  temperature:    {:.2}", m.temperature);
    println!(
        "  val_nll:        {:.4} -> {:.4}",
        m.nll_before_cal, m.nll_after_cal
    );

    Ok(())
}
