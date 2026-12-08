pub mod fixture;
pub mod report;
pub mod runner;
pub mod stats;

use std::path::PathBuf;

use clap::Args;
use specflow_core::error::{Result, SpecflowError};

use self::fixture::load_fixtures;
use self::report::{render_markdown_report, write_json_report, write_markdown_report};
use self::runner::{BenchReport, BenchRunConfig, MatrixVariant, run_matrix};

#[derive(Debug, Clone, Args)]
pub struct BenchArgs {
    #[arg(long, default_value = "benchmarks/fixtures")]
    pub fixtures: PathBuf,

    #[arg(long, value_delimiter = ',', default_value = "A,B,C,D,E,F,G")]
    pub variants: Vec<String>,

    #[arg(long, value_delimiter = ',', default_value = "0,20,100,300,800,2000")]
    pub latencies: Vec<u64>,

    #[arg(long, default_value_t = 5)]
    pub runs: usize,

    #[arg(long, default_value_t = 0x5EED_CAFE_1234_5678)]
    pub seed: u64,

    #[arg(long, default_value_t = 0.10)]
    pub jitter_ratio: f64,

    #[arg(long, default_value_t = 0.0)]
    pub fault_rate: f64,

    #[arg(long)]
    pub out_json: Option<PathBuf>,

    #[arg(long)]
    pub out_md: Option<PathBuf>,
}

pub async fn run_bench(args: BenchArgs) -> Result<BenchReport> {
    if args.runs == 0 {
        return Err(SpecflowError::InvalidConfig(
            "--runs must be >= 1".to_owned(),
        ));
    }
    if args.latencies.is_empty() {
        return Err(SpecflowError::InvalidConfig(
            "--latencies must contain at least one value".to_owned(),
        ));
    }

    let mut variants = Vec::with_capacity(args.variants.len());
    for raw in &args.variants {
        variants.push(MatrixVariant::parse(raw)?);
    }
    if variants.is_empty() {
        return Err(SpecflowError::InvalidConfig(
            "--variants must contain at least one variant".to_owned(),
        ));
    }

    let fixtures = load_fixtures(&args.fixtures)?;
    let config = BenchRunConfig {
        variants,
        latencies_ms: args.latencies,
        runs: args.runs,
        seed: args.seed,
        jitter_ratio: args.jitter_ratio,
        fault_rate: args.fault_rate,
        ..BenchRunConfig::default()
    };

    let report = run_matrix(&fixtures, &config).await?;

    if let Some(json_path) = &args.out_json {
        write_json_report(&report, json_path)?;
    }
    if let Some(md_path) = &args.out_md {
        write_markdown_report(&report, md_path)?;
    }
    if args.out_json.is_none() && args.out_md.is_none() {
        println!("{}", render_markdown_report(&report));
    }

    Ok(report)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::fixture::load_fixtures;
    use super::report::render_markdown_report;
    use super::runner::{BenchRunConfig, MatrixVariant, run_matrix};
    use super::stats::{compute_distribution, percentile_sorted};

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks")
            .join("fixtures")
    }

    #[test]
    fn loads_all_three_synthetic_fixtures() {
        let fixtures = load_fixtures(&fixtures_dir()).expect("load fixtures");
        let names: Vec<&str> = fixtures.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(names, vec!["en_core", "pt_core", "security_adversarial"]);
        assert!(fixtures.iter().all(|f| !f.turns.is_empty()));
    }

    #[test]
    fn stats_percentiles_and_distribution_are_accurate() {
        let sorted = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        assert!((percentile_sorted(&sorted, 0.50) - 30.0).abs() < 1e-6);
        assert!((percentile_sorted(&sorted, 0.95) - 48.0).abs() < 1e-6);
        assert!((percentile_sorted(&sorted, 0.99) - 49.6).abs() < 1e-6);

        let dist = compute_distribution(&sorted);
        assert_eq!(dist.count, 5);
        assert!((dist.mean_ms - 30.0).abs() < 1e-6);
        assert!(dist.ci95_low_ms < dist.mean_ms);
        assert!(dist.ci95_high_ms > dist.mean_ms);
    }

    #[tokio::test]
    async fn matrix_a_through_g_executes_with_zero_speculative_writes() {
        let fixtures = load_fixtures(&fixtures_dir()).expect("load fixtures");
        let config = BenchRunConfig {
            variants: vec![
                MatrixVariant::A,
                MatrixVariant::B,
                MatrixVariant::C,
                MatrixVariant::D,
                MatrixVariant::E,
                MatrixVariant::F,
                MatrixVariant::G,
            ],
            latencies_ms: vec![300],
            runs: 2,
            seed: 42,
            jitter_ratio: 0.0,
            fault_rate: 0.0,
            ..BenchRunConfig::default()
        };

        let report = run_matrix(&fixtures, &config).await.expect("run matrix");
        assert_eq!(report.summaries.len(), 7);

        for summary in &report.summaries {
            assert_eq!(
                summary.speculative_writes, 0,
                "variant {} must never dispatch speculative writes",
                summary.variant
            );
        }

        let summary_g = report
            .summaries
            .iter()
            .find(|s| s.variant == "G")
            .expect("variant G");
        assert!(summary_g.prepared_writes > 0);
        assert!(summary_g.authorized_commits > 0);

        let md = render_markdown_report(&report);
        assert!(md.contains("## Overall Matrix Summary"));
        assert!(md.contains("## Per-Category Breakdown"));
    }
}
