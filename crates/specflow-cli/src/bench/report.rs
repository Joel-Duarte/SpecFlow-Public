use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use specflow_core::error::{Result, SpecflowError};

use super::runner::BenchReport;

pub fn write_json_report(report: &BenchReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            SpecflowError::Storage(format!("failed to create {}: {err}", parent.display()))
        })?;
    }
    let body = serde_json::to_string_pretty(report)
        .map_err(|err| SpecflowError::Storage(format!("failed to serialize json report: {err}")))?;
    fs::write(path, body)
        .map_err(|err| SpecflowError::Storage(format!("failed to write {}: {err}", path.display())))
}

fn fmt_opt_pct(rate: Option<f64>) -> String {
    match rate {
        Some(v) => format!("{:.1}%", v * 100.0),
        None => "N/A".to_owned(),
    }
}

pub fn render_markdown_report(report: &BenchReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# SpecFlow Micro — Matrix A–G Benchmark Report\n");
    let _ = writeln!(out, "- Generated at: `{}`", report.generated_at);
    let _ = writeln!(
        out,
        "- Timing mode: `{}` (voice pipeline latencies simulated on virtual clock; middleware overhead measured via wall-clock `std::time::Instant`)",
        report.timing_mode
    );
    let _ = writeln!(
        out,
        "- Unique turns: `{}`, Runs per point: `{}`, Total trials per point: `{}`",
        report.unique_turns, report.runs_per_point, report.total_trials
    );
    let _ = writeln!(out, "- Seed: `{}`", report.seed);
    let _ = writeln!(
        out,
        "- Jitter ratio: `{:.2}`, Fault rate: `{:.2}`",
        report.jitter_ratio, report.fault_rate
    );
    let _ = writeln!(out, "- Fixtures: `{}`\n", report.fixtures.join(", "));

    let _ = writeln!(out, "## Overall Matrix Summary\n");
    let _ = writeln!(
        out,
        "| Latency (ms) | Variant | p50 (ms) | p95 (ms) | p99 (ms) | Mean (ms) | 95% CI (ms) | Delta vs A (ms) | Precision | Coverage | Spec/Redund/Wasted | Pre-EOS Disp % | Pre-EOS Done % | Pre-EOS Joins | Post-EOS Disp | Hits/Joins/Miss/L2 | MW p50/p95 (µs) | Spec Writes | Peak RSS (KiB) |"
    );
    let _ = writeln!(
        out,
        "|---:|:---:|---:|---:|---:|---:|:---:|---:|---:|---:|:---:|---:|---:|---:|---:|:---:|:---:|---:|---:|"
    );

    for s in &report.summaries {
        let _ = writeln!(
            out,
            "| {} | {} | {:.1} | {:.1} | {:.1} | {:.1} | [{:.1}, {:.1}] | {:+.1} | {} | {} | {}/{}/{} | {} | {} | {} | {} | {}/{}/{}/{} | {:.1}/{:.1} | {} | {} |",
            s.base_latency_ms,
            s.variant,
            s.overall_latency.p50_ms,
            s.overall_latency.p95_ms,
            s.overall_latency.p99_ms,
            s.overall_latency.mean_ms,
            s.overall_latency.ci95_low_ms,
            s.overall_latency.ci95_high_ms,
            s.paired_delta_vs_a_ms,
            fmt_opt_pct(s.joint_precision),
            fmt_opt_pct(s.coverage),
            s.speculative_dispatches,
            s.redundant_dispatches,
            s.wasted_calls,
            fmt_opt_pct(s.reads_dispatched_before_eos_rate),
            fmt_opt_pct(s.reads_completed_before_eos_rate),
            s.inflight_joined_pre_eos,
            s.post_eos_dispatched,
            s.cache_hits,
            s.inflight_joins,
            s.cache_misses,
            s.local_memory_hits,
            s.middleware_overhead_p50_us,
            s.middleware_overhead_p95_us,
            s.speculative_writes,
            s.peak_rss_kib,
        );
    }

    let _ = writeln!(out, "\n## Per-Category Breakdown\n");
    let _ = writeln!(
        out,
        "| Latency (ms) | Variant | Category | p50 (ms) | p95 (ms) | Delta vs A (ms) | Grounded % | Injected % |"
    );
    let _ = writeln!(out, "|---:|:---:|---|---:|---:|---:|---:|---:|");

    for s in &report.summaries {
        for (cat, cs) in &s.by_category {
            let _ = writeln!(
                out,
                "| {} | {} | `{}` | {:.1} | {:.1} | {:+.1} | {:.1}% | {:.1}% |",
                s.base_latency_ms,
                s.variant,
                cat,
                cs.latency.p50_ms,
                cs.latency.p95_ms,
                cs.paired_delta_vs_a_ms,
                cs.grounded_rate * 100.0,
                cs.injected_rate * 100.0,
            );
        }
    }

    out
}

pub fn write_markdown_report(report: &BenchReport, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|err| {
            SpecflowError::Storage(format!("failed to create {}: {err}", parent.display()))
        })?;
    }
    let body = render_markdown_report(report);
    fs::write(path, body)
        .map_err(|err| SpecflowError::Storage(format!("failed to write {}: {err}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bench::stats::{SIMULATED_TIMING_MODE, VariantSummary};

    #[test]
    fn none_rates_render_as_na_in_markdown_and_null_in_json() {
        let report = BenchReport {
            generated_at: "2026-12-04T00:00:00Z".to_owned(),
            timing_mode: SIMULATED_TIMING_MODE.to_owned(),
            unique_turns: 4,
            runs_per_point: 3,
            total_trials: 12,
            seed: 7,
            jitter_ratio: 0.0,
            fault_rate: 0.0,
            fixtures: vec!["en_core".to_owned()],
            total_turns_per_run: 4,
            summaries: vec![VariantSummary {
                variant: "A".to_owned(),
                timing_mode: SIMULATED_TIMING_MODE.to_owned(),
                base_latency_ms: 100,
                unique_turns: 4,
                runs: 3,
                total_trials: 12,
                joint_precision: None,
                coverage: None,
                reads_dispatched_before_eos_rate: None,
                reads_completed_before_eos_rate: None,
                ..VariantSummary::default()
            }],
        };

        let md = render_markdown_report(&report);
        assert!(md.contains("simulated_virtual_clock"));
        assert!(
            md.contains("Unique turns: `4`, Runs per point: `3`, Total trials per point: `12`")
        );
        assert!(md.contains("| N/A | N/A |"));

        let json_val = serde_json::to_value(&report).expect("serialize report");
        assert_eq!(json_val["timing_mode"], "simulated_virtual_clock");
        assert_eq!(json_val["unique_turns"], 4);
        assert_eq!(json_val["total_trials"], 12);
        let s0 = &json_val["summaries"][0];
        assert!(s0["joint_precision"].is_null());
        assert!(s0["coverage"].is_null());
        assert!(s0["reads_dispatched_before_eos_rate"].is_null());
        assert!(s0["reads_completed_before_eos_rate"].is_null());
    }
}
