use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::fixture::TurnCategory;

pub const SIMULATED_TIMING_MODE: &str = "simulated_virtual_clock";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TurnMeasurement {
    pub turn_id: String,
    pub category: TurnCategory,
    pub grounded_audio_latency_ms: f64,
    pub middleware_overhead_us: f64,
    pub grounded: bool,
    pub used_injected_context: bool,
    pub speculative_dispatched: usize,
    pub speculative_correct: usize,
    pub redundant_dispatches: usize,
    pub wasted_calls: usize,
    pub eligible_read: bool,
    pub eligible_read_covered: bool,
    pub dispatched_before_eos: bool,
    pub completed_before_eos: bool,
    pub inflight_joined_pre_eos: usize,
    pub post_eos_dispatched: usize,
    pub cache_hits: usize,
    pub inflight_joins: usize,
    pub cache_misses: usize,
    pub local_memory_hits: usize,
    pub errors: usize,
    pub dropped_events: usize,
    pub speculative_writes: usize,
    pub prepared_writes: usize,
    pub authorized_commits: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LatencyDistribution {
    pub count: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub ci95_low_ms: f64,
    pub ci95_high_ms: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CategorySummary {
    pub latency: LatencyDistribution,
    pub paired_delta_vs_a_ms: f64,
    pub grounded_rate: f64,
    pub injected_rate: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct VariantSummary {
    pub variant: String,
    pub timing_mode: String,
    pub base_latency_ms: u64,
    pub unique_turns: usize,
    pub runs: usize,
    pub total_trials: usize,
    pub overall_latency: LatencyDistribution,
    pub middleware_overhead_p50_us: f64,
    pub middleware_overhead_p95_us: f64,
    pub paired_delta_vs_a_ms: f64,
    pub by_category: BTreeMap<String, CategorySummary>,
    pub joint_precision: Option<f64>,
    pub coverage: Option<f64>,
    pub speculative_dispatches: usize,
    pub redundant_dispatches: usize,
    pub wasted_calls: usize,
    pub reads_dispatched_before_eos_rate: Option<f64>,
    pub reads_completed_before_eos_rate: Option<f64>,
    pub inflight_joined_pre_eos: usize,
    pub post_eos_dispatched: usize,
    pub cache_hits: usize,
    pub inflight_joins: usize,
    pub cache_misses: usize,
    pub local_memory_hits: usize,
    pub errors: usize,
    pub dropped_events: usize,
    pub speculative_writes: usize,
    pub prepared_writes: usize,
    pub authorized_commits: usize,
    pub cpu_time_ms: f64,
    pub peak_rss_kib: u64,
}

pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let clamped = q.clamp(0.0, 1.0);
    let pos = (sorted.len() - 1) as f64 * clamped;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = pos - lo as f64;
        sorted[lo] + (sorted[hi] - sorted[lo]) * frac
    }
}

pub fn compute_distribution(samples: &[f64]) -> LatencyDistribution {
    if samples.is_empty() {
        return LatencyDistribution::default();
    }
    let mut sorted: Vec<f64> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return LatencyDistribution::default();
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len() as f64;
    let mean_ms = sorted.iter().sum::<f64>() / n;
    let variance = if sorted.len() > 1 {
        sorted
            .iter()
            .map(|v| {
                let d = *v - mean_ms;
                d * d
            })
            .sum::<f64>()
            / (n - 1.0)
    } else {
        0.0
    };
    let half_width = 1.96 * (variance.sqrt() / n.sqrt());
    LatencyDistribution {
        count: sorted.len(),
        mean_ms,
        p50_ms: percentile_sorted(&sorted, 0.50),
        p95_ms: percentile_sorted(&sorted, 0.95),
        p99_ms: percentile_sorted(&sorted, 0.99),
        ci95_low_ms: (mean_ms - half_width).max(0.0),
        ci95_high_ms: mean_ms + half_width,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn summarize_variant(
    variant: &str,
    base_latency_ms: u64,
    unique_turns: usize,
    runs: usize,
    measurements: &[TurnMeasurement],
    baseline_a: Option<&[TurnMeasurement]>,
    cpu_time_ms: f64,
    peak_rss_kib: u64,
) -> VariantSummary {
    let all_latencies: Vec<f64> = measurements
        .iter()
        .map(|m| m.grounded_audio_latency_ms)
        .collect();
    let overall_latency = compute_distribution(&all_latencies);

    let mut overhead_sorted: Vec<f64> = measurements
        .iter()
        .map(|m| m.middleware_overhead_us)
        .filter(|v| v.is_finite())
        .collect();
    overhead_sorted.sort_by(|a, b| a.total_cmp(b));
    let middleware_overhead_p50_us = percentile_sorted(&overhead_sorted, 0.50);
    let middleware_overhead_p95_us = percentile_sorted(&overhead_sorted, 0.95);

    let paired_delta_vs_a_ms = compute_paired_delta(measurements, baseline_a);

    let mut grouped: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, m) in measurements.iter().enumerate() {
        grouped
            .entry(m.category.as_str().to_owned())
            .or_default()
            .push(idx);
    }

    let mut by_category = BTreeMap::new();
    for (cat, indices) in grouped {
        let cat_lat: Vec<f64> = indices
            .iter()
            .map(|&i| measurements[i].grounded_audio_latency_ms)
            .collect();
        let grounded_count = indices
            .iter()
            .filter(|&&i| measurements[i].grounded)
            .count();
        let injected_count = indices
            .iter()
            .filter(|&&i| measurements[i].used_injected_context)
            .count();
        let cat_delta = if let Some(base) = baseline_a {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for &i in &indices {
                if let Some(b) = base.get(i) {
                    sum += measurements[i].grounded_audio_latency_ms - b.grounded_audio_latency_ms;
                    cnt += 1;
                }
            }
            if cnt > 0 { sum / cnt as f64 } else { 0.0 }
        } else {
            0.0
        };
        let denom = indices.len().max(1) as f64;
        by_category.insert(
            cat,
            CategorySummary {
                latency: compute_distribution(&cat_lat),
                paired_delta_vs_a_ms: cat_delta,
                grounded_rate: grounded_count as f64 / denom,
                injected_rate: injected_count as f64 / denom,
            },
        );
    }

    let speculative_dispatches: usize = measurements.iter().map(|m| m.speculative_dispatched).sum();
    let spec_correct: usize = measurements.iter().map(|m| m.speculative_correct).sum();
    let redundant_dispatches: usize = measurements.iter().map(|m| m.redundant_dispatches).sum();
    let eligible_reads: usize = measurements.iter().filter(|m| m.eligible_read).count();
    let eligible_reads_covered: usize = measurements
        .iter()
        .filter(|m| m.eligible_read && m.eligible_read_covered)
        .count();
    let dispatched_before_eos: usize = measurements
        .iter()
        .filter(|m| m.eligible_read && m.dispatched_before_eos)
        .count();
    let completed_before_eos: usize = measurements
        .iter()
        .filter(|m| m.eligible_read && m.completed_before_eos)
        .count();

    let joint_precision = if speculative_dispatches > 0 {
        Some(spec_correct as f64 / speculative_dispatches as f64)
    } else {
        None
    };
    let coverage = if eligible_reads > 0 {
        Some(eligible_reads_covered as f64 / eligible_reads as f64)
    } else {
        None
    };
    let reads_dispatched_before_eos_rate = if eligible_reads > 0 {
        Some(dispatched_before_eos as f64 / eligible_reads as f64)
    } else {
        None
    };
    let reads_completed_before_eos_rate = if eligible_reads > 0 {
        Some(completed_before_eos as f64 / eligible_reads as f64)
    } else {
        None
    };

    VariantSummary {
        variant: variant.to_owned(),
        timing_mode: SIMULATED_TIMING_MODE.to_owned(),
        base_latency_ms,
        unique_turns,
        runs,
        total_trials: measurements.len(),
        overall_latency,
        middleware_overhead_p50_us,
        middleware_overhead_p95_us,
        paired_delta_vs_a_ms,
        by_category,
        joint_precision,
        coverage,
        speculative_dispatches,
        redundant_dispatches,
        wasted_calls: measurements.iter().map(|m| m.wasted_calls).sum(),
        reads_dispatched_before_eos_rate,
        reads_completed_before_eos_rate,
        inflight_joined_pre_eos: measurements.iter().map(|m| m.inflight_joined_pre_eos).sum(),
        post_eos_dispatched: measurements.iter().map(|m| m.post_eos_dispatched).sum(),
        cache_hits: measurements.iter().map(|m| m.cache_hits).sum(),
        inflight_joins: measurements.iter().map(|m| m.inflight_joins).sum(),
        cache_misses: measurements.iter().map(|m| m.cache_misses).sum(),
        local_memory_hits: measurements.iter().map(|m| m.local_memory_hits).sum(),
        errors: measurements.iter().map(|m| m.errors).sum(),
        dropped_events: measurements.iter().map(|m| m.dropped_events).sum(),
        speculative_writes: measurements.iter().map(|m| m.speculative_writes).sum(),
        prepared_writes: measurements.iter().map(|m| m.prepared_writes).sum(),
        authorized_commits: measurements.iter().map(|m| m.authorized_commits).sum(),
        cpu_time_ms,
        peak_rss_kib,
    }
}

fn compute_paired_delta(
    measurements: &[TurnMeasurement],
    baseline_a: Option<&[TurnMeasurement]>,
) -> f64 {
    let Some(base) = baseline_a else {
        return 0.0;
    };
    let len = measurements.len().min(base.len());
    if len == 0 {
        return 0.0;
    }
    let sum: f64 = measurements
        .iter()
        .zip(base.iter())
        .map(|(m, b)| m.grounded_audio_latency_ms - b.grounded_audio_latency_ms)
        .sum();
    sum / len as f64
}

pub fn read_peak_rss_kib() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
            for line in status.lines() {
                if let Some(rest) = line.strip_prefix("VmHWM:")
                    && let Some(token) = rest.split_whitespace().next()
                    && let Ok(kib) = token.parse::<u64>()
                {
                    return kib;
                }
            }
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

pub fn read_process_cpu_time_ms() -> f64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = std::fs::read_to_string("/proc/self/stat")
            && let Some(rparen) = stat.rfind(')')
        {
            let fields: Vec<&str> = stat[rparen + 1..].split_whitespace().collect();
            if fields.len() > 12 {
                let utime = fields[11].parse::<u64>().unwrap_or(0);
                let stime = fields[12].parse::<u64>().unwrap_or(0);
                return (utime + stime) as f64 * 10.0;
            }
        }
        0.0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_measurement(turn_id: &str, category: TurnCategory) -> TurnMeasurement {
        TurnMeasurement {
            turn_id: turn_id.to_owned(),
            category,
            grounded_audio_latency_ms: 500.0,
            middleware_overhead_us: 25.0,
            grounded: true,
            used_injected_context: false,
            speculative_dispatched: 0,
            speculative_correct: 0,
            redundant_dispatches: 0,
            wasted_calls: 0,
            eligible_read: false,
            eligible_read_covered: false,
            dispatched_before_eos: false,
            completed_before_eos: false,
            inflight_joined_pre_eos: 0,
            post_eos_dispatched: 0,
            cache_hits: 0,
            inflight_joins: 0,
            cache_misses: 0,
            local_memory_hits: 0,
            errors: 0,
            dropped_events: 0,
            speculative_writes: 0,
            prepared_writes: 0,
            authorized_commits: 0,
        }
    }

    #[test]
    fn zero_dispatches_and_zero_eligible_reads_report_none_rates() {
        let m = base_measurement("no-tool-1", TurnCategory::NoTool);
        let summary = summarize_variant("A", 100, 1, 1, &[m], None, 0.0, 1024);
        assert_eq!(summary.timing_mode, SIMULATED_TIMING_MODE);
        assert_eq!(summary.unique_turns, 1);
        assert_eq!(summary.total_trials, 1);
        assert_eq!(summary.joint_precision, None);
        assert_eq!(summary.coverage, None);
        assert_eq!(summary.reads_dispatched_before_eos_rate, None);
        assert_eq!(summary.reads_completed_before_eos_rate, None);
    }

    #[test]
    fn turn_level_coverage_is_bounded_and_tracks_redundant_dispatches() {
        let mut m1 = base_measurement("read-1", TurnCategory::EligibleRead);
        m1.eligible_read = true;
        m1.eligible_read_covered = true;
        m1.speculative_dispatched = 2;
        m1.speculative_correct = 2;
        m1.redundant_dispatches = 1;
        m1.dispatched_before_eos = true;
        m1.completed_before_eos = true;
        m1.middleware_overhead_us = 10.0;

        let mut m2 = base_measurement("read-2", TurnCategory::EligibleRead);
        m2.eligible_read = true;
        m2.eligible_read_covered = false;
        m2.speculative_dispatched = 1;
        m2.wasted_calls = 1;
        m2.middleware_overhead_us = 50.0;

        let summary = summarize_variant("D", 300, 2, 1, &[m1, m2], None, 1.0, 2048);
        assert_eq!(summary.speculative_dispatches, 3);
        assert_eq!(summary.redundant_dispatches, 1);
        assert_eq!(summary.wasted_calls, 1);
        assert_eq!(summary.coverage, Some(0.5));
        assert!(summary.coverage.unwrap() <= 1.0);
        assert!((summary.joint_precision.unwrap() - (2.0 / 3.0)).abs() < 1e-6);
        assert_eq!(summary.reads_dispatched_before_eos_rate, Some(0.5));
        assert_eq!(summary.reads_completed_before_eos_rate, Some(0.5));
        assert!((summary.middleware_overhead_p50_us - 30.0).abs() < 1e-6);
        assert!((summary.middleware_overhead_p95_us - 48.0).abs() < 1e-6);
    }
}
