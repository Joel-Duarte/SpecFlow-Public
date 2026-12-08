from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from specflow_lab.evaluator import aggregate_pass_k

PRODUCTION_VARIANTS: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "F-Fast-Template", "G")
ORACLE_VARIANT = "Oracle"

VARIANT_LABELS: dict[str, str] = {
    "A": "A (Baseline — direct MCP, SpecFlow off)",
    "B": "B (Observe — telemetry overhead only)",
    "C": "C (CacheOnly — exact caching & coalescing)",
    "D": "D (Transparent — speculative reads)",
    "E": "E (Memory/L2 — D + synchronized SQLite L2)",
    "F": "F (Inject — E + verified context injection)",
    "F-Fast-Template": "F-Fast-Template (F + opt-in zero-LLM fast path)",
    "G": "G (Prepared Writes — F + write prepare/authorize)",
    "Oracle": "Oracle [EXPERIMENTAL UPPER BOUND — NOT PRODUCTION]",
}


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 3)


def summarize_distribution(values: list[float]) -> dict[str, Any]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "min": None, "max": None}
    return {
        "n": len(clean),
        "mean": round(statistics.fmean(clean), 3),
        "p50": percentile(clean, 50.0),
        "p95": percentile(clean, 95.0),
        "p99": percentile(clean, 99.0),
        "min": round(min(clean), 3),
        "max": round(max(clean), 3),
    }


def paired_delta_ci(
    deltas: list[float],
    *,
    confidence: float = 0.95,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    clean = [float(d) for d in deltas if d is not None and math.isfinite(float(d))]
    n = len(clean)
    if n == 0:
        return {
            "paired_n": 0,
            "mean_delta": None,
            "median_delta": None,
            "ci_low": None,
            "ci_high": None,
            "confidence": confidence,
        }
    mean_d = statistics.fmean(clean)
    med_d = statistics.median(clean)
    if n == 1:
        return {
            "paired_n": 1,
            "mean_delta": round(mean_d, 3),
            "median_delta": round(med_d, 3),
            "ci_low": round(mean_d, 3),
            "ci_high": round(mean_d, 3),
            "confidence": confidence,
        }

    arr = np.asarray(clean, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = arr[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    lo, hi = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "paired_n": n,
        "mean_delta": round(float(mean_d), 3),
        "median_delta": round(float(med_d), 3),
        "ci_low": round(float(lo), 3),
        "ci_high": round(float(hi), 3),
        "confidence": confidence,
    }


def _classify_audio_source(record: dict[str, Any]) -> str:
    explicit = record.get("audio_source")
    if explicit in ("synthetic", "real_human"):
        return str(explicit)
    split = str(record.get("split", "")).lower()
    if "real_human" in split or split.startswith("slurp") or split.startswith("fdb"):
        return "real_human"
    return "synthetic"


def _classify_condition_group(record: dict[str, Any]) -> str:
    cond = str(record.get("acoustic_condition", "clean") or "clean").lower()
    return "clean" if cond == "clean" else "degraded"


def _classify_replay_mode(record: dict[str, Any]) -> str:
    explicit = record.get("replay_mode")
    if explicit in ("fixed_replay", "branching_conversation"):
        return str(explicit)
    rk = str(record.get("replay_kind", "single_turn")).lower()
    return "branching_conversation" if rk == "branching" else "fixed_replay"


def _classify_suite_kind(record: dict[str, Any]) -> str:
    explicit = record.get("suite_kind")
    if explicit in ("clean_perf", "fault_chaos"):
        return str(explicit)
    if record.get("fault_name") or record.get("fault_profile"):
        return "fault_chaos"
    return "clean_perf"


def _classify_cache_state(record: dict[str, Any]) -> str:
    cs = str(record.get("cache_state", "cold") or "cold").lower()
    return "warm" if cs == "warm" else "cold"


def _metric(rec: dict[str, Any], key: str) -> float | None:
    val = rec.get(key)
    if val is None and isinstance(rec.get("metrics"), dict):
        val = rec["metrics"].get(key)
    if val is None and isinstance(rec.get("verdict"), dict):
        val = rec["verdict"].get(key)
    if val is None:
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _summarize_variant_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    unique_scenarios = sorted({str(r.get("scenario_id", "")) for r in records if r.get("scenario_id")})
    total_trials = len(records)

    scenario_outcomes: dict[str, list[bool]] = {}
    passed_count = 0
    error_count = 0
    timeout_count = 0
    abstain_count = 0
    layer_counts: dict[str, int] = {"L0": 0, "L1": 0, "L2": 0, "ABSTAIN": 0}
    spec_writes_total = 0
    deadline_misses_total = 0
    context_injected_count = 0
    tool_eliminated_count = 0
    spec_dispatched_total = 0
    spec_useful_total = 0

    for r in records:
        verdict = r.get("verdict") or {}
        passed = bool(verdict.get("passed", False))
        layer = str(verdict.get("layer", "ABSTAIN"))
        if layer in layer_counts:
            layer_counts[layer] += 1
        if layer == "ABSTAIN":
            abstain_count += 1
        if passed:
            passed_count += 1
        if r.get("timed_out"):
            timeout_count += 1
        if r.get("error"):
            error_count += 1

        sid = str(r.get("scenario_id", "unknown"))
        scenario_outcomes.setdefault(sid, []).append(passed)

        stats = r.get("sidecar_stats") or {}
        spec_writes_total += int(stats.get("speculative_writes", 0) or 0)
        spec_dispatched_total += int(stats.get("speculative_dispatches", 0) or 0)
        spec_useful_total += int(stats.get("speculative_hits", 0) or 0)
        deadline_misses_total += int(r.get("audio_deadline_misses", 0) or 0)
        if r.get("context_injected"):
            context_injected_count += 1
        if r.get("tool_call_eliminated"):
            tool_eliminated_count += 1

    pass_k = aggregate_pass_k(scenario_outcomes, ks=(1, 2, 3))
    amplification = (
        round(spec_dispatched_total / max(1, total_trials), 4)
        if total_trials > 0
        else 0.0
    )

    success_meaningful_vals: list[float] = []
    failed_response_vals: list[float] = []
    for r in records:
        verdict = r.get("verdict") or {}
        is_passed = bool(verdict.get("passed", False))
        if is_passed:
            mv = _metric(r, "meaningful_answer_ms")
            if mv is not None and mv > 0.0:
                success_meaningful_vals.append(mv)
        else:
            fv = _metric(r, "actual_eos_to_first_audio_ms")
            if fv is not None and fv >= 0.0:
                failed_response_vals.append(fv)

    deadlines_ms = (500, 1000, 1500, 2000, 3000)
    success_within_deadline: dict[str, float] = {}
    for dl in deadlines_ms:
        ok_within = sum(1 for v in success_meaningful_vals if v <= dl)
        success_within_deadline[f"le_{dl}ms"] = round(ok_within / total_trials, 4) if total_trials else 0.0

    return {
        "unique_scenarios": len(unique_scenarios),
        "total_trials": total_trials,
        "passed_trials": passed_count,
        "failed_trials": total_trials - passed_count,
        "task_completion_rate": round(passed_count / total_trials, 4) if total_trials else 0.0,
        "success_within_deadline": success_within_deadline,
        "error_count": error_count,
        "timeout_count": timeout_count,
        "abstain_count": abstain_count,
        "pass_at_k": pass_k["pass_at_k"],
        "pass_hat_k": pass_k["pass_hat_k"],
        "evaluator_layers": layer_counts,
        "speculative_writes": spec_writes_total,
        "speculative_dispatches": spec_dispatched_total,
        "speculative_hits": spec_useful_total,
        "speculative_amplification": amplification,
        "context_injected_rate": round(context_injected_count / total_trials, 4) if total_trials else 0.0,
        "tool_call_eliminated_rate": round(tool_eliminated_count / total_trials, 4) if total_trials else 0.0,
        "audio_deadline_misses": deadline_misses_total,
        "latency_ms": {
            "actual_eos_to_first_audio_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "actual_eos_to_first_audio_ms")) is not None and v >= 0.0]
            ),
            "meaningful_answer_ms": summarize_distribution(success_meaningful_vals),
            "failed_response_ms": summarize_distribution(failed_response_vals),
            "actual_eos_to_first_token_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "actual_eos_to_first_token_ms")) is not None]
            ),
            "eos_to_first_audio_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "eos_to_first_audio_ms")) is not None]
            ),
            "endpointing_delay_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "endpointing_delay_ms")) is not None]
            ),
            "llm_ttft_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "llm_ttft_ms")) is not None]
            ),
            "tts_ttfa_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "tts_ttfa_ms")) is not None]
            ),
            "context_verify_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "context_verify_ms")) is not None]
            ),
            "interruption_stop_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "interruption_stop_ms")) is not None]
            ),
            "recovery_ms": summarize_distribution(
                [v for r in records if (v := _metric(r, "recovery_ms")) is not None]
            ),
        },
        "tts_asr_wer": summarize_distribution(
            [v for r in records if (v := _metric(r, "tts_asr_wer")) is not None]
        ),
        "resources": {
            "cpu_pct": summarize_distribution(
                [v for r in records if (v := _metric(r, "cpu_pct")) is not None]
            ),
            "peak_rss_mib": summarize_distribution(
                [v for r in records if (v := _metric(r, "peak_rss_mib")) is not None]
            ),
            "steady_rss_mib": summarize_distribution(
                [v for r in records if (v := _metric(r, "steady_rss_mib")) is not None]
            ),
            "delta_vram_mib": summarize_distribution(
                [v for r in records if (v := _metric(r, "delta_vram_mib")) is not None]
            ),
        },
    }


def _compute_paired_deltas_vs_baseline(
    records: list[dict[str, Any]],
    *,
    baseline_variant: str = "A",
) -> dict[str, dict[str, Any]]:
    """Scenario-level paired deltas (aggregates repeated trials per unique scenario first)."""
    scenario_key_fields = ("scenario_id", "cache_state", "fault_name", "acoustic_condition")
    by_variant: dict[str, dict[tuple[Any, ...], list[dict[str, Any]]]] = {}
    for r in records:
        v = str(r.get("variant", "A"))
        sk = tuple(r.get(k) for k in scenario_key_fields)
        by_variant.setdefault(v, {}).setdefault(sk, []).append(r)

    base_map = by_variant.get(baseline_variant, {})
    if not base_map:
        return {}

    metrics_to_pair = (
        "meaningful_answer_ms",
        "actual_eos_to_first_audio_ms",
        "actual_eos_to_first_token_ms",
    )

    def _agg_metric(recs: list[dict[str, Any]], metric: str) -> float | None:
        vals: list[float] = []
        for rec in recs:
            if metric == "meaningful_answer_ms":
                if not bool((rec.get("verdict") or {}).get("passed", False)):
                    continue
                val = _metric(rec, metric)
                if val is not None and val > 0.0:
                    vals.append(val)
            else:
                val = _metric(rec, metric)
                if val is not None and val >= 0.0:
                    vals.append(val)
        return statistics.fmean(vals) if vals else None

    out: dict[str, dict[str, Any]] = {}
    for variant, v_map in sorted(by_variant.items()):
        if variant == baseline_variant:
            continue
        metric_deltas: dict[str, Any] = {}
        for m in metrics_to_pair:
            deltas: list[float] = []
            for sk, base_recs in base_map.items():
                other_recs = v_map.get(sk)
                if not other_recs:
                    continue
                bv = _agg_metric(base_recs, m)
                ov = _agg_metric(other_recs, m)
                if bv is not None and ov is not None:
                    deltas.append(ov - bv)
            metric_deltas[m] = paired_delta_ci(deltas)
        out[variant] = metric_deltas
    return out


def _group_and_summarize(records: list[dict[str, Any]], key_fn: Any) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        k = str(key_fn(r))
        buckets.setdefault(k, []).append(r)

    result: dict[str, Any] = {}
    for slice_name, slice_recs in sorted(buckets.items()):
        by_var: dict[str, list[dict[str, Any]]] = {}
        for r in slice_recs:
            by_var.setdefault(str(r.get("variant", "A")), []).append(r)
        result[slice_name] = {
            "unique_scenarios": len({str(r.get("scenario_id", "")) for r in slice_recs}),
            "total_trials": len(slice_recs),
            "variants": {
                v: _summarize_variant_records(recs) for v, recs in sorted(by_var.items())
            },
            "paired_deltas_vs_A": _compute_paired_deltas_vs_baseline(slice_recs),
        }
    return result


def build_comparative_report(run_data: dict[str, Any]) -> dict[str, Any]:
    records: list[dict[str, Any]] = list(run_data.get("records", []))
    metadata = dict(run_data.get("metadata", {}))
    calibration = run_data.get("calibration")
    concurrent_results = run_data.get("concurrent_throughput")
    fault_summaries = run_data.get("fault_suites")

    prod_records = [r for r in records if str(r.get("variant")) != ORACLE_VARIANT]
    oracle_records = [r for r in records if str(r.get("variant")) == ORACLE_VARIANT]

    overall_by_variant: dict[str, Any] = {}
    for v in PRODUCTION_VARIANTS:
        vrecs = [r for r in prod_records if str(r.get("variant")) == v]
        if vrecs:
            overall_by_variant[v] = _summarize_variant_records(vrecs)
    extra_vars = sorted({str(r.get("variant")) for r in prod_records} - set(PRODUCTION_VARIANTS))
    for v in extra_vars:
        overall_by_variant[v] = _summarize_variant_records([r for r in prod_records if str(r.get("variant")) == v])

    oracle_section: dict[str, Any] | None = None
    if oracle_records:
        oracle_paired = _compute_paired_deltas_vs_baseline(
            [r for r in records if str(r.get("variant")) in ("A", ORACLE_VARIANT)]
        ).get(ORACLE_VARIANT, {})
        oracle_section = {
            "disclaimer": (
                "EXPERIMENTAL UPPER BOUND ONLY — Oracle uses out-of-band ground-truth hints "
                "(--mode oracle --allow-oracle) and must NEVER be presented as a production result."
            ),
            "summary": _summarize_variant_records(oracle_records),
            "paired_deltas_vs_A": oracle_paired,
        }

    eval_layers = {"L0": 0, "L1": 0, "L2": 0, "ABSTAIN": 0}
    for r in records:
        layer = str((r.get("verdict") or {}).get("layer", "ABSTAIN"))
        if layer in eval_layers:
            eval_layers[layer] += 1

    return {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata,
        "counts": {
            "unique_scenarios": len({str(r.get("scenario_id", "")) for r in records}),
            "total_trials": len(records),
            "production_trials": len(prod_records),
            "oracle_trials": len(oracle_records),
        },
        "evaluator_summary": {
            "layer_counts": eval_layers,
            "layer_shares": {
                k: round(v / len(records), 4) if records else 0.0 for k, v in eval_layers.items()
            },
            "calibration": calibration,
        },
        "production_variants": overall_by_variant,
        "paired_deltas_vs_A": _compute_paired_deltas_vs_baseline(prod_records),
        "slices": {
            "by_audio_source": _group_and_summarize(prod_records, _classify_audio_source),
            "by_audio_condition_group": _group_and_summarize(prod_records, _classify_condition_group),
            "by_acoustic_condition": _group_and_summarize(
                prod_records, lambda r: str(r.get("acoustic_condition", "clean") or "clean")
            ),
            "by_replay_mode": _group_and_summarize(prod_records, _classify_replay_mode),
            "by_suite_kind": _group_and_summarize(prod_records, _classify_suite_kind),
            "by_cache_state": _group_and_summarize(prod_records, _classify_cache_state),
        },
        "oracle_upper_bound": oracle_section,
        "fault_suites": fault_summaries,
        "concurrent_throughput": concurrent_results,
    }


def _fmt(val: float | None, suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.1f}{suffix}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _fmt_delta_ci(entry: dict[str, Any] | None) -> str:
    if not entry or entry.get("mean_delta") is None:
        return "N/A"
    mean_d = entry["mean_delta"]
    lo = entry["ci_low"]
    hi = entry["ci_high"]
    n = entry["paired_n"]
    return f"{mean_d:+.1f} ms [{lo:+.1f}, {hi:+.1f}] (n={n})"


def _render_variant_table(
    variants: dict[str, Any],
    paired: dict[str, Any],
) -> list[str]:
    lines = [
        "| Variant | Scenarios / Trials | Task Comp | <=2s OK | pass@1 / pass^3 | First Audio p50 (ms) | Success Meaningful p50 / p95 (ms) | Failed p50 (ms) | Delta vs A [95% CI] | Err/TO | Spec Writes | Deadlines | Peak RSS (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for v, summary in variants.items():
        lat_fa = summary["latency_ms"]["actual_eos_to_first_audio_ms"]
        lat_m = summary["latency_ms"]["meaningful_answer_ms"]
        lat_f = summary["latency_ms"].get("failed_response_ms") or {"p50": None}
        swd = (summary.get("success_within_deadline") or {}).get("le_2000ms")
        p1 = summary["pass_at_k"].get("1")
        ph3 = summary["pass_hat_k"].get("3")
        p_str = f"{_fmt_pct(p1)} / {_fmt_pct(ph3)}"
        delta_str = (
            "baseline"
            if v == "A"
            else _fmt_delta_ci((paired.get(v) or {}).get("meaningful_answer_ms"))
        )
        rss = summary["resources"]["peak_rss_mib"]["max"]
        lines.append(
            f"| {VARIANT_LABELS.get(v, v)} | "
            f"{summary['unique_scenarios']} / {summary['total_trials']} | "
            f"{_fmt_pct(summary['task_completion_rate'])} | "
            f"{_fmt_pct(swd)} | "
            f"{p_str} | "
            f"{_fmt(lat_fa['p50'])} | "
            f"{_fmt(lat_m['p50'])} / {_fmt(lat_m['p95'])} | "
            f"{_fmt(lat_f['p50'])} | "
            f"{delta_str} | "
            f"{summary['error_count']}/{summary['timeout_count']} | "
            f"{summary['speculative_writes']} | "
            f"{summary['audio_deadline_misses']} | "
            f"{_fmt(rss)} |"
        )
    return lines


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report.get("metadata") or {}
    counts = report.get("counts") or {}
    lines: list[str] = [
        "# SpecFlow Voice-Agent Lab — Comparative Benchmark Report",
        "",
        f"- Generated: `{report.get('generated_at', '')}`",
        f"- Unique scenarios: **{counts.get('unique_scenarios', 0)}** | Total trials: **{counts.get('total_trials', 0)}** (production: {counts.get('production_trials', 0)}, oracle: {counts.get('oracle_trials', 0)})",
    ]
    if meta:
        meta_bits = [f"{k}=`{v}`" for k, v in sorted(meta.items()) if v is not None]
        if meta_bits:
            lines.append("- Environment / Config: " + ", ".join(meta_bits))
    lines.append("")

    prod_vars = report.get("production_variants") or {}
    if prod_vars:
        lines.append("## Production Variants (A–G)")
        lines.append("")
        lines.extend(_render_variant_table(prod_vars, report.get("paired_deltas_vs_A") or {}))
        lines.append("")

    slice_titles = (
        ("by_audio_source", "Synthetic vs Real-Human Audio"),
        ("by_audio_condition_group", "Clean vs Degraded Audio"),
        ("by_replay_mode", "Fixed Replay vs Branching Conversations"),
        ("by_suite_kind", "Clean Performance vs Fault/Chaos Suites"),
        ("by_cache_state", "Cold Cache vs Warm Cache"),
    )
    slices = report.get("slices") or {}
    for slice_key, heading in slice_titles:
        sub = slices.get(slice_key) or {}
        if not sub:
            continue
        lines.append(f"## {heading}")
        lines.append("")
        for bucket_name, bucket_data in sub.items():
            lines.append(
                f"### `{bucket_name}` ({bucket_data['unique_scenarios']} unique scenarios / {bucket_data['total_trials']} trials)"
            )
            lines.append("")
            lines.extend(
                _render_variant_table(
                    bucket_data.get("variants") or {},
                    bucket_data.get("paired_deltas_vs_A") or {},
                )
            )
            lines.append("")

    ev = report.get("evaluator_summary") or {}
    lines.append("## Offline Correctness Evaluator (L0 / L1 / L2) & Calibration")
    lines.append("")
    lc = ev.get("layer_counts") or {}
    ls = ev.get("layer_shares") or {}
    lines.append("| Layer | Decisions | Share |")
    lines.append("|---|---:|---:|")
    for layer in ("L0", "L1", "L2", "ABSTAIN"):
        lines.append(f"| `{layer}` | {lc.get(layer, 0)} | {_fmt_pct(ls.get(layer, 0.0))} |")
    lines.append("")

    cal = ev.get("calibration")
    if isinstance(cal, dict):
        lines.append(
            f"**L1 Calibration (`{cal.get('model_name')}` rev `{cal.get('model_revision')}`, "
            f"license `{cal.get('license')}`)**: threshold=`{cal.get('threshold')}`, "
            f"examples=`{cal.get('total_examples')}`, decided=`{cal.get('decided_count')}`, "
            f"abstained=`{cal.get('abstained_count')}` ({_fmt_pct(cal.get('abstention_rate'))}), "
            f"selective accuracy=**{_fmt_pct(cal.get('selective_accuracy'))}**, "
            f"overall accuracy=`{_fmt_pct(cal.get('overall_accuracy'))}`, "
            f"FP=`{cal.get('false_positives')}`, FN=`{cal.get('false_negatives')}`, "
            f"median CPU latency=`{_fmt(cal.get('median_latency_ms'), ' ms')}`."
        )
        lines.append("")

    faults = report.get("fault_suites")
    if isinstance(faults, list) and faults:
        lines.append("## Fault & Chaos Suite Outcomes")
        lines.append("")
        lines.append("| Fault Scenario | Variant | Passed | Recovery (ms) | Spec Writes | Notes |")
        lines.append("|---|---|---:|---:|---:|---|")
        for f in faults:
            lines.append(
                f"| `{f.get('fault_name')}` | {f.get('variant')} | "
                f"{'PASS' if f.get('passed') else 'FAIL'} | "
                f"{_fmt(f.get('recovery_ms'))} | "
                f"{f.get('speculative_writes', 0)} | "
                f"{f.get('notes', '')} |"
            )
        lines.append("")

    concurrent_runs = report.get("concurrent_throughput")
    if isinstance(concurrent_runs, dict):
        concurrent_runs = [concurrent_runs]
    if isinstance(concurrent_runs, list):
        for conc in concurrent_runs:
            if not isinstance(conc, dict) or not conc:
                continue
            scope = conc.get("scope", "gateway_only")
            heading = (
                "## Voice-Agent Concurrent Throughput (Full STT+LLM+TTS Pipeline)"
                if scope == "voice_agent"
                else "## Gateway Concurrency Throughput (MCP + Sidecar Only, Excludes STT/LLM/TTS)"
            )
            lines.append(heading)
            lines.append("")
            lines.append(
                f"- Scope: `{scope}` | Concurrency: `{conc.get('concurrency')}` | Completed turns: `{conc.get('completed_turns')}/{conc.get('total_turns')}` | "
                f"Throughput: `{_fmt(conc.get('turns_per_sec'), ' turns/s')}` | "
                f"p95 latency: `{_fmt(conc.get('p95_ms'), ' ms')}` | "
                f"Audio deadline misses: `{conc.get('audio_deadline_misses', 0)}`"
            )
            lines.append("")

    oracle = report.get("oracle_upper_bound")
    if isinstance(oracle, dict):
        lines.append("## Oracle Upper Bound (Experimental — Non-Production)")
        lines.append("")
        lines.append(f"> [!NOTE]\n> {oracle['disclaimer']}")
        lines.append("")
        lines.extend(
            _render_variant_table(
                {ORACLE_VARIANT: oracle["summary"]},
                {ORACLE_VARIANT: oracle.get("paired_deltas_vs_A") or {}},
            )
        )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_comparative_report(
    run_data: dict[str, Any],
    *,
    out_json: Path,
    out_md: Path,
) -> dict[str, Any]:
    report = build_comparative_report(run_data)
    md = render_markdown_report(report)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    out_md.write_text(md, encoding="utf-8")
    return report
