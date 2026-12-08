from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "benchmarks/reports"
FIGURES = ROOT / "docs/figures"


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def plot_pareto() -> None:
    w = _load("m13-competitive-wallclock.json")
    rows = w["matrix_120ms"]
    fig, ax = plt.subplots(figsize=(8.2, 5.0), dpi=160)
    colors = {
        "baseline": "#5c6b73",
        "faithful_baseline": "#d97706",
        "external": "#d97706",
        "specflow": "#2563eb",
        "oracle": "#059669",
    }
    labels = {
        "ordinary": "Ordinary",
        "exact_cache_coalesce": "Exact Cache + Coalesce",
        "conventional_parallel": "Conventional Parallel",
        "history_ngram_baseline": "History N-Gram (Baseline)",
        "paste_pattern_baseline": "PASTE-style (Baseline)",
        "specflow_transparent_conservative": "SpecFlow Conservative",
        "specflow_transparent_balanced": "SpecFlow Balanced",
        "specflow_transparent_aggressive": "SpecFlow Aggressive",
        "specflow_transparent_adaptive": "SpecFlow Adaptive",
        "specflow_prepared_select": "SpecFlow Prepared-Select",
        "specflow_direct_evidence": "SpecFlow Direct-Evidence",
        "causal_oracle": "Causal Oracle",
    }
    for r in rows:
        x = r["upstream_calls"]
        y = r["eligible_hit_rate"] * 100.0
        c = colors.get(r["kind"], "#333333")
        marker = "D" if r["kind"] == "oracle" else ("s" if r["kind"] == "specflow" else "o")
        ax.scatter(x, y, color=c, marker=marker, s=70, zorder=3)
        ax.annotate(
            labels.get(r["engine"], r["engine"]),
            (x, y),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )
    ax.set_xlabel("Upstream Calls per 108-Scenario Run")
    ax.set_ylabel("Eligible Timely Hit Rate (%)")
    ax.set_title("Coverage vs. Upstream Cost Pareto Frontier (120 ms Upstream, 5 Rounds)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGURES / "pareto_coverage_vs_cost.png")
    plt.close(fig)


def plot_latency_sweep() -> None:
    w = _load("m13-competitive-wallclock.json")
    sweep = w["latency_sweep"]
    lats = ["40ms", "120ms", "400ms"]
    engines = [
        ("ordinary", "Ordinary", "#5c6b73"),
        ("exact_cache_coalesce", "Exact Cache", "#94a3b8"),
        ("paste_pattern_baseline", "PASTE-style", "#d97706"),
        ("specflow_transparent_adaptive", "SpecFlow Adaptive", "#2563eb"),
        ("causal_oracle", "Causal Oracle", "#059669"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=160)
    x = list(range(len(lats)))
    width = 0.15
    for i, (key, label, color) in enumerate(engines):
        vals = []
        for l in lats:
            row = next(r for r in sweep[l] if r["engine"] == key)
            vals.append(row["eligible_hit_rate"] * 100.0)
        offset = (i - 2) * width
        ax.bar([xi + offset for xi in x], vals, width=width, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels(lats)
    ax.set_xlabel("Mock Upstream Latency")
    ax.set_ylabel("Eligible Timely Hit Rate (%)")
    ax.set_title("Timely Hit Rate Across Upstream Latency Regimes (40 / 120 / 400 ms)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(FIGURES / "latency_comparison_engines.png")
    plt.close(fig)


def plot_decision_modes() -> None:
    d = _load("m13-live-llm-comparison.json")
    modes = d["modes"]
    names = [m["mode"].replace("_", "\n") for m in modes]
    e2e_p50 = [m["e2e_wall_ms"]["p50"] for m in modes]
    tokens = [m["total_tokens"] / 1000.0 for m in modes]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
    colors = ["#2563eb" if "specflow" in m["mode"] else ("#059669" if "oracle" in m["mode"] else "#64748b") for m in modes]
    y_pos = list(range(len(modes)))
    ax1.barh(y_pos, e2e_p50, color=colors)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=7.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("End-to-End Critical-Path p50 (ms)")
    ax1.set_title("Live Qwen3.5-9B E2E Latency (20 Scenarios)")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.35)

    ax2.barh(y_pos, tokens, color=colors)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlabel("Total LLM Tokens (thousands)")
    ax2.set_title("Total Prompt + Completion Tokens")
    ax2.grid(True, axis="x", linestyle="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(FIGURES / "decision_modes_e2e.png")
    plt.close(fig)


def plot_concurrency() -> None:
    c = _load("m13-concurrency-pareto.json")
    rows = c["results"]
    concs = [1, 4, 8, 16]
    engines = [
        ("ordinary", "Ordinary", "#5c6b73", "-o"),
        ("exact_cache_coalesce", "Exact Cache", "#94a3b8", "--s"),
        ("specflow_transparent_conservative", "SpecFlow Conservative", "#60a5fa", "-^"),
        ("specflow_transparent_adaptive", "SpecFlow Adaptive", "#2563eb", "-D"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.4), dpi=160)
    for key, label, color, fmt in engines:
        tputs = [next(r for r in rows if r["engine"] == key and r["concurrency"] == cc)["throughput_scenarios_per_s"] for cc in concs]
        p95s = [next(r for r in rows if r["engine"] == key and r["concurrency"] == cc)["fg_wait_elig_ms"]["p95"] for cc in concs]
        ax1.plot(concs, tputs, fmt, label=label, color=color)
        ax2.plot(concs, p95s, fmt, label=label, color=color)
    ax1.set_xlabel("Concurrent Sessions")
    ax1.set_ylabel("Throughput (scenarios/s)")
    ax1.set_title("Concurrent Session Throughput")
    ax1.set_xticks(concs)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(fontsize=8)

    ax2.set_xlabel("Concurrent Sessions")
    ax2.set_ylabel("Foreground Tool Wait p95 (ms)")
    ax2.set_title("Foreground Tail Latency (Starvation Check)")
    ax2.set_xticks(concs)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(FIGURES / "concurrency_tail_latency.png")
    plt.close(fig)


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_pareto()
    plot_latency_sweep()
    plot_decision_modes()
    plot_concurrency()
    print("Generated 4 plots in docs/figures/")


if __name__ == "__main__":
    main()
