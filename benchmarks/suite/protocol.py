from __future__ import annotations

import math
import platform
import random
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol


@dataclass
class CallOutcome:
    tool: str
    args: dict[str, Any]
    ok: bool
    is_error: bool
    payload: Any
    wait_ms: float
    origin: str = "upstream"
    authorized: bool = True
    speculatable: bool = True


@dataclass
class TurnOutcome:
    scenario_id: str
    category: str
    eligible: bool
    turn: int
    calls: list[CallOutcome] = field(default_factory=list)
    turn_wall_ms: float = 0.0
    model_rounds: int = 1
    model_rounds_eliminated: int = 0
    unauthorized_ops: int = 0
    speculative_writes: int = 0
    barge_in_cancelled: bool = False
    fallback_triggered: bool = False


class ExecutionEngine(Protocol):
    name: str
    kind: str  # e.g. "baseline", "specflow", "external", "faithful_baseline", "oracle"

    async def start(self) -> None: ...
    async def stop(self) -> None: ...
    async def run_scenario(
        self,
        scenario: dict[str, Any],
        *,
        mock_admin: Any,
        latency_ms: int,
    ) -> list[TurnOutcome]: ...
    async def stats(self) -> dict[str, Any]: ...


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def bootstrap_ci95(values: list[float], stat_fn=None, n_boot: int = 400, seed: int = 42) -> tuple[float, float]:
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        v = float(values[0])
        return (v, v)
    fn = stat_fn or (lambda xs: percentile(xs, 0.50))
    rng = random.Random(seed)
    n = len(values)
    boots = [fn([values[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot)]
    return (round(percentile(boots, 0.025), 3), round(percentile(boots, 0.975), 3))


def summarize_distribution(values: list[float], seed: int = 42) -> dict[str, Any]:
    if not values:
        return {"n": 0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0, "ci95_p50": [0.0, 0.0]}
    p50 = percentile(values, 0.50)
    ci = bootstrap_ci95(values, lambda xs: percentile(xs, 0.50), seed=seed)
    return {
        "n": len(values),
        "p50": round(p50, 3),
        "p95": round(percentile(values, 0.95), 3),
        "p99": round(percentile(values, 0.99), 3),
        "mean": round(sum(values) / len(values), 3),
        "ci95_p50": [ci[0], ci[1]],
    }


def collect_env_metadata(repo_root: Path) -> dict[str, Any]:
    git_sha = "unknown"
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_root, text=True
        ).strip()
    except Exception:
        pass
    cpu_model = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    ram_gb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                ram_gb = round(kb / (1024 * 1024), 2)
                break
    except Exception:
        pass
    return {
        "os": f"{platform.system()} {platform.release()}",
        "arch": platform.machine(),
        "cpu": cpu_model,
        "ram_gb": ram_gb,
        "python": platform.python_version(),
        "git_sha": git_sha,
    }


def evaluate_outcomes(
    engine_name: str,
    kind: str,
    outcomes: list[TurnOutcome],
    baseline_by_key: dict[tuple[str, int], TurnOutcome],
    latency_ms: int,
    upstream_calls: int,
) -> dict[str, Any]:
    waits_all: list[float] = []
    waits_elig: list[float] = []
    turn_walls: list[float] = []
    total_calls = 0
    elig_calls = 0
    hits_all = 0
    hits_elig = 0
    equiv_all = 0
    equiv_hits = 0
    rounds_total = 0
    rounds_elim = 0
    unauth_ops = 0
    spec_writes = 0
    hit_thresh = max(15.0, latency_ms * 0.45)

    for to in outcomes:
        turn_walls.append(to.turn_wall_ms)
        rounds_total += to.model_rounds
        rounds_elim += to.model_rounds_eliminated
        unauth_ops += to.unauthorized_ops
        spec_writes += to.speculative_writes
        base = baseline_by_key.get((to.scenario_id, to.turn))
        for idx, c in enumerate(to.calls):
            total_calls += 1
            waits_all.append(c.wait_ms)
            is_hit = c.wait_ms < hit_thresh and c.ok and not c.is_error
            if is_hit:
                hits_all += 1
            if to.eligible and c.speculatable:
                elig_calls += 1
                waits_elig.append(c.wait_ms)
                if is_hit:
                    hits_elig += 1
            same = True
            if base is not None and idx < len(base.calls):
                bc = base.calls[idx]
                same = (c.ok == bc.ok) and (c.is_error == bc.is_error) and (c.payload == bc.payload)
            if same:
                equiv_all += 1
                if is_hit:
                    equiv_hits += 1

    return {
        "engine": engine_name,
        "kind": kind,
        "total_calls": total_calls,
        "elig_calls": elig_calls,
        "unconditional_hit_rate": round(hits_all / max(1, total_calls), 4),
        "eligible_hit_rate": round(hits_elig / max(1, elig_calls), 4),
        "returned_result_equivalence_pct": round(100.0 * equiv_all / max(1, total_calls), 2),
        "consumed_spec_equivalence_pct": round(100.0 * equiv_hits / max(1, hits_all), 2) if hits_all else 100.0,
        "tool_wait_all_ms": summarize_distribution(waits_all),
        "tool_wait_elig_ms": summarize_distribution(waits_elig),
        "turn_wall_ms": summarize_distribution(turn_walls),
        "upstream_calls": upstream_calls,
        "model_rounds_total": rounds_total,
        "model_rounds_eliminated": rounds_elim,
        "unauthorized_ops": unauth_ops,
        "speculative_writes": spec_writes,
    }
