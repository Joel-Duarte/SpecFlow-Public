from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import McpHttpClient, MockAdminClient, SpecflowSidecarClient
from verify_m13_1_matched_budget import (
    ALL_SCOPES,
    BUDGETS,
    FROZEN_MANIFEST,
    SPECFLOW_BIN,
    SpecflowRunner,
    _write_policy,
)

OUT_PATH = ROOT / "benchmarks/reports/m13.2-frozen-integrity.json"
GATEWAY_SCOPES = [*ALL_SCOPES, "unseen.read"]


class IntegritySpecflowRunner(SpecflowRunner):
    """SpecflowRunner configured with the full manifest scope ceiling."""

    def __init__(
        self,
        name: str,
        *,
        mode: str = "transparent",
        budget_key: str | None = "B2_moderate",
        latency_ms: int = 120,
        variant: str | None = None,
        disable_context: bool = False,
    ) -> None:
        super().__init__(name, mode=mode, budget_key=budget_key, latency_ms=latency_ms)
        self._variant = variant
        self._disable_context = disable_context

    async def start(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix=f"sf-mb-{self.name}-")
        tmp = Path(self._tmp.name)
        cfg = tmp / "specflow.toml"
        pol = tmp / "policy.toml"
        is_base = self.mode == "ordinary"
        if is_base:
            cfg.write_text(
                '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n',
                encoding="utf-8",
            )
        else:
            b = BUDGETS[self.budget_key or "B2_moderate"]
            ctx_enabled = "false" if self._disable_context else "true"
            cfg.write_text(
                '[engine]\nmode = "transparent"\nmax_parallel_tools = 4\nreference_date = "2026-05-12"\n'
                '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
                f"max_candidates = 4\nmin_joint_confidence = {b['min_conf']}\nparallel_arg_hypotheses = true\n"
                f"[speculation]\ntransparent_beam = true\nmax_calls_per_turn = {b['max_calls']}\n"
                f"max_cost_units_per_turn = {b['max_cost']}\n"
                f'policy_profile = "{b["profile"]}"\ndependent_prediction = "continuous"\n'
                'dependent_dispatch = "freshness_aware"\n'
                f"[context]\nenabled = {ctx_enabled}\nwait_for_evidence = false\n",
                encoding="utf-8",
            )
        _write_policy(pol, include_dependent=not is_base)
        self._mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=self.latency_ms)
        self._mock.start()
        variant = self._variant or ("A" if is_base else "F")
        self._srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant=variant,
            upstream_http_url=self._mock.mcp_url,
            config_path=cfg,
            policy_path=pol,
            scopes=list(GATEWAY_SCOPES),
            sidecar_token="mb-sc",
            mcp_auth_token="mb-mcp",
        )
        await self._srv.start()
        self._admin = MockAdminClient(self._mock.admin_base_url)
        self._mcp = McpHttpClient(self._srv.mcp_url, auth_token=self._srv.mcp_auth_token)
        self._sidecar = SpecflowSidecarClient(auth_token=self._srv.sidecar_token, port=self._srv.sidecar_port)
        await self._admin.__aenter__()
        await self._mcp.__aenter__()
        await self._sidecar.__aenter__()
        self._upstream_audit_total = 0


def _classify_call(base_call: Any, arm_call: Any) -> tuple[str, str | None]:
    if (
        arm_call.ok == base_call.ok
        and arm_call.is_error == base_call.is_error
        and arm_call.payload == base_call.payload
    ):
        return "exact_wire_match", None

    if arm_call.authorized != base_call.authorized:
        return "authorization_diff", "authorized_flag_mismatch"

    base_err = str((base_call.payload or {}).get("error", "")).lower()
    arm_err = str((arm_call.payload or {}).get("error", "")).lower()
    if "unauthorized" in base_err or "unauthorized" in arm_err:
        if ("unauthorized" in base_err) != ("unauthorized" in arm_err):
            return "authorization_diff", "one_side_unauthorized"
        if base_call.is_error and arm_call.is_error:
            return "raw_error_format_diff", "auth_error_wording"

    if (
        not arm_call.ok
        and not base_call.ok
        and arm_call.is_error
        and base_call.is_error
        and ("-32602" in base_err or "schema" in arm_err or "unknown tool" in base_err)
    ):
        return "raw_error_format_diff", "schema_error_wording"

    return "semantic_or_operational_diff", "payload_or_status_mismatch"


def _summarize_arm(
    arm_name: str,
    outcomes: list[Any],
    base_by_key: dict[tuple[str, int], Any],
    latency_ms: int,
    upstream_calls: int,
    spec_dispatches: int,
) -> dict[str, Any]:
    hit_thresh = max(8.0, latency_ms * 0.45)
    counts = {
        "exact_wire_match": 0,
        "raw_error_format_diff": 0,
        "authorization_diff": 0,
        "semantic_or_operational_diff": 0,
    }
    partitions: dict[str, dict[str, int]] = {
        "spec_hit": {"total": 0, "semantic_equiv": 0, "exact_wire": 0},
        "spec_miss_or_abstain": {"total": 0, "semantic_equiv": 0, "exact_wire": 0},
        "error_or_unauth": {"total": 0, "semantic_equiv": 0, "exact_wire": 0},
    }
    discrepancies: list[dict[str, Any]] = []

    total_calls = 0
    for to in outcomes:
        base = base_by_key[(to.scenario_id, to.turn)]
        for idx, c in enumerate(to.calls):
            total_calls += 1
            bc = base.calls[idx]
            kind, detail = _classify_call(bc, c)
            counts[kind] += 1

            is_sem_equiv = kind in ("exact_wire_match", "raw_error_format_diff")
            is_exact = kind == "exact_wire_match"
            is_hit = c.wait_ms < hit_thresh and c.ok and not c.is_error

            if c.is_error or not c.ok:
                part = "error_or_unauth"
            elif is_hit:
                part = "spec_hit"
            else:
                part = "spec_miss_or_abstain"

            partitions[part]["total"] += 1
            if is_sem_equiv:
                partitions[part]["semantic_equiv"] += 1
            if is_exact:
                partitions[part]["exact_wire"] += 1

            if kind != "exact_wire_match":
                discrepancies.append(
                    {
                        "scenario_id": to.scenario_id,
                        "category": to.category,
                        "turn": to.turn,
                        "call_index": idx,
                        "tool": c.tool,
                        "classification": kind,
                        "detail": detail,
                        "base_is_error": bc.is_error,
                        "arm_is_error": c.is_error,
                        "base_payload": bc.payload,
                        "arm_payload": c.payload,
                    }
                )

    sem_ok = counts["exact_wire_match"] + counts["raw_error_format_diff"]
    return {
        "engine": arm_name,
        "total_calls": total_calls,
        "upstream_calls": upstream_calls,
        "speculative_dispatches": spec_dispatches,
        "counts": counts,
        "returned_result_equivalence_raw_pct": round(100.0 * counts["exact_wire_match"] / max(1, total_calls), 2),
        "returned_result_equivalence_semantic_pct": round(100.0 * sem_ok / max(1, total_calls), 2),
        "consumed_spec_equivalence_pct": round(
            100.0 * partitions["spec_hit"]["semantic_equiv"] / max(1, partitions["spec_hit"]["total"]), 2
        )
        if partitions["spec_hit"]["total"]
        else 100.0,
        "partitions": partitions,
        "discrepancies": discrepancies,
    }


async def main() -> None:
    scenarios = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))["scenarios"]
    latency_ms = 120

    arms: list[tuple[str, SpecflowRunner]] = [
        ("ordinary", IntegritySpecflowRunner("ordinary", mode="ordinary", budget_key=None, latency_ms=latency_ms, variant="A")),
        (
            "specflow_b2_moderate_default",
            IntegritySpecflowRunner(
                "specflow_b2_moderate_default",
                mode="transparent",
                budget_key="B2_moderate",
                latency_ms=latency_ms,
                variant="D",
                disable_context=True,
            ),
        ),
        (
            "specflow_b4_adaptive",
            IntegritySpecflowRunner(
                "specflow_b4_adaptive",
                mode="transparent",
                budget_key="B4_adaptive",
                latency_ms=latency_ms,
                variant="F",
            ),
        ),
    ]
    results: dict[str, tuple[list[Any], int, int]] = {}
    for name, runner in arms:
        await runner.start()
        outs: list[Any] = []
        try:
            for sc in scenarios:
                outs.extend(await runner.run_scenario(sc))
            st = await runner.stats()
        finally:
            await runner.stop()
        results[name] = (outs, int(st.get("upstream_audit_count", 0)), int(st.get("speculative_dispatches", 0)))

    base_outs, _, _ = results["ordinary"]
    base_by_key = {(to.scenario_id, to.turn): to for to in base_outs}

    summaries = []
    for name, _ in arms:
        outs, up_n, sp_n = results[name]
        summaries.append(_summarize_arm(name, outs, base_by_key, latency_ms, up_n, sp_n))

    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "scenario_count": len(scenarios),
        "latency_ms": latency_ms,
        "arms": summaries,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for row in summaries:
        c = row["counts"]
        print(
            f"  {row['engine']:28s} | raw={row['returned_result_equivalence_raw_pct']:6.2f}% "
            f"| sem={row['returned_result_equivalence_semantic_pct']:6.2f}% "
            f"| cons={row['consumed_spec_equivalence_pct']:6.2f}% "
            f"| raw_fmt_diff={c['raw_error_format_diff']} auth_diff={c['authorization_diff']} sem_diff={c['semantic_or_operational_diff']}"
        )


if __name__ == "__main__":
    asyncio.run(main())
