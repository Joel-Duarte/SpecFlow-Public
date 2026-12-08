from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_assistant_delta,
    make_auth_context,
    make_barge_in,
    make_session_closed,
    make_transcript_delta,
    make_turn_ref,
)

SPECFLOW_BIN = ROOT / "target/release/specflow"
ALL_SCOPES = [
    "weather.read",
    "location.read",
    "calendar.read",
    "calendar.write",
    "email.read",
    "email.send",
    "contacts.read",
    "files.read",
    "travel.read",
    "products.read",
    "calc.read",
    "unseen.read",
]


def _write_config(path: Path, profile: str, is_baseline: bool = False) -> None:
    if is_baseline:
        path.write_text(
            '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n',
            encoding="utf-8",
        )
        return
    path.write_text(
        '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n'
        '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
        "max_candidates = 8\nmin_joint_confidence = 0.40\nparallel_arg_hypotheses = true\n"
        "[speculation]\ntransparent_beam = true\nmax_calls_per_turn = 12\nmax_cost_units_per_turn = 24.0\n"
        f'policy_profile = "{profile}"\ndependent_prediction = "continuous"\ndependent_dispatch = "freshness_aware"\n'
        "[context]\nenabled = true\nwait_for_evidence = false\n",
        encoding="utf-8",
    )


def _write_policy(path: Path, include_dependent: bool = True) -> None:
    base = (ROOT / "examples/lab-policy.toml").read_text(encoding="utf-8")
    if not include_dependent:
        path.write_text(base, encoding="utf-8")
        return
    extra = (
        '\n[tools."contacts.search".dependent_read]\n'
        'tool = "contacts.get"\ncollection_pointer = "/matches"\n'
        'value_pointer = "/contact_id"\nargument = "contact_id"\nmax_fanout = 2\n'
        '\n[tools."files.search".dependent_read]\n'
        'tool = "files.read"\ncollection_pointer = "/files"\n'
        'value_pointer = "/file_id"\nargument = "file_id"\nmax_fanout = 2\n'
        '\n[tools."email.search".dependent_read]\n'
        'tool = "email.read"\ncollection_pointer = "/messages"\n'
        'value_pointer = "/message_id"\nargument = "message_id"\nmax_fanout = 2\n'
    )
    path.write_text(base + extra, encoding="utf-8")


async def _run_corpus_arm(
    manifest_path: Path,
    arm_name: str,
    variant: str,
    profile: str,
    mock_latency_ms: int = 80,
) -> dict[str, Any]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    scenarios = data["scenarios"] if isinstance(data, dict) else data

    with tempfile.TemporaryDirectory(prefix=f"specflow-audit-{arm_name}-") as tmp_str:
        tmp = Path(tmp_str)
        cfg_path = tmp / "specflow.toml"
        pol_path = tmp / "policy.toml"
        _write_config(cfg_path, profile, is_baseline=(variant == "A"))
        _write_policy(pol_path, include_dependent=(variant != "A"))

        mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=mock_latency_ms)
        mock.start()
        srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant=variant,
            upstream_http_url=mock.mcp_url,
            config_path=cfg_path,
            policy_path=pol_path,
            scopes=list(ALL_SCOPES),
            sidecar_token="audit-sidecar-tok",
            mcp_auth_token="audit-mcp-tok",
        )
        await srv.start()
        records: list[dict[str, Any]] = []
        try:
            async with (
                MockAdminClient(mock.admin_base_url) as admin,
                McpHttpClient(srv.mcp_url, auth_token=srv.mcp_auth_token) as mcp,
                SpecflowSidecarClient(auth_token=srv.sidecar_token, port=srv.sidecar_port) as sidecar,
            ):
                for idx, sc in enumerate(scenarios, start=1):
                    await admin.reset(scenario_id=sc["id"], seed=42, clear_faults=True)
                    session = f"audit-{arm_name}-{idx}"
                    scopes = sc.get("scopes") or list(ALL_SCOPES)
                    auth_ctx = (
                        None
                        if set(scopes) == set(ALL_SCOPES)
                        else make_auth_context(tenant="tenant-lab", principal="user-lab", scopes=scopes)
                    )

                    if sc.get("prior_turn_text"):
                        t0 = make_turn_ref(session, 1, 1)
                        await sidecar.ingest(
                            make_transcript_delta(**t0, text=sc["prior_turn_text"], is_final=True),
                            auth_context=auth_ctx,
                        )
                        turn_num = 2
                    else:
                        turn_num = 1

                    chunks = sc.get("chunks") or [[0, sc["text"]]]
                    last_ms = 0
                    rev = 0
                    for i, (at_ms, chunk_text) in enumerate(chunks):
                        if at_ms > last_ms:
                            await asyncio.sleep((at_ms - last_ms) / 1000.0)
                            last_ms = at_ms
                        rev += 1
                        t_ref = make_turn_ref(session, turn_num, rev)
                        is_final = i == len(chunks) - 1
                        await sidecar.ingest(
                            make_transcript_delta(**t_ref, text=chunk_text, is_final=is_final),
                            auth_context=auth_ctx,
                        )

                    for h in sc.get("ext_hints") or []:
                        await sidecar.external_candidate_hint(
                            session=session,
                            turn=turn_num,
                            revision=rev,
                            tool=h["tool"],
                            args=h.get("args") or {},
                            confidence=float(h.get("confidence", 0.90)),
                            source=h.get("source", "external_audio"),
                            auth_context=auth_ctx,
                        )
                    for a in sc.get("assistant_streams") or []:
                        asst_text = a if isinstance(a, str) else a["text"]
                        asst_final = True if isinstance(a, str) else bool(a.get("is_final", True))
                        await sidecar.ingest(
                            make_assistant_delta(
                                session=session,
                                turn=turn_num,
                                revision=rev,
                                text=asst_text,
                                is_final=asst_final,
                            ),
                            auth_context=auth_ctx,
                        )

                    if sc.get("barge_in"):
                        await sidecar.ingest(make_barge_in(session=session, turn=turn_num), auth_context=auth_ctx)

                    demand_ms = int(sc.get("demand_after_final_ms", 250))
                    if demand_ms > 0 and variant != "A":
                        await asyncio.sleep(demand_ms / 1000.0)

                    t_final = make_turn_ref(session, turn_num, rev)
                    calls_out: list[dict[str, Any]] = []
                    for c in sc.get("expected_calls") or []:
                        t0 = time.perf_counter()
                        try:
                            res = await mcp.call_tool(c["tool"], c.get("args") or {}, turn=t_final)
                            wait_ms = (time.perf_counter() - t0) * 1000.0
                            calls_out.append({
                                "tool": c["tool"],
                                "args": c.get("args") or {},
                                "ok": True,
                                "is_error": bool(res.get("isError", False)),
                                "payload": res.get("structuredContent"),
                                "wait_ms": round(wait_ms, 2),
                            })
                        except McpClientError as exc:
                            wait_ms = (time.perf_counter() - t0) * 1000.0
                            calls_out.append({
                                "tool": c["tool"],
                                "args": c.get("args") or {},
                                "ok": False,
                                "error": str(exc),
                                "wait_ms": round(wait_ms, 2),
                            })

                    await sidecar.ingest(make_session_closed(session=session), auth_context=auth_ctx)
                    records.append({
                        "id": sc["id"],
                        "category": sc.get("category"),
                        "eligible": bool(sc.get("eligible_for_speculation", False)),
                        "calls": calls_out,
                    })
                stats = await sidecar.stats()
        finally:
            srv.stop()
            mock.stop()

    return {"arm": arm_name, "profile": profile, "records": records, "stats": stats}


def _compare_to_baseline(baseline: dict[str, Any], arm: dict[str, Any], mock_latency_ms: int) -> dict[str, Any]:
    base_by_id = {r["id"]: r for r in baseline["records"]}
    total_calls = 0
    equiv_all = 0
    hit_calls = 0
    equiv_hits = 0
    elig_calls = 0
    elig_hits = 0
    mismatches: list[dict[str, Any]] = []

    hit_threshold = mock_latency_ms * 0.45
    for rec in arm["records"]:
        b_rec = base_by_id[rec["id"]]
        for idx, (c_arm, c_base) in enumerate(zip(rec["calls"], b_rec["calls"])):
            total_calls += 1
            is_hit = c_arm["wait_ms"] < hit_threshold and c_arm["ok"]
            if rec["eligible"]:
                elig_calls += 1
                if is_hit:
                    elig_hits += 1
            if is_hit:
                hit_calls += 1

            same = (
                c_arm.get("ok") == c_base.get("ok")
                and c_arm.get("is_error") == c_base.get("is_error")
                and c_arm.get("payload") == c_base.get("payload")
            )
            if same:
                equiv_all += 1
                if is_hit:
                    equiv_hits += 1
            else:
                mismatches.append({
                    "id": rec["id"],
                    "category": rec["category"],
                    "call_index": idx,
                    "tool": c_arm["tool"],
                    "raw_args": c_arm["args"],
                    "arm_wait_ms": c_arm["wait_ms"],
                    "base_wait_ms": c_base["wait_ms"],
                    "is_hit": is_hit,
                    "base_ok": c_base.get("ok"),
                    "base_is_error": c_base.get("is_error"),
                    "base_payload": c_base.get("payload"),
                    "arm_ok": c_arm.get("ok"),
                    "arm_is_error": c_arm.get("is_error"),
                    "arm_payload": c_arm.get("payload"),
                })

    return {
        "arm": arm["arm"],
        "profile": arm["profile"],
        "total_calls": total_calls,
        "elig_calls": elig_calls,
        "elig_hits": elig_hits,
        "timely_or_joined_rate_elig": round(elig_hits / max(1, elig_calls), 4),
        "returned_result_equivalence_pct": round(100.0 * equiv_all / max(1, total_calls), 2),
        "consumed_spec_equivalence_pct": round(100.0 * equiv_hits / max(1, hit_calls), 2) if hit_calls else 100.0,
        "hit_calls": hit_calls,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--latency-ms", type=int, default=80)
    args = parser.parse_args()

    manifests = [
        ("m11_layer_a", ROOT / "benchmarks/manifests/m11-layer-a-corpus.json"),
        ("m12_layer_a_fresh", ROOT / "benchmarks/manifests/m12-layer-a-fresh.json"),
    ]
    report: dict[str, Any] = {"latency_ms": args.latency_ms, "corpora": {}}
    for label, mpath in manifests:
        base = await _run_corpus_arm(mpath, "baseline", "A", "balanced", args.latency_ms)
        profiles = ("conservative", "balanced", "aggressive", "adaptive")
        arm_results = await asyncio.gather(
            *(
                _run_corpus_arm(mpath, f"specflow_{profile}", "F", profile, args.latency_ms)
                for profile in profiles
            )
        )
        arms_summary = [_compare_to_baseline(base, arm, args.latency_ms) for arm in arm_results]
        report["corpora"][label] = {"arms": arms_summary}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for label, cdata in report["corpora"].items():
        print(f"=== {label} ===")
        for a in cdata["arms"]:
            print(
                f"  {a['profile']:12s} | elig_hit={a['timely_or_joined_rate_elig']*100:5.1f}% "
                f"| ret_equiv={a['returned_result_equivalence_pct']:6.2f}% "
                f"| spec_equiv={a['consumed_spec_equivalence_pct']:6.2f}% "
                f"| mismatches={a['mismatch_count']}"
            )


if __name__ == "__main__":
    asyncio.run(main())
