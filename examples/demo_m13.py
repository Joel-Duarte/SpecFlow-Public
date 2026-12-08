from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LAB_SRC = Path(__file__).resolve().parents[1] / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_auth_context,
    make_session_closed,
    make_transcript_delta,
    make_turn_ref,
)

ROOT = Path(__file__).resolve().parents[1]
SPECFLOW_BIN = ROOT / "target/release/specflow"
REPORTS = ROOT / "benchmarks/reports"


async def _run_workload(with_specflow: bool, tmp: Path) -> dict[str, Any]:
    trace_jsonl = tmp / ("with-specflow-trace.jsonl" if with_specflow else "without-specflow-trace.jsonl")
    cfg_path = tmp / ("cfg-with.toml" if with_specflow else "cfg-without.toml")
    if with_specflow:
        cfg_path.write_text(
            '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n'
            '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
            "max_candidates = 8\nmin_joint_confidence = 0.40\nparallel_arg_hypotheses = true\n"
            "[speculation]\ntransparent_beam = true\nmax_calls_per_turn = 12\nmax_cost_units_per_turn = 24.0\n"
            'policy_profile = "adaptive"\ndependent_prediction = "continuous"\ndependent_dispatch = "freshness_aware"\n'
            "[context]\nenabled = true\nwait_for_evidence = false\n"
            '[telemetry]\ntrace_level = "detailed"\n'
            f'trace_jsonl = "{trace_jsonl}"\n',
            encoding="utf-8",
        )
    else:
        cfg_path.write_text(
            '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n',
            encoding="utf-8",
        )

    base_pol = (ROOT / "examples/lab-policy.toml").read_text(encoding="utf-8")
    pol_path = tmp / ("pol-with.toml" if with_specflow else "pol-without.toml")
    if with_specflow:
        pol_path.write_text(
            base_pol
            + '\n[tools."contacts.search".dependent_read]\n'
            + 'tool = "contacts.get"\ncollection_pointer = "/matches"\n'
            + 'value_pointer = "/contact_id"\nargument = "contact_id"\nmax_fanout = 2\n',
            encoding="utf-8",
        )
    else:
        pol_path.write_text(base_pol, encoding="utf-8")

    mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=150)
    mock.start()
    srv = SpecflowServeProcess(
        specflow_bin=SPECFLOW_BIN,
        variant="G" if with_specflow else "A",
        upstream_http_url=mock.mcp_url,
        config_path=cfg_path,
        policy_path=pol_path,
        scopes=["weather.read", "calendar.read", "email.send", "contacts.read", "calc.read"],
        sidecar_token="demo13-sc",
        mcp_auth_token="demo13-mcp",
    )
    await srv.start()
    steps: list[dict[str, Any]] = []
    try:
        async with (
            MockAdminClient(mock.admin_base_url) as admin,
            McpHttpClient(srv.mcp_url, auth_token=srv.mcp_auth_token) as mcp,
            SpecflowSidecarClient(auth_token=srv.sidecar_token, port=srv.sidecar_port) as sidecar,
        ):
            await admin.reset(scenario_id="demo_m13", seed=42, clear_faults=True)
            session = "demo-m13-session"

            # 1+2. Continuous partial observation + multiple parallel reads
            t1_p = make_turn_ref(session, 1, 1)
            t1_f = make_turn_ref(session, 1, 2)
            await sidecar.ingest(make_transcript_delta(**t1_p, text="Check weather in Tokyo tomorrow", is_final=False))
            await asyncio.sleep(0.06)
            await sidecar.ingest(
                make_transcript_delta(**t1_f, text="Check weather in Tokyo tomorrow and list calendar events today", is_final=True)
            )
            await asyncio.sleep(0.22)
            t0 = time.perf_counter()
            if with_specflow:
                r_w = await mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=t1_f)
                r_c = await mcp.call_tool("calendar.list_events", {"date": "today"}, turn=t1_f)
            else:
                r_w, r_c = await asyncio.gather(
                    mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=t1_f),
                    mcp.call_tool("calendar.list_events", {"date": "today"}, turn=t1_f),
                )
            wait_par_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            steps.append(
                {
                    "step": "1_parallel_reads",
                    "wait_ms": wait_par_ms,
                    "weather_temp": r_w["structuredContent"]["temperature"],
                    "calendar_events": len(r_c["structuredContent"]["events"]),
                }
            )

            # 3+4. Multi-hop dependent reads + prepared-operation selection (p1..pn)
            t2 = make_turn_ref(session, 2, 1)
            await sidecar.ingest(make_transcript_delta(**t2, text="Pull up David Kim's full contact details", is_final=True))
            await asyncio.sleep(0.36)
            if with_specflow:
                t0 = time.perf_counter()
                snap = (await sidecar.prepared_snapshot(**t2))["snapshot"]
                search_id = next(r["id"] for r in snap["reads"] if r["tool"] == "contacts.search" and r["status"] == "ready")
                get_id = next(r["id"] for r in snap["reads"] if r["tool"] == "contacts.get" and r["status"] == "ready")
                ids = [search_id, get_id]
                sel = await sidecar.select_prepared(**t2, ids=ids)
                wait_dep_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                served_tools = [o["tool"] for o in sel.get("outcomes", []) if o.get("outcome") == "served"]
                steps.append(
                    {
                        "step": "2_multihop_prepared_select",
                        "wait_ms": wait_dep_ms,
                        "selected_ids": ids,
                        "outcomes": len(served_tools),
                        "served_tools": served_tools,
                    }
                )
            else:
                t0 = time.perf_counter()
                s_res = await mcp.call_tool("contacts.search", {"query": "David Kim"}, turn=t2)
                cid = s_res["structuredContent"]["matches"][0]["contact_id"]
                await mcp.call_tool("contacts.get", {"contact_id": cid}, turn=t2)
                wait_dep_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                steps.append(
                    {
                        "step": "2_multihop_ordinary",
                        "wait_ms": wait_dep_ms,
                        "selected_ids": [],
                        "outcomes": 2,
                    }
                )

            # 5. Verified direct evidence delivery (with honest ordinary fallback if not deterministic)
            t3 = make_turn_ref(session, 3, 1)
            await sidecar.ingest(make_transcript_delta(**t3, text="What is the weather in Tokyo tomorrow?", is_final=True))
            await asyncio.sleep(0.22)
            t0 = time.perf_counter()
            if with_specflow:
                snap3 = (await sidecar.prepared_snapshot(**t3))["snapshot"]
                det_ids = snap3.get("deterministic_read_ids") or []
                if det_ids:
                    ev_items = (snap3.get("compiled_context") or {}).get("evidence") or []
                    wx_temp = ev_items[0]["data"]["temperature"] if ev_items else None
                else:
                    r_fb = await mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=t3)
                    wx_temp = r_fb["structuredContent"]["temperature"]
                wait_ev_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                steps.append(
                    {
                        "step": "3_verified_direct_evidence",
                        "wait_ms": wait_ev_ms,
                        "deterministic_read_ids": det_ids,
                        "model_round_eliminated": bool(det_ids),
                        "weather_temp": wx_temp,
                    }
                )
            else:
                r_ord3 = await mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=t3)
                wait_ev_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                steps.append(
                    {
                        "step": "3_ordinary_tool_round",
                        "wait_ms": wait_ev_ms,
                        "deterministic_read_ids": [],
                        "model_round_eliminated": False,
                        "weather_temp": r_ord3["structuredContent"]["temperature"],
                    }
                )

            # 6+7. Mid-turn correction + ordinary fallback + freshness invalidation after write
            t4_p = make_turn_ref(session, 4, 1)
            t4_f = make_turn_ref(session, 4, 2)
            await sidecar.ingest(make_transcript_delta(**t4_p, text="Check weather in Paris tomorrow", is_final=False))
            await asyncio.sleep(0.05)
            await sidecar.ingest(make_transcript_delta(**t4_f, text="Actually check weather in Madrid tomorrow", is_final=True))
            await asyncio.sleep(0.22)
            t0 = time.perf_counter()
            r_corr = await mcp.call_tool("weather.forecast", {"location": "Madrid", "date": "tomorrow"}, turn=t4_f)
            wait_corr_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            steps.append(
                {
                    "step": "4_correction_and_fallback",
                    "wait_ms": wait_corr_ms,
                    "location": r_corr["structuredContent"]["location"],
                }
            )

            # 8. Prepared write staging + strict approval gating + automatic post-write invalidation
            t5 = make_turn_ref(session, 5, 1)
            write_args = {"to": "david@acme.example", "subject": "Sync", "body": "At 15:00 today"}
            await sidecar.ingest(
                make_transcript_delta(**t5, text="Send email to david@acme.example about Sync", is_final=True)
            )
            await asyncio.sleep(0.18)
            audit_before = await admin.get_audit()
            unapproved_write_blocked = False
            try:
                # Out-of-scope write attempt fails closed
                await mcp.call_tool("calendar.create_event", {"title": "Sync", "date": "today", "start_time": "15:00", "end_time": "16:00"}, turn=t5)
            except McpClientError:
                unapproved_write_blocked = True

            write_committed = False
            write_selection_gated = False
            if with_specflow:
                prep_w = await sidecar.prepare_write(
                    tool="email.send",
                    args=write_args,
                    session=session,
                    human_preview="Send email Sync to david@acme.example",
                )
                prep_obj = prep_w.get("action") or prep_w
                snap_w = (await sidecar.prepared_snapshot(**t5))["snapshot"]
                if snap_w.get("writes"):
                    w_id = snap_w["writes"][0]["id"]
                    sel_w = await sidecar.select_prepared(**t5, ids=[w_id])
                    write_selection_gated = (
                        bool(sel_w.get("outcomes"))
                        and sel_w["outcomes"][0].get("outcome") == "write_requires_authorization"
                    )
                auth_ctx = make_auth_context(
                    tenant=prep_obj["tenant"],
                    principal=prep_obj["principal"],
                    scopes=["weather.read", "calendar.read", "email.send", "contacts.read", "calc.read"],
                )
                # Prepared write requires explicit authorize_commit with matching plan_hash
                commit_resp = await sidecar.authorize_commit(
                    action_id=prep_obj["action_id"],
                    plan_hash=prep_obj["plan_hash"],
                    principal=auth_ctx["principal"],
                    auth_context=auth_ctx,
                )
                write_committed = commit_resp.get("state") == "committed"
            else:
                await mcp.call_tool("email.send", write_args, turn=t5)
                write_committed = True

            # Verify automatic post-write cache invalidation (Tokyo read must hit upstream again)
            t0_inv = time.perf_counter()
            r_after_mut = await mcp.call_tool("weather.forecast", {"location": "Tokyo", "date": "tomorrow"}, turn=make_turn_ref(session, 6, 1))
            post_write_wait_ms = round((time.perf_counter() - t0_inv) * 1000.0, 2)
            await sidecar.ingest(make_session_closed(session=session))

            stats_after = (await sidecar.stats())["stats"]
            audit_after = await admin.get_audit()
            entries_before = audit_before.get("entries", []) if isinstance(audit_before, dict) else audit_before
            entries_after = audit_after.get("entries", []) if isinstance(audit_after, dict) else audit_after
            speculative_writes = sum(1 for e in entries_before if e.get("tool") == "email.send")

            return {
                "mode": "with_specflow" if with_specflow else "without_specflow",
                "steps": steps,
                "total_fg_wait_ms": round(sum(s["wait_ms"] for s in steps), 2),
                "speculative_writes": speculative_writes,
                "unapproved_write_blocked": unapproved_write_blocked,
                "write_selection_gated": write_selection_gated,
                "authorized_write_committed": write_committed,
                "freshness_revalidated": bool(r_after_mut["structuredContent"]["location"] == "Tokyo"),
                "post_write_read_wait_ms": post_write_wait_ms,
                "upstream_calls": len(entries_after),
                "stats": stats_after,
                "trace_jsonl": str(trace_jsonl) if trace_jsonl.is_file() else None,
            }
    finally:
        srv.stop()
        mock.stop()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run SpecFlow work-equivalent multi-step demo.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "specflow-demo",
        help="Directory for demo summary and trace outputs (default: system temp dir).",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="m13.2-demo",
        help="Filename prefix for summary and trace artifacts.",
    )
    args = parser.parse_args()

    if not SPECFLOW_BIN.is_file():
        raise FileNotFoundError(f"Release binary missing: {SPECFLOW_BIN}")
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="specflow-m13-demo-") as tmp_str:
        tmp = Path(tmp_str)
        without = await _run_workload(False, tmp)
        with_sf = await _run_workload(True, tmp)

        perfetto_path = out_dir / f"{args.prefix}-trace.perfetto.json"
        dot_path = out_dir / f"{args.prefix}-trace.dot"
        summary_path = out_dir / f"{args.prefix}-summary.json"
        if with_sf["trace_jsonl"]:
            p_res = subprocess.run(
                [str(SPECFLOW_BIN), "trace-view", with_sf["trace_jsonl"], "--format", "perfetto"],
                capture_output=True,
                text=True,
                check=True,
            )
            perfetto_path.write_text(p_res.stdout, encoding="utf-8")
            d_res = subprocess.run(
                [str(SPECFLOW_BIN), "trace-view", with_sf["trace_jsonl"], "--format", "dot"],
                capture_output=True,
                text=True,
                check=True,
            )
            dot_path.write_text(d_res.stdout, encoding="utf-8")

        speedup = round(without["total_fg_wait_ms"] / max(0.01, with_sf["total_fg_wait_ms"]), 2)
        summary = {
            "demo": "m13.2-side-by-side-verified",
            "upstream_latency_ms": 150,
            "without_specflow_parallel": {k: v for k, v in without.items() if k != "trace_jsonl"},
            "with_specflow": {k: v for k, v in with_sf.items() if k != "trace_jsonl"},
            "total_fg_wait_speedup_x": speedup,
            "artifacts": {
                "perfetto_trace": str(perfetto_path),
                "dot_graph": str(dot_path),
            },
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        assert with_sf["speculative_writes"] == 0
        assert with_sf["unapproved_write_blocked"] is True
        assert with_sf["write_selection_gated"] is True
        assert with_sf["freshness_revalidated"] is True
        assert with_sf["post_write_read_wait_ms"] >= 100.0, "Post-write read must hit upstream after invalidation"
        assert with_sf["steps"][1]["wait_ms"] < 10.0
        assert with_sf["steps"][1]["served_tools"] == ["contacts.search", "contacts.get"]
        assert with_sf["steps"][2]["weather_temp"] == without["steps"][2]["weather_temp"]
        assert speedup > 1.5, f"Expected >1.5x work-equivalent demo speedup vs parallel baseline, got {speedup}x"

        print("=== SpecFlow Work-Equivalent Side-by-Side Demo (150ms Upstream) ===")
        print(f"WITHOUT SpecFlow (parallel) fg wait : {without['total_fg_wait_ms']:7.2f} ms")
        print(f"WITH    SpecFlow total      fg wait : {with_sf['total_fg_wait_ms']:7.2f} ms ({speedup}x faster)")
        print(f"Speculative writes                  : {with_sf['speculative_writes']} (fail-closed)")
        print(f"Write selection gated               : {with_sf['write_selection_gated']}")
        print(f"Unapproved write blocked            : {with_sf['unapproved_write_blocked']}")
        print(f"Post-write cache invalidated        : {with_sf['post_write_read_wait_ms']} ms")
        print(f"Saved {summary_path}, {perfetto_path}, {dot_path}")


if __name__ == "__main__":
    asyncio.run(main())
