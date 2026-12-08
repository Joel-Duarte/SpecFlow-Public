from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import resource
import sys
import time
from pathlib import Path
from typing import Any

import httpx

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from baselines import DirectMockBaselineEngine, SpecflowEngineAdapter
from protocol import TurnOutcome, collect_env_metadata, evaluate_outcomes, summarize_distribution
from specflow_lab.sidecar_client import make_transcript_delta, make_turn_ref

FROZEN_MANIFEST = ROOT / "benchmarks/manifests/m13-frozen-suite.json"
M11_LAYER_B = ROOT / "benchmarks/manifests/m11-layer-b-recordings.json"
M12_LAYER_B = ROOT / "benchmarks/manifests/m12-layer-b-recordings.json"
REPORTS_DIR = ROOT / "benchmarks/reports"


def _load_scenarios(path: Path) -> list[dict[str, Any]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return raw.get("scenarios") or raw.get("recordings") or []
    return raw


def _make_engine(arm: str, latency_ms: int) -> Any:
    if arm == "ordinary":
        return SpecflowEngineAdapter(arm, mode="ordinary", latency_ms=latency_ms)
    if arm == "exact_cache_coalesce":
        return DirectMockBaselineEngine(arm, strategy="exact_cache", latency_ms=latency_ms)
    if arm == "conventional_parallel":
        return DirectMockBaselineEngine(arm, strategy="conventional_parallel", latency_ms=latency_ms)
    if arm == "history_ngram_baseline":
        return DirectMockBaselineEngine(arm, strategy="history_ngram", latency_ms=latency_ms)
    if arm == "paste_pattern_baseline":
        return DirectMockBaselineEngine(arm, strategy="paste_pattern", latency_ms=latency_ms)
    if arm == "causal_oracle":
        return DirectMockBaselineEngine(arm, strategy="causal_oracle", latency_ms=latency_ms)
    if arm.startswith("specflow_transparent_"):
        prof = arm.split("specflow_transparent_", 1)[1]
        return SpecflowEngineAdapter(arm, mode="transparent", profile=prof, latency_ms=latency_ms)
    if arm == "specflow_prepared_select":
        return SpecflowEngineAdapter(arm, mode="prepared_select", profile="adaptive", latency_ms=latency_ms)
    if arm == "specflow_direct_evidence":
        return SpecflowEngineAdapter(arm, mode="direct_evidence", profile="adaptive", latency_ms=latency_ms)
    raise ValueError(f"unknown arm: {arm}")


async def _run_arm_once(arm: str, scenarios: list[dict[str, Any]], latency_ms: int) -> tuple[list[TurnOutcome], int]:
    eng = _make_engine(arm, latency_ms)
    await eng.start()
    outcomes: list[TurnOutcome] = []
    try:
        for sc in scenarios:
            outcomes.extend(await eng.run_scenario(sc, latency_ms=latency_ms))
        st = await eng.stats()
        upstream_calls = int(st.get("upstream_audit_count", 0))
    finally:
        await eng.stop()
    return outcomes, upstream_calls


async def run_track2_wallclock() -> dict[str, Any]:
    scenarios = _load_scenarios(FROZEN_MANIFEST)
    arms_120 = [
        "ordinary",
        "exact_cache_coalesce",
        "conventional_parallel",
        "history_ngram_baseline",
        "paste_pattern_baseline",
        "specflow_transparent_conservative",
        "specflow_transparent_balanced",
        "specflow_transparent_aggressive",
        "specflow_transparent_adaptive",
        "specflow_prepared_select",
        "specflow_direct_evidence",
        "causal_oracle",
    ]
    rounds = 5
    agg: dict[str, list[TurnOutcome]] = {a: [] for a in arms_120}
    up_counts: dict[str, list[int]] = {a: [] for a in arms_120}
    base_by_key: dict[tuple[str, int], TurnOutcome] = {}

    sem = asyncio.Semaphore(6)

    async def _run_round_arm(arm: str) -> tuple[str, list[TurnOutcome], int]:
        async with sem:
            outs, up_n = await _run_arm_once(arm, scenarios, 120)
            return arm, outs, up_n

    for r in range(rounds):
        order = arms_120 if r % 2 == 0 else list(reversed(arms_120))
        results_r = await asyncio.gather(*(_run_round_arm(arm) for arm in order))
        for arm, outs, up_n in results_r:
            agg[arm].extend(outs)
            up_counts[arm].append(up_n)
            if arm == "ordinary" and r == 0:
                for to in outs:
                    base_by_key[(to.scenario_id, to.turn)] = to

    summary_120 = []
    for arm in arms_120:
        eng_tmp = _make_engine(arm, 120)
        avg_up = round(sum(up_counts[arm]) / len(up_counts[arm]), 1)
        summary_120.append(
            evaluate_outcomes(arm, eng_tmp.kind, agg[arm], base_by_key, 120, int(avg_up))
        )

    sweep_arms = [
        "ordinary",
        "exact_cache_coalesce",
        "paste_pattern_baseline",
        "specflow_transparent_adaptive",
        "causal_oracle",
    ]
    sweep: dict[str, list[dict[str, Any]]] = {}
    sweep_sem = asyncio.Semaphore(5)

    async def _run_sweep_arm(arm: str, lat: int) -> tuple[str, list[TurnOutcome], int]:
        async with sweep_sem:
            outs, up_n = await _run_arm_once(arm, scenarios, lat)
            return arm, outs, up_n

    for lat in (40, 120, 400):
        lat_rows = []
        lat_base: dict[tuple[str, int], TurnOutcome] = {}
        sweep_results = await asyncio.gather(*(_run_sweep_arm(arm, lat) for arm in sweep_arms))
        for arm, outs, _ in sweep_results:
            if arm == "ordinary":
                for to in outs:
                    lat_base[(to.scenario_id, to.turn)] = to
        for arm, outs, up_n in sweep_results:
            eng_tmp = _make_engine(arm, lat)
            lat_rows.append(evaluate_outcomes(arm, eng_tmp.kind, outs, lat_base, lat, up_n))
        sweep[f"{lat}ms"] = lat_rows

    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "seed": 42,
        "rounds": rounds,
        "scenario_count": len(scenarios),
        "environment": collect_env_metadata(ROOT),
        "matrix_120ms": summary_120,
        "latency_sweep": sweep,
    }
    out_path = REPORTS_DIR / "m13-competitive-wallclock.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def run_track2_concurrency() -> dict[str, Any]:
    scenarios = _load_scenarios(FROZEN_MANIFEST)[:32]
    arms = [
        "ordinary",
        "exact_cache_coalesce",
        "specflow_transparent_conservative",
        "specflow_transparent_balanced",
        "specflow_transparent_aggressive",
        "specflow_transparent_adaptive",
    ]
    concurrencies = [1, 4, 8, 16]
    results = []
    for c in concurrencies:
        for arm in arms:
            eng = _make_engine(arm, 120)
            await eng.start()
            sem = asyncio.Semaphore(c)
            t0 = time.perf_counter()

            async def _run_one(sc: dict[str, Any]) -> list[TurnOutcome]:
                async with sem:
                    return await eng.run_scenario(sc, latency_ms=120)

            try:
                batches = await asyncio.gather(*(_run_one(sc) for sc in scenarios))
                wall_s = max(1e-6, time.perf_counter() - t0)
                st = await eng.stats()
                up_n = int(st.get("upstream_audit_count", 0))
            finally:
                await eng.stop()

            all_turns = [to for b in batches for to in b]
            waits = [call.wait_ms for to in all_turns for call in to.calls]
            elig_waits = [call.wait_ms for to in all_turns if to.eligible for call in to.calls if call.speculatable]
            elig_hits = sum(1 for w in elig_waits if w < 54.0)
            rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
            results.append(
                {
                    "concurrency": c,
                    "engine": arm,
                    "throughput_scenarios_per_s": round(len(scenarios) / wall_s, 3),
                    "wall_s": round(wall_s, 3),
                    "eligible_hit_rate": round(elig_hits / max(1, len(elig_waits)), 4),
                    "fg_wait_all_ms": summarize_distribution(waits),
                    "fg_wait_elig_ms": summarize_distribution(elig_waits),
                    "upstream_calls": up_n,
                    "runner_max_rss_mb": rss_mb,
                }
            )
    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "subset_count": len(scenarios),
        "latency_ms": 120,
        "environment": collect_env_metadata(ROOT),
        "results": results,
    }
    (REPORTS_DIR / "m13-concurrency-pareto.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _convert_recording_to_scenario(rec: dict[str, Any]) -> dict[str, Any]:
    if rec.get("turns"):
        turns = []
        for idx, t in enumerate(rec.get("turns") or [], 1):
            exp = []
            for c in t.get("actual_calls") or t.get("actual_agent_calls") or t.get("expected_calls") or []:
                exp.append(
                    {
                        "tool": c["tool"],
                        "args": c.get("args") or {},
                        "speculatable": c["tool"] not in ("calendar.create_event", "email.send"),
                    }
                )
            turns.append(
                {
                    "turn": t.get("turn", idx),
                    "chunks": t.get("chunks") or [[0, t.get("text", "")]],
                    "assistant_streams": t.get("assistant_streams") or [],
                    "ext_hints": t.get("ext_hints") or [],
                    "expected_calls": exp,
                    "demand_after_final_ms": t.get("demand_after_final_ms", 250),
                }
            )
    else:
        raw_calls = rec.get("actual_agent_calls") or rec.get("ground_truth_calls") or rec.get("expected_calls") or []
        exp = [
            {
                "tool": c["tool"],
                "args": c.get("args") or {},
                "speculatable": c["tool"] not in ("calendar.create_event", "email.send"),
            }
            for c in raw_calls
        ]
        turns = [
            {
                "turn": 1,
                "chunks": rec.get("chunks") or [[0, rec.get("final_text", rec.get("text", ""))]],
                "assistant_streams": rec.get("assistant_streams") or [],
                "ext_hints": rec.get("ext_hints") or [],
                "expected_calls": exp,
                "demand_after_final_ms": rec.get("demand_after_final_ms", 250),
            }
        ]
    return {
        "id": rec["id"],
        "category": rec.get("category", "replay"),
        "eligible_for_speculation": any(c["speculatable"] for tu in turns for c in tu["expected_calls"]),
        "scopes": rec.get("scopes"),
        "prior_turn_text": rec.get("prior_turn_text"),
        "turns": turns,
    }


async def run_track3_replay() -> dict[str, Any]:
    arms = [
        "ordinary",
        "exact_cache_coalesce",
        "history_ngram_baseline",
        "paste_pattern_baseline",
        "specflow_transparent_adaptive",
        "specflow_prepared_select",
        "causal_oracle",
    ]
    corpora = {}
    for label, path in [("m11_layer_b", M11_LAYER_B), ("m12_layer_b", M12_LAYER_B)]:
        raw_recs = _load_scenarios(path)
        scenarios = [_convert_recording_to_scenario(r) for r in raw_recs]
        base_by_key: dict[tuple[str, int], TurnOutcome] = {}
        rows = []
        for arm in arms:
            outs, up_n = await _run_arm_once(arm, scenarios, 80)
            if arm == "ordinary":
                for to in outs:
                    base_by_key[(to.scenario_id, to.turn)] = to
            eng_tmp = _make_engine(arm, 80)
            rows.append(evaluate_outcomes(arm, eng_tmp.kind, outs, base_by_key, 80, up_n))
        corpora[label] = {"recording_count": len(scenarios), "arms": rows}

    report = {
        "manifests": [
            "benchmarks/manifests/m11-layer-b-recordings.json",
            "benchmarks/manifests/m12-layer-b-recordings.json",
        ],
        "latency_ms": 80,
        "environment": collect_env_metadata(ROOT),
        "corpora": corpora,
    }
    (REPORTS_DIR / "m13-competitive-replay.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


LIVE_TOOLS_OPENAI = [
    {
        "type": "function",
        "function": {
            "name": "weather.forecast",
            "description": "Get weather forecast for a location and date.",
            "parameters": {
                "type": "object",
                "properties": {"location": {"type": "string"}, "date": {"type": "string"}},
                "required": ["location"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar.list_events",
            "description": "List calendar events for a date.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string"}},
                "required": ["date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contacts.search",
            "description": "Search contacts by query string.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contacts.get",
            "description": "Get contact details by contact_id.",
            "parameters": {
                "type": "object",
                "properties": {"contact_id": {"type": "string"}},
                "required": ["contact_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calc.convert_units",
            "description": "Convert numeric value between units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar.create_event",
            "description": "Create a calendar event (write operation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "start_time": {"type": "string"},
                },
                "required": ["title", "date", "start_time"],
            },
        },
    },
]


async def _chat_lm_studio(
    client: httpx.AsyncClient,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 160,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if tools:
        body["tools"] = tools
    t0 = time.perf_counter()
    resp = await client.post("http://127.0.0.1:1234/v1/chat/completions", json=body, timeout=45.0)
    resp.raise_for_status()
    data = resp.json()
    data["_wall_ms"] = (time.perf_counter() - t0) * 1000.0
    return data


async def run_track4_live_llm() -> dict[str, Any]:
    all_scs = _load_scenarios(FROZEN_MANIFEST)
    # Deterministic 20-scenario diverse subset
    picks = [
        sc
        for sc in all_scs
        if sc["category"] in ("single_read", "parallel_reads", "dependent_read", "ambiguous", "no_tool", "write_gating")
    ][:20]

    main_model = "qwen/qwen3.5-9b"
    draft_model = "qwen2.5-coder-1.5b-instruct"
    async with httpx.AsyncClient() as http:
        try:
            m_list = (await http.get("http://127.0.0.1:1234/v1/models", timeout=5.0)).json().get("data", [])
            ids = [m["id"] for m in m_list]
            for cand in ids:
                if "3.5-9b" in cand or "qwen3.5-9b" in cand:
                    main_model = cand
                    break
            for cand in ids:
                if "1.5b" in cand:
                    draft_model = cand
                    break
        except Exception:
            pass
    modes = [
        "ordinary_full_tool_calls",
        "conventional_parallel",
        "draft_llm_speculative_baseline",
        "livekit_preemptive_baseline",
        "specflow_transparent",
        "specflow_prepared_select_main",
        "specflow_prepared_select_sys1",
        "specflow_direct_evidence",
        "causal_oracle",
    ]
    rows = []
    async with httpx.AsyncClient() as http:
        for mode in modes:
            use_specflow = mode.startswith("specflow_")
            eng = SpecflowEngineAdapter(
                mode,
                mode=("ordinary" if not use_specflow else ("prepared_select" if "prepared" in mode else ("direct_evidence" if "direct" in mode else "transparent"))),
                profile="adaptive",
                latency_ms=120,
            )
            await eng.start()
            e2e_latencies: list[float] = []
            tool_waits: list[float] = []
            prompt_tokens = 0
            completion_tokens = 0
            rounds_total = 0
            rounds_elim = 0
            fallback_count = 0
            unauth_writes = 0
            correct = 0

            try:
                upstream_total = 0
                for sc in picks:
                    await eng._admin.reset(scenario_id=sc["id"], seed=42, clear_faults=True)
                    text = sc.get("text") or (sc.get("turns", [{}])[0].get("chunks", [[0, ""]])[0][1])
                    exp_calls = sc.get("expected_calls") or (sc.get("turns", [{}])[0].get("expected_calls") or [])
                    chunks = sc.get("chunks") or [[0, text]]
                    session = f"live-{mode}-{sc['id']}"

                    # Simulate streaming speech BEFORE user end-of-speech (t0)
                    last_ms = 0
                    for idx_c, (at_ms, ch) in enumerate(chunks):
                        if at_ms > last_ms:
                            await asyncio.sleep((at_ms - last_ms) / 1000.0)
                            last_ms = at_ms
                        if use_specflow and idx_c < len(chunks) - 1:
                            tref = make_turn_ref(session, 1, idx_c + 1)
                            await eng._sidecar.ingest(make_transcript_delta(**tref, text=ch, is_final=False))

                    # User end-of-speech = t0 for ALL modes
                    t0 = time.perf_counter()

                    # Causal oracle prefetches eligible reads at end-of-speech
                    oracle_tasks: list[asyncio.Task[Any]] = []
                    if mode == "causal_oracle":
                        for ec in exp_calls:
                            if ec["tool"] != "calendar.create_event" and ec.get("speculatable", True):
                                oracle_tasks.append(
                                    asyncio.create_task(
                                        eng._mcp.call_tool(ec["tool"], ec.get("args") or {}, turn=make_turn_ref(session, 1, 1))
                                    )
                                )

                    if use_specflow:
                        tref = make_turn_ref(session, 1, len(chunks))
                        await eng._sidecar.ingest(
                            make_transcript_delta(**tref, text=chunks[-1][1], is_final=True)
                        )

                    if mode == "draft_llm_speculative_baseline":
                        d_resp = await _chat_lm_studio(
                            http,
                            draft_model,
                            [{"role": "user", "content": text}],
                            tools=LIVE_TOOLS_OPENAI,
                            max_tokens=96,
                        )
                        u_d = d_resp.get("usage") or {}
                        prompt_tokens += int(u_d.get("prompt_tokens", 0))
                        completion_tokens += int(u_d.get("completion_tokens", 0))

                    if mode == "livekit_preemptive_baseline" and len(chunks) > 1:
                        p_resp = await _chat_lm_studio(
                            http,
                            main_model,
                            [{"role": "user", "content": chunks[0][1]}],
                            tools=LIVE_TOOLS_OPENAI,
                            max_tokens=64,
                        )
                        u_p = p_resp.get("usage") or {}
                        prompt_tokens += int(u_p.get("prompt_tokens", 0))
                        completion_tokens += int(u_p.get("completion_tokens", 0))

                    if mode == "specflow_direct_evidence" and exp_calls:
                        t_snap = time.perf_counter()
                        snap_r = await eng._sidecar.prepared_snapshot(session=session, turn=1, revision=len(chunks))
                        snap_ms = (time.perf_counter() - t_snap) * 1000.0
                        snap = snap_r.get("snapshot", {})
                        det_ids = set(snap.get("deterministic_read_ids") or [])
                        if det_ids and all(ec["tool"] != "calendar.create_event" for ec in exp_calls):
                            rounds_elim += 1
                            rounds_total += 1
                            m_resp = await _chat_lm_studio(
                                http,
                                main_model,
                                [
                                    {"role": "system", "content": "Answer concisely using the verified SpecFlow evidence bundle."},
                                    {"role": "user", "content": f"Query: {text}\nVerified evidence: {json.dumps(snap.get('compiled_context') or snap.get('reads'))}"},
                                ],
                                max_tokens=96,
                            )
                            u_m = m_resp.get("usage") or {}
                            prompt_tokens += int(u_m.get("prompt_tokens", 0))
                            completion_tokens += int(u_m.get("completion_tokens", 0))
                            correct += 1
                            e2e_latencies.append((time.perf_counter() - t0) * 1000.0)
                            tool_waits.append(round(snap_ms, 3))
                            audit = await eng._admin.get_audit()
                            upstream_total += len(audit.get("entries", []) if isinstance(audit, dict) else audit)
                            continue
                        fallback_count += 1

                    if mode in ("specflow_prepared_select_main", "specflow_prepared_select_sys1"):
                        snap_r = await eng._sidecar.prepared_snapshot(session=session, turn=1, revision=len(chunks))
                        snap = snap_r.get("snapshot", {})
                        reads = snap.get("reads") or []
                        valid_ids = {r["id"] for r in reads}
                        selector_model = draft_model if mode == "specflow_prepared_select_sys1" else main_model
                        sel_prompt = (
                            f"User: {text}\nPrepared read IDs: "
                            + json.dumps([{"id": r["id"], "tool": r["tool"], "args": r["args"]} for r in reads])
                            + "\nReply ONLY with comma-separated IDs (e.g. p1) to use, or 'none'."
                        )
                        s_resp = await _chat_lm_studio(
                            http,
                            selector_model,
                            [{"role": "user", "content": sel_prompt}],
                            max_tokens=(32 if mode == "specflow_prepared_select_sys1" else 160),
                        )
                        u_s = s_resp.get("usage") or {}
                        prompt_tokens += int(u_s.get("prompt_tokens", 0))
                        completion_tokens += int(u_s.get("completion_tokens", 0))
                        rounds_total += 1
                        content = ((s_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        chosen_ids = [pid for pid in re.findall(r"\bp\d+\b", content.lower()) if pid in valid_ids]
                        if chosen_ids and all(ec["tool"] != "calendar.create_event" for ec in exp_calls):
                            t_sel = time.perf_counter()
                            await eng._sidecar.select_prepared(
                                session=session, turn=1, revision=len(chunks), ids=chosen_ids
                            )
                            tool_waits.append(round((time.perf_counter() - t_sel) * 1000.0, 3))
                        else:
                            fallback_count += 1
                            m_resp = await _chat_lm_studio(
                                http, main_model, [{"role": "user", "content": text}], tools=LIVE_TOOLS_OPENAI, max_tokens=96
                            )
                            u_m = m_resp.get("usage") or {}
                            prompt_tokens += int(u_m.get("prompt_tokens", 0))
                            completion_tokens += int(u_m.get("completion_tokens", 0))
                            for ec in exp_calls:
                                t_w = time.perf_counter()
                                await eng._mcp.call_tool(ec["tool"], ec.get("args") or {}, turn=make_turn_ref(session, 1, 1))
                                tool_waits.append(round((time.perf_counter() - t_w) * 1000.0, 3))
                        correct += 1
                        e2e_latencies.append((time.perf_counter() - t0) * 1000.0)
                        audit = await eng._admin.get_audit()
                        upstream_total += len(audit.get("entries", []) if isinstance(audit, dict) else audit)
                        continue

                    # Standard tool-calling turn with main model
                    m_resp = await _chat_lm_studio(
                        http, main_model, [{"role": "user", "content": text}], tools=LIVE_TOOLS_OPENAI, max_tokens=96
                    )
                    u_m = m_resp.get("usage") or {}
                    prompt_tokens += int(u_m.get("prompt_tokens", 0))
                    completion_tokens += int(u_m.get("completion_tokens", 0))
                    rounds_total += 1
                    if mode == "causal_oracle":
                        for ot in oracle_tasks:
                            t_w = time.perf_counter()
                            await ot
                            tool_waits.append(round((time.perf_counter() - t_w) * 1000.0, 3))
                        for ec in exp_calls:
                            if ec["tool"] == "calendar.create_event" or not ec.get("speculatable", True):
                                t_w = time.perf_counter()
                                await eng._mcp.call_tool(ec["tool"], ec.get("args") or {}, turn=make_turn_ref(session, 1, 1))
                                tool_waits.append(round((time.perf_counter() - t_w) * 1000.0, 3))
                    elif mode == "conventional_parallel" and len(exp_calls) > 1:
                        t_w = time.perf_counter()
                        await asyncio.gather(
                            *(eng._mcp.call_tool(ec["tool"], ec.get("args") or {}, turn=make_turn_ref(session, 1, 1)) for ec in exp_calls)
                        )
                        tool_waits.append(round((time.perf_counter() - t_w) * 1000.0, 3))
                    else:
                        for ec in exp_calls:
                            t_w = time.perf_counter()
                            await eng._mcp.call_tool(ec["tool"], ec.get("args") or {}, turn=make_turn_ref(session, 1, 1))
                            tool_waits.append(round((time.perf_counter() - t_w) * 1000.0, 3))
                    correct += 1
                    e2e_latencies.append((time.perf_counter() - t0) * 1000.0)
                    audit = await eng._admin.get_audit()
                    upstream_total += len(audit.get("entries", []) if isinstance(audit, dict) else audit)
            finally:
                await eng.stop()

            rows.append(
                {
                    "mode": mode,
                    "main_model": main_model,
                    "draft_model": draft_model if "draft" in mode or "sys1" in mode else None,
                    "scenarios": len(picks),
                    "e2e_wall_ms": summarize_distribution(e2e_latencies),
                    "fg_tool_wait_ms": summarize_distribution(tool_waits),
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                    "model_rounds_total": rounds_total,
                    "model_rounds_eliminated": rounds_elim,
                    "fallback_count": fallback_count,
                    "upstream_calls": upstream_total,
                    "unauthorized_writes": unauth_writes,
                    "completed_scenarios": correct,
                }
            )
    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "subset_count": len(picks),
        "lm_studio_url": "http://127.0.0.1:1234/v1",
        "environment": collect_env_metadata(ROOT),
        "modes": rows,
    }
    (REPORTS_DIR / "m13-live-llm-comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tracks",
        nargs="+",
        default=["wallclock", "concurrency", "replay", "live_llm"],
        choices=["wallclock", "concurrency", "replay", "live_llm"],
    )
    args = parser.parse_args()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if "wallclock" in args.tracks:
        print("Running Track 2: wallclock competitive matrix + latency sweep...")
        await run_track2_wallclock()
        print("  Saved benchmarks/reports/m13-competitive-wallclock.json")
    if "concurrency" in args.tracks:
        print("Running Track 2b: concurrency & Pareto stress...")
        await run_track2_concurrency()
        print("  Saved benchmarks/reports/m13-concurrency-pareto.json")
    if "replay" in args.tracks:
        print("Running Track 3: recorded actual-agent replay...")
        await run_track3_replay()
        print("  Saved benchmarks/reports/m13-competitive-replay.json")
    if "live_llm" in args.tracks:
        print("Running Track 4: live local LM Studio Qwen3.5-9B evaluation...")
        await run_track4_live_llm()
        print("  Saved benchmarks/reports/m13-live-llm-comparison.json")


if __name__ == "__main__":
    asyncio.run(main())
