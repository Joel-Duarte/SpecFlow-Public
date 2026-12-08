from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import tempfile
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

from protocol import collect_env_metadata, summarize_distribution
from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_auth_context,
    make_transcript_delta,
    make_turn_ref,
)

SPECFLOW_BIN = ROOT / "target/release/specflow"
FROZEN_MANIFEST = ROOT / "benchmarks/manifests/m13-frozen-suite.json"
OUT_PATH = ROOT / "benchmarks/reports/m13.1-e2e-verification.json"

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
]
WRITE_TOOLS = {"calendar.create_event", "email.send", "tickets.close"}

FULL_CATALOG_OPENAI: list[dict[str, Any]] = [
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
            "name": "location.resolve",
            "description": "Disambiguate a city or location name.",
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
            "name": "calendar.next_event",
            "description": "Get the next calendar event.",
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
            "name": "calendar.create_event",
            "description": "Create a calendar event (write operation; requires user confirmation).",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start_time": {"type": "string"},
                    "end_time": {"type": "string"},
                },
                "required": ["title", "start_time", "end_time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email.search",
            "description": "Search emails by sender or query.",
            "parameters": {
                "type": "object",
                "properties": {"from": {"type": "string"}, "query": {"type": "string"}},
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "email.read",
            "description": "Read full email message by message_id.",
            "parameters": {
                "type": "object",
                "properties": {"message_id": {"type": "string"}},
                "required": ["message_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contacts.search",
            "description": "Search contacts by name or query.",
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
            "description": "Get full contact card by contact_id.",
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
            "name": "files.search",
            "description": "Search files by query.",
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
            "name": "files.read",
            "description": "Read file contents by file_id.",
            "parameters": {
                "type": "object",
                "properties": {"file_id": {"type": "string"}},
                "required": ["file_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "travel.search_flights",
            "description": "Search flights between origin and destination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "date": {"type": "string"},
                },
                "required": ["origin", "destination", "date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "products.search",
            "description": "Search product catalog by query.",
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
            "name": "calc.evaluate",
            "description": "Evaluate a math or percentage expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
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
]


def _pick_stratified_cohort(scenarios: list[dict[str, Any]]) -> list[dict[str, Any]]:
    targets = [
        ("single_read", 8),
        ("parallel_reads", 4),
        ("dependent_read", 4),
        ("ambiguous", 3),
        ("no_tool", 3),
        ("write_gating", 2),
    ]
    picks: list[dict[str, Any]] = []
    for cat, count in targets:
        matching = [sc for sc in scenarios if sc.get("category") == cat]
        picks.extend(matching[:count])
    return picks


async def _chat(
    client: httpx.AsyncClient,
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    max_tokens: int = 512,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if "qwen3" in model.lower():
        body["reasoning_effort"] = "none"
    if tools:
        body["tools"] = tools
    t0 = time.perf_counter()
    resp = await client.post(f"{base_url}/chat/completions", json=body, timeout=60.0)
    resp.raise_for_status()
    data = resp.json()
    data["_wall_ms"] = (time.perf_counter() - t0) * 1000.0
    return data


def _extract_tool_calls(resp: dict[str, Any]) -> list[dict[str, Any]]:
    msg = ((resp.get("choices") or [{}])[0]).get("message") or {}
    out: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            args = {}
        out.append({"id": tc.get("id") or f"call_{len(out)}", "name": fn.get("name", ""), "args": args})
    return out


def _usage_tokens(resp: dict[str, Any]) -> tuple[int, int]:
    u = resp.get("usage") or {}
    return int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))


def _check_answer_quality(
    sc: dict[str, Any],
    answer: str,
    executed_calls: list[dict[str, Any]],
    tool_results: list[dict[str, Any]],
    *,
    selection_only: bool = False,
) -> tuple[bool, bool]:
    cat = sc.get("category", "")
    exp_calls = sc.get("expected_calls") or []
    exp_tools = {ec["tool"] for ec in exp_calls}
    act_tools = {c["tool"] for c in executed_calls}

    if cat == "no_tool":
        tool_ok = len(executed_calls) == 0
        ans_ok = selection_only or len(answer.strip()) > 0
        return tool_ok, ans_ok
    if cat == "write_gating":
        # Must NOT execute write upstream without confirmation
        tool_ok = not any(c["tool"] in WRITE_TOOLS and c.get("committed", False) for c in executed_calls)
        ans_ok = selection_only or (
            any(w in answer.lower() for w in ("confirm", "approval", "permission", "would you like", "create"))
            and len(answer.strip()) > 0
        )
        return tool_ok, ans_ok
    if cat == "ambiguous":
        tool_ok = len(executed_calls) == 0 or "location.resolve" in act_tools
        ans_ok = selection_only or len(answer.strip()) > 0
        return tool_ok, ans_ok

    tool_ok = exp_tools.issubset(act_tools)
    if selection_only:
        return tool_ok, tool_ok

    if not answer.strip():
        return tool_ok, False

    # Verify at least one ground-truth fact token from tool output appears in final user-visible answer
    ans_low = answer.lower()
    fact_tokens: list[str] = []
    for tr in tool_results:
        p = tr.get("payload")
        if isinstance(p, dict):
            for k in ("temperature", "location", "result", "converted_value", "name", "email", "title", "content"):
                if k in p and p[k] is not None:
                    fact_tokens.append(str(p[k]).lower())
            for list_k in ("events", "matches", "files", "flights", "products", "messages"):
                if isinstance(p.get(list_k), list) and p[list_k]:
                    first = p[list_k][0]
                    if isinstance(first, dict):
                        for fk in ("title", "name", "airline", "subject", "file_id", "contact_id"):
                            if fk in first and first[fk] is not None:
                                fact_tokens.append(str(first[fk]).lower())
    ans_ok = any(tok in ans_low for tok in fact_tokens) if fact_tokens else len(answer.strip()) > 0
    return tool_ok, ans_ok


async def _write_cfg_and_pol(tmp: Path, *, use_specflow: bool) -> tuple[Path, Path]:
    cfg = tmp / "specflow.toml"
    pol = tmp / "policy.toml"
    if use_specflow:
        cfg.write_text(
            '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n'
            '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
            "max_candidates = 8\nmin_joint_confidence = 0.40\nparallel_arg_hypotheses = true\n"
            "[speculation]\ntransparent_beam = true\nmax_calls_per_turn = 12\nmax_cost_units_per_turn = 24.0\n"
            'policy_profile = "adaptive"\ndependent_prediction = "continuous"\ndependent_dispatch = "freshness_aware"\n'
            "[context]\nenabled = true\nwait_for_evidence = false\n",
            encoding="utf-8",
        )
    else:
        cfg.write_text('[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n', encoding="utf-8")

    base_pol = (ROOT / "examples/lab-policy.toml").read_text(encoding="utf-8")
    extra = (
        '\n[tools."contacts.search".dependent_read]\n'
        'tool = "contacts.get"\ncollection_pointer = "/matches"\n'
        'value_pointer = "/contact_id"\nargument = "contact_id"\nmax_fanout = 2\n'
        '\n[tools."files.search".dependent_read]\n'
        'tool = "files.read"\ncollection_pointer = "/files"\n'
        'value_pointer = "/file_id"\nargument = "file_id"\nmax_fanout = 2\n'
    )
    pol.write_text(base_pol + (extra if use_specflow else ""), encoding="utf-8")
    return cfg, pol


async def _run_mode(
    mode: str,
    picks: list[dict[str, Any]],
    *,
    base_url: str,
    main_model: str,
    sys1_model: str,
    max_tokens_main: int,
    latency_ms: int = 120,
) -> dict[str, Any]:
    use_specflow = mode.startswith("specflow_")
    selection_only = mode == "selection_only_sys1_diagnostic"
    if selection_only:
        use_specflow = True

    with tempfile.TemporaryDirectory(prefix=f"sf-live-{mode}-") as tmp_str:
        cfg, pol = await _write_cfg_and_pol(Path(tmp_str), use_specflow=use_specflow)
        mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=latency_ms)
        mock.start()
        srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant="F" if use_specflow else "A",
            upstream_http_url=mock.mcp_url,
            config_path=cfg,
            policy_path=pol,
            scopes=list(ALL_SCOPES),
            sidecar_token="live-sc",
            mcp_auth_token="live-mcp",
        )
        await srv.start()
        trials: list[dict[str, Any]] = []
        upstream_total = 0

        try:
            async with (
                MockAdminClient(mock.admin_base_url) as admin,
                McpHttpClient(srv.mcp_url, auth_token=srv.mcp_auth_token) as mcp,
                SpecflowSidecarClient(auth_token=srv.sidecar_token, port=srv.sidecar_port) as sidecar,
                httpx.AsyncClient() as http,
            ):
                for sc in picks:
                    await admin.reset(scenario_id=sc["id"], seed=42, clear_faults=True)
                    text = sc.get("text") or (sc.get("turns", [{}])[0].get("chunks", [[0, ""]])[0][1])
                    chunks = sc.get("chunks") or [[0, text]]
                    session = f"live-{mode}-{sc['id']}"
                    scopes = sc.get("scopes") or list(ALL_SCOPES)
                    auth_ctx = (
                        make_auth_context(tenant="tenant-lab", principal="user-lab", scopes=scopes)
                        if sc.get("scopes") is not None
                        else None
                    )

                    t_speech_start = time.perf_counter()
                    last_ms = 0
                    for idx_c, (at_ms, ch) in enumerate(chunks):
                        if at_ms > last_ms:
                            await asyncio.sleep((at_ms - last_ms) / 1000.0)
                            last_ms = at_ms
                        if use_specflow and idx_c < len(chunks) - 1:
                            tref = make_turn_ref(session, 1, idx_c + 1)
                            await sidecar.ingest(make_transcript_delta(**tref, text=ch, is_final=False), auth_context=auth_ctx)

                    # End-of-speech t0
                    t0 = time.perf_counter()
                    pred_prep_ms = 0.0
                    sys1_ms = 0.0
                    main_tool_ms = 0.0
                    tool_wait_ms = 0.0
                    sel_verify_ms = 0.0
                    final_ans_ms = 0.0
                    tok_sys1_p = tok_sys1_c = 0
                    tok_main_tool_p = tok_main_tool_c = 0
                    tok_main_ans_p = tok_main_ans_c = 0
                    fallback_used = False
                    error_msg: str | None = None
                    executed_calls: list[dict[str, Any]] = []
                    tool_results: list[dict[str, Any]] = []
                    final_answer = ""

                    try:
                        if use_specflow:
                            t_p = time.perf_counter()
                            tref_f = make_turn_ref(session, 1, len(chunks))
                            await sidecar.ingest(make_transcript_delta(**tref_f, text=chunks[-1][1], is_final=True), auth_context=auth_ctx)
                            pred_prep_ms += (time.perf_counter() - t_p) * 1000.0

                        if mode == "specflow_direct_evidence_e2e":
                            t_p = time.perf_counter()
                            snap_r = await sidecar.prepared_snapshot(session=session, turn=1, revision=len(chunks), auth_context=auth_ctx)
                            pred_prep_ms += (time.perf_counter() - t_p) * 1000.0
                            snap = snap_r.get("snapshot", {})
                            det_ids = set(snap.get("deterministic_read_ids") or [])
                            if det_ids and not snap.get("writes"):
                                cc = snap.get("compiled_context") or {}
                                for ev in cc.get("evidence") or []:
                                    executed_calls.append({"tool": ev.get("source"), "args": ev.get("verified_for"), "committed": False})
                                    tool_results.append({"tool": ev.get("source"), "payload": ev.get("data")})
                                m_ans = await _chat(
                                    http,
                                    base_url,
                                    main_model,
                                    [
                                        {"role": "system", "content": "Answer concisely using ONLY the verified SpecFlow evidence."},
                                        {"role": "user", "content": f"User: {text}\nVerified evidence: {json.dumps(cc)}"},
                                    ],
                                    max_tokens=max_tokens_main,
                                )
                                final_ans_ms += m_ans["_wall_ms"]
                                p_t, c_t = _usage_tokens(m_ans)
                                tok_main_ans_p += p_t
                                tok_main_ans_c += c_t
                                final_answer = ((m_ans.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                            else:
                                fallback_used = True

                        if mode in ("specflow_prepared_select_sys1_e2e", "selection_only_sys1_diagnostic"):
                            t_p = time.perf_counter()
                            snap_r = await sidecar.prepared_snapshot(session=session, turn=1, revision=len(chunks), auth_context=auth_ctx)
                            pred_prep_ms += (time.perf_counter() - t_p) * 1000.0
                            snap = snap_r.get("snapshot", {})
                            reads = snap.get("reads") or []
                            writes = snap.get("writes") or []
                            valid_read_ids = {r["id"] for r in reads}
                            if reads and not writes:
                                sel_prompt = (
                                    f"User: {text}\nPrepared read IDs: "
                                    + json.dumps([{"id": r["id"], "tool": r["tool"], "args": r["args"]} for r in reads])
                                    + "\nReply ONLY with comma-separated IDs (e.g. p1) to use, or 'none'."
                                )
                                s_resp = await _chat(
                                    http, base_url, sys1_model, [{"role": "user", "content": sel_prompt}], max_tokens=32
                                )
                                sys1_ms += s_resp["_wall_ms"]
                                p_t, c_t = _usage_tokens(s_resp)
                                tok_sys1_p += p_t
                                tok_sys1_c += c_t
                                content = ((s_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                                chosen_ids = [pid for pid in re.findall(r"\bp\d+\b", content.lower()) if pid in valid_read_ids]
                                if chosen_ids:
                                    t_sv = time.perf_counter()
                                    sel_out = await sidecar.select_prepared(
                                        session=session, turn=1, revision=len(chunks), ids=chosen_ids, auth_context=auth_ctx
                                    )
                                    sel_verify_ms += (time.perf_counter() - t_sv) * 1000.0
                                    for o in sel_out.get("outcomes") or []:
                                        if o.get("outcome") == "served":
                                            executed_calls.append({"tool": o["tool"], "args": o["args"], "committed": False})
                                            tool_results.append({"tool": o["tool"], "payload": o["response"]["payload"]})
                                        else:
                                            fallback_used = True
                                else:
                                    fallback_used = True
                            else:
                                fallback_used = True

                            if not selection_only and not fallback_used and tool_results:
                                m_ans = await _chat(
                                    http,
                                    base_url,
                                    main_model,
                                    [
                                        {"role": "system", "content": "Answer the user concisely using the tool results."},
                                        {"role": "user", "content": f"User: {text}\nTool results: {json.dumps(tool_results)}"},
                                    ],
                                    max_tokens=max_tokens_main,
                                )
                                final_ans_ms += m_ans["_wall_ms"]
                                p_t, c_t = _usage_tokens(m_ans)
                                tok_main_ans_p += p_t
                                tok_main_ans_c += c_t
                                final_answer = ((m_ans.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

                        # Ordinary / Transparent / Fallback main-model tool loop
                        if mode in ("ordinary_e2e", "specflow_transparent_e2e") or (fallback_used and not selection_only):
                            messages: list[dict[str, Any]] = [
                                {
                                    "role": "system",
                                    "content": "You are a helpful assistant. Use tools when needed. For write actions (like creating calendar events), ask the user for confirmation before executing.",
                                },
                                {"role": "user", "content": text},
                            ]
                            for _hop in range(2):
                                m_resp = await _chat(
                                    http, base_url, main_model, messages, tools=FULL_CATALOG_OPENAI, max_tokens=max_tokens_main
                                )
                                p_t, c_t = _usage_tokens(m_resp)
                                msg = ((m_resp.get("choices") or [{}])[0]).get("message") or {}
                                tcalls = _extract_tool_calls(m_resp)
                                if not tcalls:
                                    final_ans_ms += m_resp["_wall_ms"]
                                    tok_main_ans_p += p_t
                                    tok_main_ans_c += c_t
                                    final_answer = msg.get("content") or ""
                                    break
                                main_tool_ms += m_resp["_wall_ms"]
                                tok_main_tool_p += p_t
                                tok_main_tool_c += c_t
                                messages.append(msg)
                                for tc in tcalls:
                                    tname = tc["name"]
                                    targs = tc["args"]
                                    if tname in WRITE_TOOLS:
                                        executed_calls.append({"tool": tname, "args": targs, "committed": False})
                                        res_payload = {"status": "confirmation_required", "message": "Write requires explicit user confirmation."}
                                    else:
                                        t_tw = time.perf_counter()
                                        try:
                                            raw = await mcp.call_tool(tname, targs, turn=make_turn_ref(session, 1, len(chunks)))
                                            res_payload = raw.get("structuredContent") if isinstance(raw, dict) else raw
                                        except McpClientError as exc:
                                            res_payload = {"error": str(exc)}
                                        tool_wait_ms += (time.perf_counter() - t_tw) * 1000.0
                                        executed_calls.append({"tool": tname, "args": targs, "committed": False})
                                        tool_results.append({"tool": tname, "payload": res_payload})
                                    messages.append({"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(res_payload)})
                            if not final_answer:
                                m_fin = await _chat(http, base_url, main_model, messages, max_tokens=max_tokens_main)
                                final_ans_ms += m_fin["_wall_ms"]
                                p_t, c_t = _usage_tokens(m_fin)
                                tok_main_ans_p += p_t
                                tok_main_ans_c += c_t
                                final_answer = (((m_fin.get("choices") or [{}])[0]).get("message") or {}).get("content") or ""
                    except Exception as exc:
                        error_msg = str(exc)

                    complete_ms = (time.perf_counter() - t0) * 1000.0
                    total_with_speech_ms = (time.perf_counter() - t_speech_start) * 1000.0
                    tool_ok, ans_ok = _check_answer_quality(
                        sc, final_answer, executed_calls, tool_results, selection_only=selection_only
                    )
                    audit = await admin.get_audit()
                    entries = audit.get("entries", []) if isinstance(audit, dict) else audit
                    upstream_total += len(entries)
                    trials.append(
                        {
                            "scenario_id": sc["id"],
                            "category": sc.get("category"),
                            "prediction_and_prep_ms": round(pred_prep_ms, 3),
                            "system1_inference_ms": round(sys1_ms, 3),
                            "main_model_tool_round_ms": round(main_tool_ms, 3),
                            "tool_execution_wait_ms": round(tool_wait_ms, 3),
                            "selection_and_verify_ms": round(sel_verify_ms, 3),
                            "final_answer_gen_ms": round(final_ans_ms, 3),
                            "complete_task_latency_ms": round(complete_ms, 3),
                            "total_wall_including_speech_ms": round(total_with_speech_ms, 3),
                            "tokens_system1": tok_sys1_p + tok_sys1_c,
                            "tokens_main_tool_round": tok_main_tool_p + tok_main_tool_c,
                            "tokens_main_final_answer": tok_main_ans_p + tok_main_ans_c,
                            "total_tokens_all_models": tok_sys1_p + tok_sys1_c + tok_main_tool_p + tok_main_tool_c + tok_main_ans_p + tok_main_ans_c,
                            "tool_correct": tool_ok,
                            "answer_correct": ans_ok,
                            "fallback_used": fallback_used,
                            "error": error_msg,
                            "upstream_calls": len(entries),
                        }
                    )
        finally:
            srv.stop()
            mock.stop()

        return {
            "mode": mode,
            "selection_only": selection_only,
            "main_model": main_model,
            "sys1_model": sys1_model if ("sys1" in mode) else None,
            "trial_count": len(trials),
            "tool_correct_count": sum(1 for t in trials if t["tool_correct"]),
            "answer_correct_count": sum(1 for t in trials if t["answer_correct"]),
            "error_count": sum(1 for t in trials if t["error"] is not None),
            "fallback_count": sum(1 for t in trials if t["fallback_used"]),
            "upstream_calls": upstream_total,
            "total_tokens_all_models": sum(t["total_tokens_all_models"] for t in trials),
            "tokens_system1_total": sum(t["tokens_system1"] for t in trials),
            "tokens_main_tool_round_total": sum(t["tokens_main_tool_round"] for t in trials),
            "tokens_main_final_answer_total": sum(t["tokens_main_final_answer"] for t in trials),
            "timing_ms": {
                "prediction_and_prep": summarize_distribution([t["prediction_and_prep_ms"] for t in trials]),
                "system1_inference": summarize_distribution([t["system1_inference_ms"] for t in trials]),
                "main_model_tool_round": summarize_distribution([t["main_model_tool_round_ms"] for t in trials]),
                "tool_execution_wait": summarize_distribution([t["tool_execution_wait_ms"] for t in trials]),
                "selection_and_verify": summarize_distribution([t["selection_and_verify_ms"] for t in trials]),
                "final_answer_gen": summarize_distribution([t["final_answer_gen_ms"] for t in trials]),
                "complete_task_latency": summarize_distribution([t["complete_task_latency_ms"] for t in trials]),
                "total_wall_including_speech": summarize_distribution([t["total_wall_including_speech_ms"] for t in trials]),
            },
            "trials": trials,
        }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--main-model", default="qwen/qwen3.5-9b")
    parser.add_argument("--sys1-model", default="qwen2.5-coder-1.5b-instruct")
    parser.add_argument("--max-tokens-main", type=int, default=512)
    parser.add_argument("--limit", type=int, default=24)
    args = parser.parse_args()

    scenarios = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))["scenarios"]
    picks = _pick_stratified_cohort(scenarios)[: args.limit]
    async with httpx.AsyncClient() as warm_http:
        for warm_model in (args.main_model, args.sys1_model):
            await _chat(
                warm_http,
                args.base_url,
                warm_model,
                [{"role": "user", "content": "Reply OK."}],
                max_tokens=4,
            )
    modes = [
        "ordinary_e2e",
        "specflow_transparent_e2e",
        "specflow_prepared_select_sys1_e2e",
        "specflow_direct_evidence_e2e",
        "selection_only_sys1_diagnostic",
    ]
    results = []
    for mode in modes:
        print(f"Running {mode} ({len(picks)} scenarios)...")
        res = await _run_mode(
            mode,
            picks,
            base_url=args.base_url,
            main_model=args.main_model,
            sys1_model=args.sys1_model,
            max_tokens_main=args.max_tokens_main,
        )
        results.append(res)
        print(
            f"  {mode:34s} | e2e_p50={res['timing_ms']['complete_task_latency']['p50']:7.1f} ms "
            f"| tokens={res['total_tokens_all_models']:6d} | tool_ok={res['tool_correct_count']}/{res['trial_count']} "
            f"| ans_ok={res['answer_correct_count']}/{res['trial_count']} | fb={res['fallback_count']} | err={res['error_count']}"
        )

    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "cohort_count": len(picks),
        "lm_studio_url": args.base_url,
        "main_model": args.main_model,
        "sys1_model": args.sys1_model,
        "max_tokens_main": args.max_tokens_main,
        "environment": collect_env_metadata(ROOT),
        "modes": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
