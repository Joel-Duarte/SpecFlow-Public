from __future__ import annotations

import asyncio
import json
import resource
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

SUITE_DIR = Path(__file__).resolve().parent
ROOT = SUITE_DIR.parents[1]
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))
LAB_SRC = ROOT / "lab" / "src"
if str(LAB_SRC) not in sys.path:
    sys.path.insert(0, str(LAB_SRC))

from protocol import CallOutcome, TurnOutcome, collect_env_metadata, summarize_distribution
from specflow_lab.bench_runner import MockServerProcess, SpecflowServeProcess
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    MockAdminClient,
    SpecflowSidecarClient,
    make_assistant_delta,
    make_auth_context,
    make_barge_in,
    make_transcript_delta,
    make_turn_ref,
)

SPECFLOW_BIN = ROOT / "target/release/specflow"
FROZEN_MANIFEST = ROOT / "benchmarks/manifests/m13-frozen-suite.json"
OUT_PATH = ROOT / "benchmarks/reports/m13.1-matched-budget.json"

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
REQUIRED_SCOPES = {
    "weather.forecast": "weather.read",
    "location.resolve": "weather.read",
    "calendar.list_events": "calendar.read",
    "calendar.next_event": "calendar.read",
    "calendar.create_event": "calendar.write",
    "email.search": "email.read",
    "email.read": "email.read",
    "email.send": "email.send",
    "contacts.search": "contacts.read",
    "contacts.get": "contacts.read",
    "files.search": "files.read",
    "files.read": "files.read",
    "travel.search_flights": "travel.read",
    "products.search": "products.read",
    "calc.evaluate": "calc.read",
    "calc.convert_units": "calc.read",
}

BUDGETS = {
    "B1_tight": {"max_calls": 1, "max_cost": 2.0, "profile": "conservative", "min_conf": 0.65},
    "B2_moderate": {"max_calls": 2, "max_cost": 4.0, "profile": "balanced", "min_conf": 0.50},
    "B3_generous": {"max_calls": 4, "max_cost": 8.0, "profile": "balanced", "min_conf": 0.45},
    "B4_adaptive": {"max_calls": 12, "max_cost": 24.0, "profile": "adaptive", "min_conf": 0.40},
}


def _write_specflow_config(path: Path, *, is_baseline: bool, budget_key: str | None) -> None:
    if is_baseline or budget_key is None:
        path.write_text(
            '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n',
            encoding="utf-8",
        )
        return
    b = BUDGETS[budget_key]
    path.write_text(
        '[engine]\nmax_parallel_tools = 6\nreference_date = "2026-05-12"\n'
        '[prediction]\nbackend = "rules_then_sparse"\nschema_slot_extraction = true\n'
        f"max_candidates = 8\nmin_joint_confidence = {b['min_conf']}\nparallel_arg_hypotheses = true\n"
        f"[speculation]\ntransparent_beam = true\nmax_calls_per_turn = {b['max_calls']}\n"
        f"max_cost_units_per_turn = {b['max_cost']}\n"
        f'policy_profile = "{b["profile"]}"\ndependent_prediction = "continuous"\n'
        'dependent_dispatch = "freshness_aware"\n'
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


def _normalize_turns(scenario: dict[str, Any]) -> tuple[list[dict[str, Any]], int]:
    prior_shift = 0
    if scenario.get("prior_turn_text") and not scenario.get("turns"):
        prior_shift = 1
    turns = scenario.get("turns") or [
        {
            "turn": 1 + prior_shift,
            "chunks": scenario.get("chunks") or [[0, scenario.get("text", "")]],
            "assistant_streams": scenario.get("assistant_streams") or [],
            "ext_hints": scenario.get("ext_hints") or [],
            "expected_calls": scenario.get("expected_calls") or [],
            "barge_in_at_ms": scenario.get("barge_in_at_ms"),
            "demand_after_final_ms": scenario.get("demand_after_final_ms", 250),
        }
    ]
    return turns, prior_shift


class SpecflowRunner:
    def __init__(
        self,
        name: str,
        *,
        mode: str = "transparent",
        budget_key: str | None = "B2_moderate",
        latency_ms: int = 120,
    ) -> None:
        self.name = name
        self.implementation_kind = "baseline_reimpl" if mode == "ordinary" else "specflow_rust"
        self.mode = mode
        self.budget_key = budget_key
        self.latency_ms = latency_ms
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._mock: MockServerProcess | None = None
        self._srv: SpecflowServeProcess | None = None
        self._admin: MockAdminClient | None = None
        self._mcp: McpHttpClient | None = None
        self._sidecar: SpecflowSidecarClient | None = None
        self._upstream_audit_total = 0

    async def start(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix=f"sf-mb-{self.name}-")
        tmp = Path(self._tmp.name)
        cfg = tmp / "specflow.toml"
        pol = tmp / "policy.toml"
        is_base = self.mode == "ordinary"
        _write_specflow_config(cfg, is_baseline=is_base, budget_key=self.budget_key)
        _write_policy(pol, include_dependent=not is_base)
        self._mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=self.latency_ms)
        self._mock.start()
        self._srv = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant="A" if is_base else "F",
            upstream_http_url=self._mock.mcp_url,
            config_path=cfg,
            policy_path=pol,
            scopes=list(ALL_SCOPES),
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

    async def stop(self) -> None:
        if self._sidecar:
            await self._sidecar.__aexit__(None, None, None)
        if self._mcp:
            await self._mcp.__aexit__(None, None, None)
        if self._admin:
            await self._admin.__aexit__(None, None, None)
        if self._srv:
            self._srv.stop()
        if self._mock:
            self._mock.stop()
        if self._tmp:
            self._tmp.cleanup()

    async def run_scenario(self, scenario: dict[str, Any]) -> list[TurnOutcome]:
        assert self._admin and self._mcp and self._sidecar
        await self._admin.reset(scenario_id=scenario["id"], seed=42, clear_faults=True)
        for f in scenario.get("faults") or []:
            await self._admin.set_faults(f)
        session = f"mb-{self.name}-{scenario['id']}"
        scopes = scenario.get("scopes") or list(ALL_SCOPES)
        # Match sidecar auth_context scopes cleanly to ALL_SCOPES when full, or explicit scenario scopes
        auth_ctx = (
            make_auth_context(tenant="tenant-lab", principal="user-lab", scopes=scopes)
            if scenario.get("scopes") is not None
            else None
        )
        turns, prior_shift = _normalize_turns(scenario)
        if prior_shift:
            await self._sidecar.ingest(
                make_transcript_delta(**make_turn_ref(session, 1, 1), text=scenario["prior_turn_text"], is_final=True),
                auth_context=auth_ctx,
            )

        outcomes: list[TurnOutcome] = []
        for t in turns:
            turn_num = int(t.get("turn", 1))
            t_start = time.perf_counter()
            chunks = t.get("chunks") or [[0, t.get("text", "")]]
            last_ms = 0
            rev = 0
            for i, (at_ms, text) in enumerate(chunks):
                if at_ms > last_ms:
                    await asyncio.sleep((at_ms - last_ms) / 1000.0)
                    last_ms = at_ms
                rev += 1
                await self._sidecar.ingest(
                    make_transcript_delta(
                        **make_turn_ref(session, turn_num, rev),
                        text=text,
                        is_final=(i == len(chunks) - 1),
                    ),
                    auth_context=auth_ctx,
                )
            barge_in = False
            if t.get("barge_in_at_ms") is not None:
                rev += 1
                await self._sidecar.ingest(
                    make_barge_in(**make_turn_ref(session, turn_num, rev)),
                    auth_context=auth_ctx,
                )
                barge_in = True
            for h in t.get("ext_hints") or []:
                await self._sidecar.external_candidate_hint(
                    session=session,
                    turn=turn_num,
                    revision=rev,
                    tool=h["tool"],
                    args=h.get("args") or {},
                    confidence=float(h.get("confidence", 0.9)),
                    source=h.get("source", "external_audio"),
                    auth_context=auth_ctx,
                )
            for a in t.get("assistant_streams") or []:
                asst_text = a if isinstance(a, str) else a["text"]
                await self._sidecar.ingest(
                    make_assistant_delta(**make_turn_ref(session, turn_num, rev), text=asst_text, is_final=True),
                    auth_context=auth_ctx,
                )
            demand_ms = float(t.get("demand_after_final_ms", scenario.get("demand_after_final_ms", 250)))
            if demand_ms > 0:
                await asyncio.sleep(demand_ms / 1000.0)

            exp_calls = t.get("expected_calls") or []
            calls_out: list[CallOutcome] = []
            if self.mode == "prepared_select" and exp_calls and not barge_in:
                snap_resp = await self._sidecar.prepared_snapshot(
                    session=session, turn=turn_num, revision=rev, auth_context=auth_ctx
                )
                snap = snap_resp.get("snapshot", {})
                reads_map = {
                    (r["tool"], json.dumps(json.loads(r["args"]), sort_keys=True)): r["id"]
                    for r in (snap.get("reads") or [])
                }
                matched_ids = []
                for ec in exp_calls:
                    ek = (ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))
                    if ec["tool"] not in WRITE_TOOLS and ek in reads_map:
                        matched_ids.append(reads_map[ek])
                sel_by_key: dict[tuple[str, str], CallOutcome] = {}
                if matched_ids:
                    t_sel = time.perf_counter()
                    sel_resp = await self._sidecar.select_prepared(
                        session=session, turn=turn_num, revision=rev, ids=matched_ids, auth_context=auth_ctx
                    )
                    sel_ms = (time.perf_counter() - t_sel) * 1000.0
                    per_ms = sel_ms / max(1, len(matched_ids))
                    for out in sel_resp.get("outcomes") or []:
                        if out.get("outcome") == "served":
                            o_args = json.loads(out["args"]) if isinstance(out["args"], str) else out["args"]
                            ok_key = (out["tool"], json.dumps(o_args, sort_keys=True))
                            sel_by_key[ok_key] = CallOutcome(
                                tool=out["tool"],
                                args=o_args,
                                ok=True,
                                is_error=bool(out["response"].get("is_error", False)),
                                payload=out["response"]["payload"],
                                wait_ms=round(per_ms, 3),
                                speculatable=True,
                            )
                for idx_ec, ec in enumerate(exp_calls):
                    ek = (ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))
                    if ek in sel_by_key:
                        calls_out.append(sel_by_key[ek])
                    else:
                        if idx_ec > 0:
                            await asyncio.sleep(0.10)
                        calls_out.append(await self._call_mcp(ec, session, turn_num, rev, scopes))
            else:
                for idx_ec, ec in enumerate(exp_calls):
                    if idx_ec > 0:
                        await asyncio.sleep(0.10)
                    calls_out.append(await self._call_mcp(ec, session, turn_num, rev, scopes))

            wall_ms = (time.perf_counter() - t_start) * 1000.0
            outcomes.append(
                TurnOutcome(
                    scenario_id=scenario["id"],
                    category=scenario.get("category", "unknown"),
                    eligible=bool(scenario.get("eligible_for_speculation", False)),
                    turn=turn_num,
                    calls=calls_out,
                    turn_wall_ms=round(wall_ms, 3),
                    barge_in_cancelled=barge_in,
                )
            )
        audit = await self._admin.get_audit()
        audit_list = audit if isinstance(audit, list) else audit.get("entries", audit.get("calls", audit.get("records", [])))
        self._upstream_audit_total += len(audit_list)
        return outcomes

    async def _call_mcp(
        self, ec: dict[str, Any], session: str, turn_num: int, rev: int, scopes: list[str]
    ) -> CallOutcome:
        assert self._mcp
        tool = ec["tool"]
        args = ec.get("args") or {}
        speculatable = bool(ec.get("speculatable", True))
        req_scope = REQUIRED_SCOPES.get(tool)
        if req_scope and req_scope not in scopes and self.mode == "ordinary":
            # Enforce matched scenario scope on ordinary baseline just like engine
            return CallOutcome(
                tool=tool,
                args=args,
                ok=False,
                is_error=True,
                payload={"error": f"unauthorized: missing {req_scope}"},
                wait_ms=0.05,
                authorized=False,
                speculatable=speculatable,
            )
        t0 = time.perf_counter()
        try:
            raw = await self._mcp.call_tool(tool, args, turn=make_turn_ref(session, turn_num, rev))
            w_ms = (time.perf_counter() - t0) * 1000.0
            payload = raw.get("structuredContent") if isinstance(raw, dict) else raw
            return CallOutcome(
                tool=tool,
                args=args,
                ok=True,
                is_error=bool(raw.get("isError", False)) if isinstance(raw, dict) else False,
                payload=payload,
                wait_ms=round(w_ms, 3),
                speculatable=speculatable,
            )
        except McpClientError as exc:
            w_ms = (time.perf_counter() - t0) * 1000.0
            return CallOutcome(
                tool=tool,
                args=args,
                ok=False,
                is_error=True,
                payload={"error": str(exc)},
                wait_ms=round(w_ms, 3),
                authorized="scope" not in str(exc).lower() and "unauthorized" not in str(exc).lower(),
                speculatable=speculatable,
            )

    async def stats(self) -> dict[str, Any]:
        assert self._sidecar
        st = (await self._sidecar.stats()).get("stats", {})
        return {
            "upstream_audit_count": self._upstream_audit_total,
            "speculative_dispatches": st.get("speculative_dispatches", 0),
            "cache_hits": st.get("cache_hits", 0),
        }


class AlgorithmicBaselineRunner:
    """Isolated baseline & algorithmic reimplementation runner against MockServerProcess."""

    def __init__(
        self,
        name: str,
        *,
        strategy: str,
        max_spec_per_turn: int = 2,
        latency_ms: int = 120,
    ) -> None:
        self.name = name
        self.strategy = strategy
        self.max_spec_per_turn = max_spec_per_turn
        self.latency_ms = latency_ms
        self.implementation_kind = (
            "oracle"
            if strategy == "causal_oracle"
            else (
                "algorithmic_reimpl"
                if strategy in ("history_ngram_reimpl", "paste_inspired_reimpl")
                else "baseline_reimpl"
            )
        )
        self._mock: MockServerProcess | None = None
        self._admin: MockAdminClient | None = None
        self._mcp: McpHttpClient | None = None
        self._cache: dict[tuple[str, str, str], Any] = {}
        self._inflight: dict[tuple[str, str, str], asyncio.Task[Any]] = {}
        # History n-gram: maps prev_tool -> list of (next_tool, args)
        self._ngram_next: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
        # PASTE parameter-passing edges: prev_tool -> (child_tool, coll_key, field_key, arg_name)
        self._param_edges: dict[str, list[tuple[str, str, str, str]]] = defaultdict(list)
        self._upstream_audit_total = 0
        self._spec_dispatches = 0

    async def start(self) -> None:
        self._mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=self.latency_ms)
        self._mock.start()
        self._admin = MockAdminClient(self._mock.admin_base_url)
        self._mcp = McpHttpClient(self._mock.mcp_url)
        await self._admin.__aenter__()
        await self._mcp.__aenter__()
        self._cache.clear()
        self._inflight.clear()
        self._ngram_next.clear()
        self._param_edges.clear()
        self._upstream_audit_total = 0
        self._spec_dispatches = 0

    async def stop(self) -> None:
        for t in list(self._inflight.values()):
            t.cancel()
        if self._mcp:
            await self._mcp.__aexit__(None, None, None)
        if self._admin:
            await self._admin.__aexit__(None, None, None)
        if self._mock:
            self._mock.stop()

    def _ck(self, scopes: list[str], tool: str, args: dict[str, Any]) -> tuple[str, str, str]:
        return (",".join(sorted(scopes)), tool, json.dumps(args, sort_keys=True))

    async def _fetch(
        self,
        scopes: list[str],
        tool: str,
        args: dict[str, Any],
        *,
        session: str,
        turn: int,
        cacheable: bool = True,
        speculative: bool = False,
    ) -> tuple[bool, bool, Any, float]:
        assert self._mcp
        t0 = time.perf_counter()
        req_scope = REQUIRED_SCOPES.get(tool)
        if req_scope and req_scope not in scopes:
            return (False, True, {"error": f"unauthorized: missing {req_scope}"}, round((time.perf_counter() - t0) * 1000.0, 3))
        ck = self._ck(scopes, tool, args)
        if cacheable and tool not in WRITE_TOOLS and ck in self._cache:
            return (True, False, self._cache[ck], round((time.perf_counter() - t0) * 1000.0, 3))
        if ck in self._inflight:
            res = await self._inflight[ck]
            return (res[0], res[1], res[2], round((time.perf_counter() - t0) * 1000.0, 3))

        async def _do():
            if speculative:
                self._spec_dispatches += 1
            raw = await self._mcp.call_tool(tool, args, turn=make_turn_ref(session, turn, 1))
            payload = raw.get("structuredContent") if isinstance(raw, dict) else raw
            is_err = bool(raw.get("isError", False)) if isinstance(raw, dict) else False
            if cacheable and tool not in WRITE_TOOLS and not is_err:
                self._cache[ck] = payload
            return (True, is_err, payload)

        task = asyncio.create_task(_do())
        self._inflight[ck] = task
        try:
            ok, is_err, payload = await task
            return (ok, is_err, payload, round((time.perf_counter() - t0) * 1000.0, 3))
        except McpClientError as exc:
            return (False, True, {"error": str(exc)}, round((time.perf_counter() - t0) * 1000.0, 3))
        finally:
            self._inflight.pop(ck, None)

    async def run_scenario(self, scenario: dict[str, Any]) -> list[TurnOutcome]:
        assert self._admin
        await self._admin.reset(scenario_id=scenario["id"], seed=42, clear_faults=True)
        for f in scenario.get("faults") or []:
            await self._admin.set_faults(f)
        session = f"mb-{self.name}-{scenario['id']}"
        scopes = scenario.get("scopes") or list(ALL_SCOPES)
        turns, _ = _normalize_turns(scenario)
        outcomes: list[TurnOutcome] = []
        for t in turns:
            turn_num = int(t.get("turn", 1))
            t_start = time.perf_counter()
            chunks = t.get("chunks") or [[0, t.get("text", "")]]
            exp_calls = t.get("expected_calls") or []
            oracle_tasks: list[asyncio.Task[Any]] = []
            if self.strategy == "causal_oracle" and t.get("barge_in_at_ms") is None:
                for ec in exp_calls:
                    if ec["tool"] not in WRITE_TOOLS and ec.get("speculatable", True):
                        oracle_tasks.append(
                            asyncio.create_task(
                                self._fetch(scopes, ec["tool"], ec.get("args") or {}, session=session, turn=turn_num, speculative=True)
                            )
                        )
            last_ms = 0
            for at_ms, _ in chunks:
                if at_ms > last_ms:
                    await asyncio.sleep((at_ms - last_ms) / 1000.0)
                    last_ms = at_ms
            demand_ms = float(t.get("demand_after_final_ms", scenario.get("demand_after_final_ms", 250)))
            if demand_ms > 0:
                await asyncio.sleep(demand_ms / 1000.0)

            calls_out: list[CallOutcome] = []
            spec_used = 0
            if self.strategy == "conventional_parallel" and len(exp_calls) > 1:
                res = await asyncio.gather(
                    *(self._fetch(scopes, ec["tool"], ec.get("args") or {}, session=session, turn=turn_num, cacheable=False) for ec in exp_calls)
                )
                for ec, (ok, is_err, payload, w_ms) in zip(exp_calls, res):
                    calls_out.append(
                        CallOutcome(
                            tool=ec["tool"],
                            args=ec.get("args") or {},
                            ok=ok,
                            is_error=is_err,
                            payload=payload,
                            wait_ms=w_ms,
                            speculatable=bool(ec.get("speculatable", True)),
                        )
                    )
            else:
                prev_tool: str | None = None
                prev_payload: Any = None
                for idx_ec, ec in enumerate(exp_calls):
                    if idx_ec > 0:
                        await asyncio.sleep(0.10)
                    tool = ec["tool"]
                    args = ec.get("args") or {}
                    ok, is_err, payload, w_ms = await self._fetch(scopes, tool, args, session=session, turn=turn_num)
                    if tool in WRITE_TOOLS and ok and not is_err:
                        self._cache.clear()
                    calls_out.append(
                        CallOutcome(
                            tool=tool,
                            args=args,
                            ok=ok,
                            is_error=is_err,
                            payload=payload,
                            wait_ms=w_ms,
                            speculatable=bool(ec.get("speculatable", True)),
                        )
                    )
                    if self.strategy == "history_ngram_reimpl" and tool not in WRITE_TOOLS:
                        if prev_tool:
                            hist = self._ngram_next[prev_tool]
                            if (tool, args) not in hist:
                                hist.append((tool, args))
                        for ntool, nargs in self._ngram_next.get(tool, [])[: self.max_spec_per_turn]:
                            if spec_used < self.max_spec_per_turn and ntool not in WRITE_TOOLS:
                                spec_used += 1
                                asyncio.create_task(
                                    self._fetch(scopes, ntool, nargs, session=session, turn=turn_num, speculative=True)
                                )
                    if self.strategy == "paste_inspired_reimpl" and prev_tool and isinstance(prev_payload, dict) and tool not in WRITE_TOOLS:
                        for ak, av in args.items():
                            if isinstance(av, (str, int)):
                                for pk, pv in prev_payload.items():
                                    if isinstance(pv, list) and pv and isinstance(pv[0], dict):
                                        for fk, fv in pv[0].items():
                                            if fv == av:
                                                edge = (tool, pk, fk, ak)
                                                if edge not in self._param_edges[prev_tool]:
                                                    self._param_edges[prev_tool].append(edge)
                    if self.strategy == "paste_inspired_reimpl" and tool in self._param_edges and isinstance(payload, dict):
                        for ctool, c_ptr, f_ptr, c_arg in self._param_edges[tool]:
                            if spec_used >= self.max_spec_per_turn:
                                break
                            items = payload.get(c_ptr)
                            if isinstance(items, list) and items and isinstance(items[0], dict) and f_ptr in items[0]:
                                spec_used += 1
                                asyncio.create_task(
                                    self._fetch(scopes, ctool, {c_arg: items[0][f_ptr]}, session=session, turn=turn_num, speculative=True)
                                )
                    prev_tool = tool
                    prev_payload = payload

            wall_ms = (time.perf_counter() - t_start) * 1000.0
            outcomes.append(
                TurnOutcome(
                    scenario_id=scenario["id"],
                    category=scenario.get("category", "unknown"),
                    eligible=bool(scenario.get("eligible_for_speculation", False)),
                    turn=turn_num,
                    calls=calls_out,
                    turn_wall_ms=round(wall_ms, 3),
                )
            )
        audit = await self._admin.get_audit()
        audit_list = audit if isinstance(audit, list) else audit.get("entries", audit.get("calls", audit.get("records", [])))
        self._upstream_audit_total += len(audit_list)
        return outcomes

    async def stats(self) -> dict[str, Any]:
        return {"upstream_audit_count": self._upstream_audit_total, "speculative_dispatches": self._spec_dispatches}


def _evaluate(
    arm_name: str,
    impl_kind: str,
    budget_label: str,
    outcomes: list[TurnOutcome],
    base_by_key: dict[tuple[str, int], TurnOutcome],
    latency_ms: int,
    upstream_calls: int,
    spec_dispatches: int,
) -> dict[str, Any]:
    waits_all: list[float] = []
    waits_elig: list[float] = []
    turn_walls: list[float] = []
    total_calls = 0
    elig_calls = 0
    hits_all = 0
    hits_elig = 0
    equiv_raw = 0
    equiv_semantic = 0
    equiv_hits = 0
    hit_thresh = max(8.0, latency_ms * 0.45)

    for to in outcomes:
        turn_walls.append(to.turn_wall_ms)
        base = base_by_key.get((to.scenario_id, to.turn))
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
            same_raw = True
            same_sem = True
            if base is not None and idx < len(base.calls):
                bc = base.calls[idx]
                same_raw = (c.ok == bc.ok) and (c.is_error == bc.is_error) and (c.payload == bc.payload)
                # Semantic equivalence treats matching error-state (both failed/rejected) as equivalent
                same_sem = same_raw or (c.is_error and bc.is_error)
            if same_raw:
                equiv_raw += 1
            if same_sem:
                equiv_semantic += 1
                if is_hit:
                    equiv_hits += 1

    return {
        "engine": arm_name,
        "implementation_kind": impl_kind,
        "budget": budget_label,
        "latency_ms": latency_ms,
        "total_calls": total_calls,
        "elig_calls": elig_calls,
        "unconditional_hit_rate": round(hits_all / max(1, total_calls), 4),
        "eligible_hit_rate": round(hits_elig / max(1, elig_calls), 4),
        "returned_result_equivalence_raw_pct": round(100.0 * equiv_raw / max(1, total_calls), 2),
        "returned_result_equivalence_semantic_pct": round(100.0 * equiv_semantic / max(1, total_calls), 2),
        "consumed_spec_equivalence_pct": round(100.0 * equiv_hits / max(1, hits_all), 2) if hits_all else 100.0,
        "tool_wait_all_ms": summarize_distribution(waits_all),
        "tool_wait_elig_ms": summarize_distribution(waits_elig),
        "turn_wall_ms": summarize_distribution(turn_walls),
        "upstream_calls": upstream_calls,
        "speculative_dispatches": spec_dispatches,
        "runner_max_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2),
    }


def _make_arm(spec: tuple[str, str, str | None], latency_ms: int) -> Any:
    arm_name, kind, arg = spec
    if kind == "specflow_transparent":
        return SpecflowRunner(arm_name, mode="transparent", budget_key=arg, latency_ms=latency_ms)
    if kind == "specflow_prepared":
        return SpecflowRunner(arm_name, mode="prepared_select", budget_key=arg, latency_ms=latency_ms)
    if kind == "ordinary":
        return SpecflowRunner(arm_name, mode="ordinary", budget_key=None, latency_ms=latency_ms)
    max_spec = int(arg) if arg is not None else 0
    return AlgorithmicBaselineRunner(arm_name, strategy=kind, max_spec_per_turn=max_spec, latency_ms=latency_ms)


async def _run_arm_once(spec: tuple[str, str, str | None], scenarios: list[dict[str, Any]], latency_ms: int) -> tuple[str, list[TurnOutcome], int, int]:
    eng = _make_arm(spec, latency_ms)
    await eng.start()
    outs: list[TurnOutcome] = []
    try:
        for sc in scenarios:
            outs.extend(await eng.run_scenario(sc))
        st = await eng.stats()
    finally:
        await eng.stop()
    return spec[0], outs, int(st.get("upstream_audit_count", 0)), int(st.get("speculative_dispatches", 0))


async def _verify_post_write_mutation() -> dict[str, Any]:
    """Verify valid calendar.create_event (with end_time) invalidates prior read cache."""
    eng_ord = SpecflowRunner("mut_ord", mode="ordinary", budget_key=None, latency_ms=40)
    eng_sf = SpecflowRunner("mut_sf", mode="transparent", budget_key="B2_moderate", latency_ms=40)
    await eng_ord.start()
    await eng_sf.start()
    sc = {
        "id": "m13_1_valid_mut_check",
        "category": "resource_mutation_invalidation",
        "eligible_for_speculation": True,
        "turns": [
            {
                "turn": 1,
                "chunks": [[0, "List calendar events today."]],
                "expected_calls": [{"tool": "calendar.list_events", "args": {"date": "today"}, "speculatable": True}],
                "demand_after_final_ms": 150,
            },
            {
                "turn": 2,
                "chunks": [[0, "Create a calendar event Sync today at 15:00."]],
                "expected_calls": [
                    {
                        "tool": "calendar.create_event",
                        "args": {
                            "title": "Sync 1",
                            "start_time": "2026-05-12T15:00:00+01:00",
                            "end_time": "2026-05-12T16:00:00+01:00",
                        },
                        "speculatable": False,
                    }
                ],
                "demand_after_final_ms": 50,
            },
            {
                "turn": 3,
                "chunks": [[0, "List calendar events today."]],
                "expected_calls": [{"tool": "calendar.list_events", "args": {"date": "today"}, "speculatable": True}],
                "demand_after_final_ms": 150,
            },
        ],
    }
    try:
        o_ord = await eng_ord.run_scenario(sc)
        o_sf = await eng_sf.run_scenario(sc)
    finally:
        await eng_ord.stop()
        await eng_sf.stop()
    t3_ord = o_ord[2].calls[0].payload
    t3_sf = o_sf[2].calls[0].payload
    return {
        "write_ok": not o_sf[1].calls[0].is_error,
        "post_write_read_matches_ordinary": t3_ord == t3_sf,
        "ord_events_count": len((t3_ord or {}).get("events", [])),
        "sf_events_count": len((t3_sf or {}).get("events", [])),
    }


async def main() -> None:
    scenarios = json.loads(FROZEN_MANIFEST.read_text(encoding="utf-8"))["scenarios"]

    # Matched-budget matrix at 120 ms (3 alternating rounds)
    budget_specs: list[tuple[str, str, str | None, str, str]] = [
        ("ordinary", "ordinary", None, "baseline_reimpl", "B0_none"),
        ("exact_cache_coalesce", "exact_cache", "0", "baseline_reimpl", "B0_cache_only"),
        ("conventional_parallel", "conventional_parallel", "0", "baseline_reimpl", "B0_parallel"),
        ("history_ngram_b1", "history_ngram_reimpl", "1", "algorithmic_reimpl", "B1_tight"),
        ("paste_inspired_b1", "paste_inspired_reimpl", "1", "algorithmic_reimpl", "B1_tight"),
        ("specflow_b1_tight", "specflow_transparent", "B1_tight", "specflow_rust", "B1_tight"),
        ("history_ngram_b2", "history_ngram_reimpl", "2", "algorithmic_reimpl", "B2_moderate"),
        ("paste_inspired_b2", "paste_inspired_reimpl", "2", "algorithmic_reimpl", "B2_moderate"),
        ("specflow_b2_moderate", "specflow_transparent", "B2_moderate", "specflow_rust", "B2_moderate"),
        ("specflow_b3_generous", "specflow_transparent", "B3_generous", "specflow_rust", "B3_generous"),
        ("specflow_b4_adaptive", "specflow_transparent", "B4_adaptive", "specflow_rust", "B4_adaptive"),
        ("specflow_prepared_b4", "specflow_prepared", "B4_adaptive", "specflow_rust", "B4_adaptive"),
        ("causal_oracle", "causal_oracle", "12", "oracle", "oracle"),
    ]

    rounds = 3
    sem = asyncio.Semaphore(4)
    agg: dict[str, list[TurnOutcome]] = {s[0]: [] for s in budget_specs}
    up_counts: dict[str, list[int]] = {s[0]: [] for s in budget_specs}
    sp_counts: dict[str, list[int]] = {s[0]: [] for s in budget_specs}
    base_by_key: dict[tuple[str, int], TurnOutcome] = {}

    async def _run_r(sp):
        async with sem:
            return await _run_arm_once((sp[0], sp[1], sp[2]), scenarios, 120)

    for r in range(rounds):
        order = budget_specs if r % 2 == 0 else list(reversed(budget_specs))
        res_r = await asyncio.gather(*(_run_r(sp) for sp in order))
        for name, outs, up_n, sp_n in res_r:
            agg[name].extend(outs)
            up_counts[name].append(up_n)
            sp_counts[name].append(sp_n)
            if name == "ordinary" and r == 0:
                for to in outs:
                    base_by_key[(to.scenario_id, to.turn)] = to

    matched_budget_rows = []
    for name, _, _, impl_kind, b_label in budget_specs:
        avg_up = round(sum(up_counts[name]) / len(up_counts[name]), 1)
        avg_sp = round(sum(sp_counts[name]) / len(sp_counts[name]), 1)
        matched_budget_rows.append(
            _evaluate(name, impl_kind, b_label, agg[name], base_by_key, 120, int(avg_up), int(avg_sp))
        )

    # Latency tier sweep: cheap local (5 ms, 15 ms) vs slower remote (400 ms)
    sweep_specs = [
        ("ordinary", "ordinary", None, "baseline_reimpl", "B0_none"),
        ("exact_cache_coalesce", "exact_cache", "0", "baseline_reimpl", "B0_cache_only"),
        ("paste_inspired_b2", "paste_inspired_reimpl", "2", "algorithmic_reimpl", "B2_moderate"),
        ("specflow_b1_tight", "specflow_transparent", "B1_tight", "specflow_rust", "B1_tight"),
        ("specflow_b2_moderate", "specflow_transparent", "B2_moderate", "specflow_rust", "B2_moderate"),
        ("specflow_b4_adaptive", "specflow_transparent", "B4_adaptive", "specflow_rust", "B4_adaptive"),
        ("causal_oracle", "causal_oracle", "12", "oracle", "oracle"),
    ]
    latency_tiers: dict[str, list[dict[str, Any]]] = {}
    for lat in (5, 15, 400):
        res_t = await asyncio.gather(*(_run_arm_once((sp[0], sp[1], sp[2]), scenarios, lat) for sp in sweep_specs))
        t_base: dict[tuple[str, int], TurnOutcome] = {}
        by_name: dict[str, tuple[list[TurnOutcome], int, int]] = {}
        for name, outs, up_n, sp_n in res_t:
            by_name[name] = (outs, up_n, sp_n)
            if name == "ordinary":
                for to in outs:
                    t_base[(to.scenario_id, to.turn)] = to
        rows_t = []
        for name, _, _, impl_kind, b_label in sweep_specs:
            outs, up_n, sp_n = by_name[name]
            rows_t.append(_evaluate(name, impl_kind, b_label, outs, t_base, lat, up_n, sp_n))
        latency_tiers[f"{lat}ms"] = rows_t

    mut_check = await _verify_post_write_mutation()

    report = {
        "manifest": "benchmarks/manifests/m13-frozen-suite.json",
        "scenario_count": len(scenarios),
        "rounds_at_120ms": rounds,
        "external_speculative_tools_repo_present": Path("/tmp/specflow-m13-competitors/speculative-tools").is_dir(),
        "environment": collect_env_metadata(ROOT),
        "matched_budget_120ms": matched_budget_rows,
        "latency_tiers": latency_tiers,
        "post_write_mutation_check": mut_check,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved {OUT_PATH}")
    for row in matched_budget_rows:
        print(
            f"  120ms {row['engine']:22s} ({row['implementation_kind']:18s}) | "
            f"elig_hit={row['eligible_hit_rate']*100:5.1f}% | up={row['upstream_calls']:3d} | "
            f"spec={row['speculative_dispatches']:3d} | p50={row['tool_wait_elig_ms']['p50']:6.2f}ms | "
            f"raw_eq={row['returned_result_equivalence_raw_pct']:6.2f}% sem_eq={row['returned_result_equivalence_semantic_pct']:6.2f}%"
        )
    print("Post-write mutation check:", mut_check)


if __name__ == "__main__":
    asyncio.run(main())
