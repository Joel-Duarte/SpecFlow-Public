from __future__ import annotations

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
    make_transcript_delta,
    make_turn_ref,
)
from protocol import CallOutcome, TurnOutcome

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
    "tickets.read",
    "tickets.write",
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


def _write_policy(path: Path, include_dependent: bool = False) -> None:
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


async def _call_mcp_one(
    mcp: McpHttpClient,
    tool: str,
    args: dict[str, Any],
    *,
    session: str,
    turn: int,
    revision: int = 1,
    speculatable: bool = True,
    idempotency_key: str | None = None,
) -> CallOutcome:
    t0 = time.perf_counter()
    try:
        raw = await mcp.call_tool(
            tool,
            args,
            turn=make_turn_ref(session, turn, revision),
        )
        wait_ms = (time.perf_counter() - t0) * 1000.0
        payload = raw.get("structuredContent") if isinstance(raw, dict) else raw
        return CallOutcome(
            tool=tool,
            args=args,
            ok=True,
            is_error=bool(raw.get("isError", False)) if isinstance(raw, dict) else False,
            payload=payload,
            wait_ms=round(wait_ms, 3),
            speculatable=speculatable,
        )
    except McpClientError as exc:
        wait_ms = (time.perf_counter() - t0) * 1000.0
        return CallOutcome(
            tool=tool,
            args=args,
            ok=False,
            is_error=True,
            payload={"error": str(exc)},
            wait_ms=round(wait_ms, 3),
            authorized="scope" not in str(exc).lower() and "unauthorized" not in str(exc).lower(),
            speculatable=speculatable,
        )


class SpecflowEngineAdapter:
    def __init__(
        self,
        name: str,
        *,
        mode: str = "transparent",  # "ordinary" | "transparent" | "prepared_select" | "direct_evidence"
        profile: str = "adaptive",
        latency_ms: int = 120,
    ) -> None:
        self.name = name
        self.kind = "baseline" if mode == "ordinary" else "specflow"
        self.mode = mode
        self.profile = profile
        self.latency_ms = latency_ms
        self._tmp: tempfile.TemporaryDirectory[str] | None = None
        self._mock: MockServerProcess | None = None
        self._srv: SpecflowServeProcess | None = None
        self._admin: MockAdminClient | None = None
        self._mcp: McpHttpClient | None = None
        self._sidecar: SpecflowSidecarClient | None = None
        self._upstream_calls = 0
        self._upstream_audit_total = 0

    async def start(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix=f"sf-bench-{self.name}-")
        tmp = Path(self._tmp.name)
        cfg = tmp / "specflow.toml"
        pol = tmp / "policy.toml"
        is_base = self.mode == "ordinary"
        _write_config(cfg, self.profile, is_baseline=is_base)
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
            sidecar_token="bench-sc",
            mcp_auth_token="bench-mcp",
        )
        await self._srv.start()
        self._admin = MockAdminClient(self._mock.admin_base_url)
        self._mcp = McpHttpClient(self._srv.mcp_url, auth_token=self._srv.mcp_auth_token)
        self._sidecar = SpecflowSidecarClient(auth_token=self._srv.sidecar_token, port=self._srv.sidecar_port)
        await self._admin.__aenter__()
        await self._mcp.__aenter__()
        await self._sidecar.__aenter__()
        self._upstream_calls = 0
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

    async def run_scenario(
        self,
        scenario: dict[str, Any],
        *,
        mock_admin: Any = None,
        latency_ms: int = 120,
    ) -> list[TurnOutcome]:
        assert self._admin and self._mcp and self._sidecar
        await self._admin.reset(scenario_id=scenario["id"], seed=42, clear_faults=True)
        for f in scenario.get("faults") or []:
            await self._admin.set_faults(f)
        session = f"bench-{self.name}-{scenario['id']}"
        scopes = scenario.get("scopes") or list(ALL_SCOPES)
        auth_ctx = (
            None
            if set(scopes) == set(ALL_SCOPES)
            else make_auth_context(tenant="tenant-lab", principal="user-lab", scopes=scopes)
        )
        outcomes: list[TurnOutcome] = []
        prior_turn_shift = 0
        if scenario.get("prior_turn_text") and not scenario.get("turns"):
            t0_ref = make_turn_ref(session, 1, 1)
            await self._sidecar.ingest(
                make_transcript_delta(**t0_ref, text=scenario["prior_turn_text"], is_final=True),
                auth_context=auth_ctx,
            )
            prior_turn_shift = 1
        turns = scenario.get("turns") or [
            {
                "turn": 1 + prior_turn_shift,
                "chunks": scenario.get("chunks") or [[0, scenario.get("text", "")]],
                "assistant_streams": scenario.get("assistant_streams") or [],
                "ext_hints": scenario.get("ext_hints") or [],
                "expected_calls": scenario.get("expected_calls") or [],
                "barge_in_at_ms": scenario.get("barge_in_at_ms"),
                "demand_after_final_ms": scenario.get("demand_after_final_ms", 250),
            }
        ]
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
                tref = make_turn_ref(session, turn_num, rev)
                await self._sidecar.ingest(
                    make_transcript_delta(**tref, text=text, is_final=(i == len(chunks) - 1)),
                    auth_context=auth_ctx,
                )
            barge_in = False
            if t.get("barge_in_at_ms") is not None:
                rev += 1
                tref = make_turn_ref(session, turn_num, rev)
                await self._sidecar.ingest(make_barge_in(**tref), auth_context=auth_ctx)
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

            # Execute expected calls using the configured decision mode
            exp_calls = t.get("expected_calls") or []
            calls_out: list[CallOutcome] = []
            rounds_elim = 0
            if self.mode == "direct_evidence" and exp_calls and not barge_in:
                snap_resp = await self._sidecar.prepared_snapshot(
                    session=session, turn=turn_num, revision=rev, auth_context=auth_ctx
                )
                snap = snap_resp.get("snapshot", {})
                det_ids = set(snap.get("deterministic_read_ids") or [])
                ready_by_key = {
                    (r["tool"], json.dumps(json.loads(r["args"]), sort_keys=True)): r
                    for r in (snap.get("reads") or [])
                    if r.get("status") == "ready"
                }
                all_ready = True
                for ec in exp_calls:
                    ek = (ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))
                    if ec["tool"] in WRITE_TOOLS or ek not in ready_by_key:
                        all_ready = False
                        break
                if all_ready and exp_calls and any(ready_by_key[(ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))]["id"] in det_ids for ec in exp_calls):
                    rounds_elim = 1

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
                remaining = []
                for ec in exp_calls:
                    ek = (ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))
                    if ec["tool"] not in WRITE_TOOLS and ek in reads_map:
                        matched_ids.append(reads_map[ek])
                    else:
                        remaining.append(ec)
                sel_by_key: dict[tuple[str, str], CallOutcome] = {}
                if matched_ids:
                    t_sel = time.perf_counter()
                    sel_resp = await self._sidecar.select_prepared(
                        session=session, turn=turn_num, revision=rev, ids=matched_ids, auth_context=auth_ctx
                    )
                    sel_ms = (time.perf_counter() - t_sel) * 1000.0
                    per_ms = sel_ms / max(1, len(matched_ids))
                    for out in sel_resp.get("outcomes") or []:
                        if out.get("kind") == "read_result":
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
                for ec in exp_calls:
                    ek = (ec["tool"], json.dumps(ec.get("args") or {}, sort_keys=True))
                    if ek in sel_by_key:
                        calls_out.append(sel_by_key[ek])
                    else:
                        calls_out.append(
                            await _call_mcp_one(
                                self._mcp,
                                ec["tool"],
                                ec.get("args") or {},
                                session=session,
                                turn=turn_num,
                                revision=rev,
                                speculatable=bool(ec.get("speculatable", True)),
                                idempotency_key=ec.get("idempotency_key"),
                            )
                        )
            else:
                for idx_ec, ec in enumerate(exp_calls):
                    if idx_ec > 0:
                        await asyncio.sleep(0.10)
                    calls_out.append(
                        await _call_mcp_one(
                            self._mcp,
                            ec["tool"],
                            ec.get("args") or {},
                            session=session,
                            turn=turn_num,
                            revision=rev,
                            speculatable=bool(ec.get("speculatable", True)),
                            idempotency_key=ec.get("idempotency_key"),
                        )
                    )
            wall_ms = (time.perf_counter() - t_start) * 1000.0
            outcomes.append(
                TurnOutcome(
                    scenario_id=scenario["id"],
                    category=scenario.get("category", "unknown"),
                    eligible=bool(scenario.get("eligible_for_speculation", False)),
                    turn=turn_num,
                    calls=calls_out,
                    turn_wall_ms=round(wall_ms, 3),
                    model_rounds=1,
                    model_rounds_eliminated=rounds_elim,
                    barge_in_cancelled=barge_in,
                )
            )
        audit = await self._admin.get_audit()
        audit_list = audit if isinstance(audit, list) else audit.get("entries", audit.get("calls", audit.get("records", [])))
        self._upstream_audit_total += len(audit_list)
        return outcomes

    async def stats(self) -> dict[str, Any]:
        assert self._sidecar and self._admin
        st = await self._sidecar.stats()
        return {"sidecar": st, "upstream_audit_count": self._upstream_audit_total}


class DirectMockBaselineEngine:
    """Implements ordinary-free direct baselines against the exact same MockServerProcess:
    - exact_cache_coalesce
    - conventional_parallel
    - history_ngram_baseline (faithful or external joelvarun/speculative-tools)
    - paste_pattern_baseline (faithful PASTE arXiv:2603.18897)
    - causal_oracle
    """

    def __init__(self, name: str, *, strategy: str, latency_ms: int = 120) -> None:
        self.name = name
        self.kind = (
            "oracle"
            if strategy == "causal_oracle"
            else ("faithful_baseline" if strategy in ("history_ngram", "paste_pattern") else "baseline")
        )
        self.strategy = strategy
        self.latency_ms = latency_ms
        self._mock: MockServerProcess | None = None
        self._admin: MockAdminClient | None = None
        self._mcp: McpHttpClient | None = None
        self._cache: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._inflight: dict[tuple[str, str, str], asyncio.Task[Any]] = {}
        self._transitions: dict[str, str] = {}
        self._param_edges: dict[str, tuple[str, str, str, str]] = {}
        self._upstream_calls = 0
        self._upstream_audit_total = 0
        self._ngram_predictor: Any = None
        if strategy == "history_ngram":
            ext_path = Path("/tmp/specflow-m13-competitors/speculative-tools")
            if ext_path.exists() and str(ext_path) not in sys.path:
                sys.path.insert(0, str(ext_path))
                try:
                    from speculative_tools import NGramPredictor

                    self._ngram_predictor = NGramPredictor(n=2, max_predictions=3)
                    self.kind = "external"
                except Exception:
                    self._ngram_predictor = None

    async def start(self) -> None:
        self._mock = MockServerProcess(specflow_bin=SPECFLOW_BIN, fixed_latency_ms=self.latency_ms)
        self._mock.start()
        self._admin = MockAdminClient(self._mock.admin_base_url)
        self._mcp = McpHttpClient(self._mock.mcp_url)
        await self._admin.__aenter__()
        await self._mcp.__aenter__()
        self._cache.clear()
        self._inflight.clear()
        self._upstream_calls = 0
        self._upstream_audit_total = 0

    async def stop(self) -> None:
        for t in list(self._inflight.values()):
            t.cancel()
        if self._mcp:
            await self._mcp.__aexit__(None, None, None)
        if self._admin:
            await self._admin.__aexit__(None, None, None)
        if self._mock:
            self._mock.stop()

    def _cache_key(self, scopes: list[str], tool: str, args: dict[str, Any]) -> tuple[str, str, str]:
        return (",".join(sorted(scopes)), tool, json.dumps(args, sort_keys=True))

    async def _fetch(self, scopes: list[str], tool: str, args: dict[str, Any], *, session: str, turn: int, cacheable: bool = True) -> tuple[bool, bool, Any, float]:
        assert self._mcp
        t0 = time.perf_counter()
        req_scope = REQUIRED_SCOPES.get(tool)
        if req_scope and req_scope not in scopes:
            return (False, True, {"error": f"unauthorized: missing {req_scope}"}, round((time.perf_counter() - t0) * 1000.0, 3))
        ck = self._cache_key(scopes, tool, args)
        if cacheable and tool not in WRITE_TOOLS and ck in self._cache:
            return (True, False, self._cache[ck], round((time.perf_counter() - t0) * 1000.0, 3))
        if ck in self._inflight:
            res = await self._inflight[ck]
            return (res[0], res[1], res[2], round((time.perf_counter() - t0) * 1000.0, 3))

        async def _do():
            self._upstream_calls += 1
            raw = await self._mcp.call_tool(tool, args, turn=make_turn_ref(session, turn, 1))
            payload = raw.get("structuredContent") if isinstance(raw, dict) else raw
            is_err = bool(raw.get("isError", False)) if isinstance(raw, dict) else False
            if cacheable and tool not in WRITE_TOOLS and not is_err:
                self._cache[ck] = payload
            return (True, is_err, payload)

        task = asyncio.create_task(_do())
        self._inflight[ck] = task
        t0 = time.perf_counter()
        try:
            ok, is_err, payload = await task
            return (ok, is_err, payload, round((time.perf_counter() - t0) * 1000.0, 3))
        except McpClientError as exc:
            return (False, True, {"error": str(exc)}, round((time.perf_counter() - t0) * 1000.0, 3))
        finally:
            self._inflight.pop(ck, None)

    async def run_scenario(
        self,
        scenario: dict[str, Any],
        *,
        mock_admin: Any = None,
        latency_ms: int = 120,
    ) -> list[TurnOutcome]:
        assert self._admin
        await self._admin.reset(scenario_id=scenario["id"], seed=42, clear_faults=True)
        for f in scenario.get("faults") or []:
            await self._admin.set_faults(f)
        session = f"bench-{self.name}-{scenario['id']}"
        scopes = scenario.get("scopes") or list(ALL_SCOPES)
        turns = scenario.get("turns") or [
            {
                "turn": 1,
                "chunks": scenario.get("chunks") or [[0, scenario.get("text", "")]],
                "expected_calls": scenario.get("expected_calls") or [],
                "barge_in_at_ms": scenario.get("barge_in_at_ms"),
                "demand_after_final_ms": scenario.get("demand_after_final_ms", 250),
            }
        ]
        outcomes: list[TurnOutcome] = []
        for t in turns:
            turn_num = int(t.get("turn", 1))
            t_start = time.perf_counter()
            chunks = t.get("chunks") or [[0, t.get("text", "")]]
            exp_calls = t.get("expected_calls") or []

            # Causal oracle dispatches eligible reads at earliest chunk time
            oracle_tasks: list[asyncio.Task[Any]] = []
            if self.strategy == "causal_oracle" and t.get("barge_in_at_ms") is None:
                for ec in exp_calls:
                    if ec["tool"] not in WRITE_TOOLS and ec.get("speculatable", True):
                        oracle_tasks.append(
                            asyncio.create_task(
                                self._fetch(scopes, ec["tool"], ec.get("args") or {}, session=session, turn=turn_num)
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
            if self.strategy == "conventional_parallel" and len(exp_calls) > 1:
                results = await asyncio.gather(
                    *(
                        self._fetch(scopes, ec["tool"], ec.get("args") or {}, session=session, turn=turn_num, cacheable=False)
                        for ec in exp_calls
                    )
                )
                for ec, (ok, is_err, payload, w_ms) in zip(exp_calls, results):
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
                trace_objs: list[Any] = []
                for idx_ec, ec in enumerate(exp_calls):
                    if idx_ec > 0:
                        await asyncio.sleep(0.10)
                    tool = ec["tool"]
                    args = ec.get("args") or {}
                    ok, is_err, payload, w_ms = await self._fetch(
                        scopes, tool, args, session=session, turn=turn_num
                    )
                    if tool in WRITE_TOOLS and ok and not is_err:
                        # Mutating writes invalidate cache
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
                    # PASTE baseline: mine parameter-passing edges & prefetch hop-2 after hop-1
                    if self.strategy == "paste_pattern" and prev_tool and isinstance(prev_payload, dict) and tool not in WRITE_TOOLS:
                        for ak, av in args.items():
                            if isinstance(av, (str, int)):
                                for pk, pv in prev_payload.items():
                                    if isinstance(pv, list) and pv and isinstance(pv[0], dict):
                                        for fk, fv in pv[0].items():
                                            if fv == av:
                                                self._param_edges[prev_tool] = (tool, pk, fk, ak)
                    if self.strategy == "paste_pattern" and tool in self._param_edges and isinstance(payload, dict):
                        ctool, c_ptr, f_ptr, c_arg = self._param_edges[tool]
                        items = payload.get(c_ptr)
                        if isinstance(items, list) and items and isinstance(items[0], dict) and f_ptr in items[0]:
                            asyncio.create_task(
                                self._fetch(scopes, ctool, {c_arg: items[0][f_ptr]}, session=session, turn=turn_num)
                            )
                    if self.strategy == "history_ngram" and tool not in WRITE_TOOLS:
                        if self._ngram_predictor is not None:
                            try:
                                from speculative_tools.core import ToolCall as ExtToolCall

                                trace_objs.append(ExtToolCall(tool_name=tool, arguments=args))
                                preds = self._ngram_predictor.predict(trace_objs)
                                for pr in preds[:1]:
                                    if pr.tool_name not in WRITE_TOOLS and pr.arguments:
                                        asyncio.create_task(
                                            self._fetch(scopes, pr.tool_name, pr.arguments, session=session, turn=turn_num)
                                        )
                            except Exception:
                                pass
                        elif prev_tool:
                            self._transitions[prev_tool] = tool
                    prev_tool = tool
                    prev_payload = payload
                if self.strategy == "history_ngram" and self._ngram_predictor is not None and trace_objs:
                    try:
                        self._ngram_predictor.record_trace(trace_objs)
                    except Exception:
                        pass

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
        assert self._admin
        return {"upstream_audit_count": self._upstream_audit_total, "local_upstream_count": self._upstream_calls}
