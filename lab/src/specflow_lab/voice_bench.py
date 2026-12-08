from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil

from specflow_lab.asr_nemotron import NemotronAsrServer, NemotronStreamingSession
from specflow_lab.bench_runner import SpecflowServeProcess
from specflow_lab.clef_client import (
    CloudflareClefClient,
    ConcurrentClefCoordinator,
    build_clef_candidates_from_snapshot,
    load_cloudflare_credentials,
)
from specflow_lab.config import default_paths
from specflow_lab.real_tools import RealToolMcpServer, RealToolRuntime, openai_tools_from_catalog
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    SpecflowSidecarClient,
    make_transcript_delta,
    make_turn_ended,
    make_turn_ref,
)
from specflow_lab.speech import DEFAULT_VITS_MODEL, TtsSynthesizer, read_wav

ROOT = Path(__file__).resolve().parents[3]
SPECFLOW_BIN = ROOT / "target" / "release" / "specflow"
REAL_SUITE_PATH = ROOT / "benchmarks" / "manifests" / "m14-real-suite.json"
AUDIO_DIR = ROOT / "lab" / ".cache" / "m14_audio"
M14_2_AUDIO_DIR = ROOT / "lab" / ".cache" / "m14_2_audio"
GPU_AUDIT_REPORT = ROOT / "benchmarks" / "reports" / "gpu-audit.json"
VOICE_BENCH_REPORT = ROOT / "benchmarks" / "reports" / "voice-benchmark.json"

LM_BASE_URL = "http://127.0.0.1:1234/v1"
LM_MODEL = "qwen/qwen3.5-9b"

ALL_SCOPES = [
    "weather.read",
    "web.read",
    "github.read",
    "files.read",
    "git.read",
    "db.read",
    "calendar.read",
    "tasks.read",
]

STRATIFIED_IDS: tuple[str, ...] = (
    "m14_01_weather_lisbon",
    "m14_02_wiki_mcp",
    "m14_03_github_pydantic",
    "m14_04_hn_top",
    "m14_05_fs_standup",
    "m14_06_git_log",
    "m14_08_calendar_today",
    "m14_10_parallel_weather_cal",
    "m14_12_multihop_contact",
    "m14_13_multihop_wiki",
    "m14_15_ambiguity",
    "m14_16_correction",
    "m14_17_no_tool",
)

FRESH_SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "m14_2_01_weather_braga",
        "category": "single_read",
        "text": "What is the weather forecast in Braga today?",
        "expected_tools": ["weather.forecast"],
        "expected_args": {"location": "Braga"},
    },
    {
        "id": "m14_2_02_github_pipecat",
        "category": "single_read",
        "text": "Check the GitHub repository info for pipecat-ai/pipecat.",
        "expected_tools": ["github.repo_info"],
        "expected_args": {"owner": "pipecat-ai", "repo": "pipecat"},
    },
]

SYSTEM_PROMPT = (
    "You are a concise, accurate voice assistant. "
    "Answer in one or two short spoken sentences without markdown. "
    "Use the provided tools for live weather, Wikipedia, GitHub, Hacker News, files, git, SQLite, calendar, and tasks. "
    "Never invent values. If a request is ambiguous (like missing a location), ask for clarification without calling a tool."
)

VERIFIED_EVIDENCE_PROMPT = (
    " Verified live read-only tool results for this turn are provided inside <verified_tool_evidence>. "
    "If status is \"complete_for_predicted_reads\" and the evidence already contains all live data needed to answer every part of the user's request, "
    "answer directly in one or two concise spoken sentences without re-calling those exact tools. "
    "If status is \"partial\", or if ANY part of the user's request requires another tool, a different location/date/entity, or a follow-up lookup, "
    "reuse the verified results and call ONLY the missing tools normally."
)

WRITE_TOOL_BLOCKLIST = frozenset({"tasks.create", "calendar.create_event"})


def extract_verified_evidence(
    before_response_payload: dict[str, Any],
    *,
    expected_turn: int,
    expected_revision: int,
) -> tuple[list[dict[str, Any]], bool, str]:
    ev = before_response_payload.get("compiled_context") or {}
    if before_response_payload.get("prepared_actions"):
        return [], False, ""
    turn_info = ev.get("turn") or {}
    if turn_info.get("turn") != expected_turn or turn_info.get("revision") != expected_revision:
        return [], False, ""
    items = ev.get("evidence") or []
    if not items:
        return [], False, ""
    verified: list[dict[str, Any]] = []
    for item in items:
        src = str(item.get("source") or "")
        payload_data = item.get("data") if "data" in item else item.get("content")
        if not src or src in WRITE_TOOL_BLOCKLIST or payload_data in (None, "", {}, []):
            return [], False, ""
        verified.append(
            {
                "tool": src,
                "record_id": item.get("record_id"),
                "observed_at": item.get("observed_at"),
                "data": payload_data,
            }
        )
    is_complete = bool(ev.get("complete"))
    status = "complete_for_predicted_reads" if is_complete else "partial"
    return verified, is_complete, f'\n<verified_tool_evidence status="{status}">\n{json.dumps(verified)}\n</verified_tool_evidence>'


def build_verified_evidence_messages(evidence_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not evidence_items:
        return []
    tcalls = []
    tmsgs = []
    for idx, item in enumerate(evidence_items, start=1):
        cid = f"pre_{idx}"
        tcalls.append(
            {
                "id": cid,
                "type": "function",
                "function": {"name": item["tool"], "arguments": "{}"},
            }
        )
        tmsgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(item["data"])})
    return [{"role": "assistant", "content": None, "tool_calls": tcalls}, *tmsgs]


def _pct(vals: list[float], p: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def _sample_gpu() -> tuple[int | None, int | None]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=1.5,
        ).strip()
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        return int(parts[0]), int(parts[1])
    except Exception:
        return None, None


class ResourceSampler:
    def __init__(self, interval_s: float = 0.08) -> None:
        self.interval_s = interval_s
        self.gpu_utils: list[int] = []
        self.vrams: list[int] = []
        self._stop = asyncio.Event()
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._stop.clear()
        self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while not self._stop.is_set():
            gu, vram = await asyncio.to_thread(_sample_gpu)
            if gu is not None:
                self.gpu_utils.append(gu)
            if vram is not None:
                self.vrams.append(vram)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._task is not None:
            await self._task
        return {
            "gpu_util_mean_pct": round(sum(self.gpu_utils) / len(self.gpu_utils), 1) if self.gpu_utils else None,
            "gpu_util_max_pct": max(self.gpu_utils) if self.gpu_utils else None,
            "peak_vram_mib": max(self.vrams) if self.vrams else None,
        }


async def stream_llm_round(
    http: httpx.AsyncClient,
    *,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    tts: TtsSynthesizer | None = None,
    t_eos: float | None = None,
    model: str = LM_MODEL,
    base_url: str = LM_BASE_URL,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 220,
        "reasoning_effort": "none",
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if tools:
        body["tools"] = tools

    t_req = time.perf_counter()
    t_first_tok: float | None = None
    content_parts: list[str] = []
    tool_calls_map: dict[int, dict[str, Any]] = {}
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    first_tts_task: asyncio.Task[Any] | None = None
    first_sent_text = ""
    tts_first_chunk_ms: float | None = None
    first_audio_ms: float | None = None

    async with http.stream("POST", f"{base_url}/chat/completions", json=body) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            usage = chunk.get("usage")
            if usage:
                prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                total_tokens = int(usage.get("total_tokens", total_tokens))
            choices = chunk.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}
            tc_deltas = delta.get("tool_calls") or []
            if tc_deltas:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                for tcd in tc_deltas:
                    idx = int(tcd.get("index", 0))
                    entry = tool_calls_map.setdefault(
                        idx,
                        {"id": tcd.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    if tcd.get("id"):
                        entry["id"] = tcd["id"]
                    fn = tcd.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
            piece = delta.get("content")
            if piece:
                if t_first_tok is None:
                    t_first_tok = time.perf_counter()
                content_parts.append(piece)
                if tts is not None and first_tts_task is None and not tool_calls_map:
                    joined = "".join(content_parts)
                    for sep in (". ", "! ", "? "):
                        pos = joined.find(sep)
                        if pos >= 8:
                            first_sent_text = joined[: pos + 1].strip()
                            t_tts0 = time.perf_counter()
                            first_tts_task = asyncio.create_task(asyncio.to_thread(tts.synthesize, first_sent_text))
                            break

    t_done = time.perf_counter()
    content = "".join(content_parts).strip()
    tool_calls = [tool_calls_map[i] for i in sorted(tool_calls_map)]
    ttft_ms = round(((t_first_tok or t_done) - t_req) * 1000.0, 2)
    gen_s = max(1e-4, t_done - (t_first_tok or t_done))
    prompt_tps = round(prompt_tokens / max(1e-4, ttft_ms / 1000.0), 1) if prompt_tokens else None
    gen_tps = round(completion_tokens / gen_s, 1) if completion_tokens else None

    tts_total_ms: float | None = None
    if tts is not None and content and not tool_calls:
        t_tts_start = time.perf_counter()
        if first_tts_task is not None:
            await first_tts_task
            tts_first_chunk_ms = round((time.perf_counter() - t_req) * 1000.0 - ttft_ms, 2)
            first_audio_ms = round((time.perf_counter() - t_eos) * 1000.0, 2) if t_eos is not None else None
            rest = content[len(first_sent_text) :].strip()
            if rest:
                await asyncio.to_thread(tts.synthesize, rest)
            tts_total_ms = round(max(tts_first_chunk_ms, (time.perf_counter() - t_tts_start) * 1000.0), 2)
        else:
            await asyncio.to_thread(tts.synthesize, content)
            tts_first_chunk_ms = round((time.perf_counter() - t_tts_start) * 1000.0, 2)
            tts_total_ms = tts_first_chunk_ms
            first_audio_ms = round((time.perf_counter() - t_eos) * 1000.0, 2) if t_eos is not None else None

    return {
        "content": content,
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "ttft_ms": ttft_ms,
        "llm_round_ms": round((t_done - t_req) * 1000.0, 2),
        "prompt_tok_per_s": prompt_tps,
        "gen_tok_per_s": gen_tps,
        "tts_first_chunk_ms": tts_first_chunk_ms,
        "tts_total_ms": tts_total_ms,
        "first_audio_ms": first_audio_ms,
    }


@dataclass
class VoiceTurnResult:
    arm: str
    scenario_id: str
    category: str
    asr_text: str
    answer: str
    tool_calls: list[dict[str, Any]]
    tool_wait_ms: float
    llm_rounds: int
    llm_ttft_ms: float
    llm_ms: float
    prompt_tok_per_s: float | None
    gen_tok_per_s: float | None
    asr_finalization_ms: float
    specflow_ingest_ms: float
    tts_first_chunk_ms: float | None
    tts_ms: float | None
    speech_end_to_first_audio_ms: float
    complete_task_ms: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    evidence_injected: bool
    evidence_complete: bool
    evidence_tools: list[str]
    tool_round_eliminated: bool
    evidence_fallback_used: bool
    clef_summary: dict[str, Any] | None = None
    error: str | None = None


async def run_voice_turn(
    *,
    arm: str,
    scenario: dict[str, Any],
    asr_text: str,
    asr_fin_ms: float,
    mcp: McpHttpClient,
    sidecar: SpecflowSidecarClient | None,
    tts: TtsSynthesizer | None,
    http: httpx.AsyncClient,
    use_specflow: bool,
    inject_evidence: bool,
    parallel_tools: bool,
    local_cache: dict[str, Any] | None,
    session_id: str,
    turn_idx: int,
    rev: int,
    clef_summary: dict[str, Any] | None = None,
) -> VoiceTurnResult:
    t_eos = time.perf_counter()
    turn_ref = make_turn_ref(session_id, turn_idx, rev)
    t_ing0 = time.perf_counter()
    evidence_items: list[dict[str, Any]] = []
    evidence_complete = False
    evidence_block = ""
    if sidecar is not None and use_specflow:
        if inject_evidence:
            br = await sidecar.before_response(session=session_id, turn=turn_idx, revision=rev, final_text=asr_text)
            evidence_items, evidence_complete, evidence_block = extract_verified_evidence(
                br, expected_turn=turn_idx, expected_revision=rev
            )
        else:
            await sidecar.ingest(make_transcript_delta(**turn_ref, text=asr_text, is_final=True))
    specflow_ingest_ms = round((time.perf_counter() - t_ing0) * 1000.0, 2)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": asr_text},
        *build_verified_evidence_messages(evidence_items),
    ]
    tools_schema = openai_tools_from_catalog()
    tool_records: list[dict[str, Any]] = []
    llm_rounds = 0
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    first_ttft_ms = 0.0
    first_prompt_tps: float | None = None
    last_gen_tps: float | None = None
    tts_first_chunk_ms: float | None = None
    tts_ms: float | None = None
    first_audio_ms: float | None = None
    answer = ""
    error: str | None = None
    t_llm0 = time.perf_counter()

    try:
        for _ in range(4):
            llm_rounds += 1
            r = await stream_llm_round(
                http,
                messages=messages,
                tools=tools_schema,
                tts=tts,
                t_eos=t_eos,
            )
            prompt_tokens += r["prompt_tokens"]
            completion_tokens += r["completion_tokens"]
            total_tokens += r["total_tokens"]
            if llm_rounds == 1:
                first_ttft_ms = r["ttft_ms"]
                first_prompt_tps = r["prompt_tok_per_s"]
            if r["gen_tok_per_s"] is not None:
                last_gen_tps = r["gen_tok_per_s"]
            tcalls = r["tool_calls"]
            if not tcalls:
                answer = r["content"]
                tts_first_chunk_ms = r["tts_first_chunk_ms"]
                tts_ms = r["tts_total_ms"]
                first_audio_ms = r["first_audio_ms"]
                break

            messages.append({"role": "assistant", "content": r["content"] or None, "tool_calls": tcalls})

            async def _invoke(tc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                fn = tc["function"]["name"]
                fargs = json.loads(tc["function"].get("arguments") or "{}")
                t0 = time.perf_counter()
                ck = f"{fn}:{json.dumps(fargs, sort_keys=True)}"
                if local_cache is not None and ck in local_cache:
                    data = local_cache[ck]
                    tool_records.append({"tool": fn, "args": fargs, "wait_ms": round((time.perf_counter() - t0) * 1000.0, 2), "cached": True})
                    return tc["id"], data
                try:
                    res = await mcp.call_tool(fn, fargs, turn=turn_ref)
                    data = res.get("structuredContent") or {"text": res.get("text", "")}
                    if local_cache is not None:
                        local_cache[ck] = data
                except McpClientError as exc:
                    data = {"error": str(exc)}
                tool_records.append({"tool": fn, "args": fargs, "wait_ms": round((time.perf_counter() - t0) * 1000.0, 2), "cached": False})
                return tc["id"], data

            out = await asyncio.gather(*[_invoke(tc) for tc in tcalls]) if (parallel_tools and len(tcalls) > 1) else [await _invoke(tc) for tc in tcalls]
            for tc_id, data in out:
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps(data)})
    except Exception as exc:
        error = str(exc)

    llm_ms = round((time.perf_counter() - t_llm0) * 1000.0, 2)
    complete_task_ms = round((time.perf_counter() - t_eos) * 1000.0, 2)
    if sidecar is not None and use_specflow:
        try:
            await sidecar.ingest(make_turn_ended(session=session_id, turn=turn_idx, revision=rev))
        except Exception:
            pass

    return VoiceTurnResult(
        arm=arm,
        scenario_id=scenario["id"],
        category=scenario["category"],
        asr_text=asr_text,
        answer=answer,
        tool_calls=tool_records,
        tool_wait_ms=round(sum(t["wait_ms"] for t in tool_records), 2),
        llm_rounds=llm_rounds,
        llm_ttft_ms=first_ttft_ms,
        llm_ms=llm_ms,
        prompt_tok_per_s=first_prompt_tps,
        gen_tok_per_s=last_gen_tps,
        asr_finalization_ms=asr_fin_ms,
        specflow_ingest_ms=specflow_ingest_ms,
        tts_first_chunk_ms=tts_first_chunk_ms,
        tts_ms=tts_ms,
        speech_end_to_first_audio_ms=first_audio_ms or complete_task_ms,
        complete_task_ms=complete_task_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        evidence_injected=bool(evidence_items),
        evidence_complete=evidence_complete,
        evidence_tools=[str(e["tool"]) for e in evidence_items],
        tool_round_eliminated=bool(evidence_items) and len(tool_records) == 0,
        evidence_fallback_used=bool(evidence_items) and len(tool_records) > 0,
        clef_summary=clef_summary,
        error=error,
    )


def evaluate_voice_turn(sc: dict[str, Any], res: VoiceTurnResult) -> dict[str, Any]:
    exp_tools = sc.get("expected_tools") or []
    act_tools = [t["tool"] for t in res.tool_calls]
    combined = act_tools + [t for t in res.evidence_tools if t not in act_tools]
    if sc["category"] in {"ambiguity", "no_tool"}:
        tool_ok = len(act_tools) == 0
    elif sc["category"] == "confirmed_write":
        tool_ok = True
    else:
        tool_ok = all(et in combined for et in exp_tools)

    exp_args = sc.get("expected_args") or {}
    arg_ok = True
    if exp_args:
        if res.tool_calls:
            first_args = res.tool_calls[0].get("args") or {}
            for k, v in exp_args.items():
                if str(first_args.get(k, "")).lower() != str(v).lower():
                    arg_ok = False
                    break
        elif res.evidence_injected and res.evidence_tools:
            ans_low = res.answer.lower()
            for _k, v in exp_args.items():
                tokens = [t for t in str(v).lower().replace("/", " ").replace(".", " ").split() if len(t) > 1]
                if not all(t in ans_low for t in tokens):
                    arg_ok = False
                    break
        else:
            arg_ok = False

    answer_ok = bool(res.answer.strip()) and res.error is None
    return {"passed": bool(tool_ok and arg_ok and answer_ok), "tool_ok": tool_ok, "arg_ok": arg_ok, "answer_ok": answer_ok}


def _lms_reload(ctx_len: int, parallel: int, gpu: str) -> str:
    subprocess.run(["lms", "unload", "--all"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = ["lms", "load", LM_MODEL, "-c", str(ctx_len), "--parallel", str(parallel), "--gpu", gpu, "-y"]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return subprocess.check_output(["lms", "ps"], text=True).strip()


async def run_gpu_audit() -> dict[str, Any]:
    configs = [
        ("baseline_65k_p10", 65536, 10, "max", False),
        ("single_user_8k_p1_gpumax", 8192, 1, "max", False),
        ("single_user_4k_p1_gpumax", 4096, 1, "max", False),
        ("coresident_8k_p1_nemotron", 8192, 1, "max", True),
    ]
    tools_schema = openai_tools_from_catalog()
    prompts = [
        "What is the weather forecast in Lisbon today?",
        "Check my calendar events for today.",
        "What is the top story on Hacker News right now?",
        "Show the recent git log for the sandbox repository.",
        "In one sentence, what does HTTP 429 mean?",
        "What is the weather forecast in Lisbon today?",
    ]
    results: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=60.0) as http:
        for name, ctx_len, parallel, gpu, with_nemo in configs:
            nemo_srv: NemotronAsrServer | None = None
            if with_nemo:
                nemo_srv = NemotronAsrServer(port=18093)
                await nemo_srv.start()
            try:
                lms_ps = _lms_reload(ctx_len, parallel, gpu)
                _, vram_idle = _sample_gpu()
                sampler = ResourceSampler()
                sampler.start()
                proc_ps = psutil.Process()
                proc_ps.cpu_percent(interval=None)
                rows: list[dict[str, Any]] = []
                for idx, p in enumerate(prompts):
                    r = await stream_llm_round(
                        http,
                        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": p}],
                        tools=tools_schema,
                    )
                    rows.append({"idx": idx, "cold": idx == 0, **{k: r[k] for k in ("ttft_ms", "llm_round_ms", "prompt_tokens", "completion_tokens", "prompt_tok_per_s", "gen_tok_per_s")}})
                gpu_stats = await sampler.stop()
                warm = rows[1:]
                results[name] = {
                    "context_length": ctx_len,
                    "parallel": parallel,
                    "gpu": gpu,
                    "with_nemotron": with_nemo,
                    "vram_idle_mib": vram_idle,
                    **gpu_stats,
                    "lms_ps": lms_ps,
                    "cold_ttft_ms": rows[0]["ttft_ms"],
                    "warm_ttft_p50_ms": _pct([r["ttft_ms"] for r in warm], 50),
                    "warm_round_p50_ms": _pct([r["llm_round_ms"] for r in warm], 50),
                    "warm_prompt_tok_per_s_p50": _pct([r["prompt_tok_per_s"] for r in warm if r["prompt_tok_per_s"]], 50),
                    "warm_gen_tok_per_s_p50": _pct([r["gen_tok_per_s"] for r in warm if r["gen_tok_per_s"]], 50),
                    "rows": rows,
                }
                print(
                    f"[GPU-AUDIT] {name:28s} vram={vram_idle}->{gpu_stats['peak_vram_mib']}MiB "
                    f"gpu_max={gpu_stats['gpu_util_max_pct']}% warm_ttft={results[name]['warm_ttft_p50_ms']}ms "
                    f"prompt_tps={results[name]['warm_prompt_tok_per_s_p50']} gen_tps={results[name]['warm_gen_tok_per_s_p50']}",
                    flush=True,
                )
            finally:
                if nemo_srv is not None:
                    nemo_srv.stop()

    report = {
        "benchmark": "gpu_audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": LM_MODEL,
        "configs": results,
    }
    GPU_AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    GPU_AUDIT_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


async def run_voice_benchmark(context_length: int = 8192) -> dict[str, Any]:
    _lms_reload(context_length, 1, "max")
    paths = default_paths(ROOT)
    tts = TtsSynthesizer(DEFAULT_VITS_MODEL, paths=paths, num_threads=4)
    suite = json.loads(REAL_SUITE_PATH.read_text(encoding="utf-8"))
    by_id = {sc["id"]: sc for sc in suite["scenarios"]}
    scenarios = [by_id[sid] for sid in STRATIFIED_IDS if sid in by_id] + FRESH_SCENARIOS

    runtime = RealToolRuntime(enable_official_mcp_bridges=True)
    upstream = RealToolMcpServer(runtime, host="127.0.0.1", port=0)
    await upstream.start()

    tmp_dir = Path(tempfile.mkdtemp(prefix="sf_vbench_"))
    sf_text = (ROOT / "examples/voice-specflow.toml").read_text(encoding="utf-8")
    sf_cfg = tmp_dir / "specflow.toml"
    sf_cfg.write_text(sf_text, encoding="utf-8")
    sf_cfg_inject = tmp_dir / "specflow-inject.toml"
    sf_cfg_inject.write_text(sf_text.replace("wait_for_evidence = false", "wait_for_evidence = true").replace("max_tokens = 512", "max_tokens = 2048"), encoding="utf-8")
    sf_cfg_plain = tmp_dir / "specflow-plain.toml"
    sf_cfg_plain.write_text("[engine]\nmax_parallel_tools = 6\n", encoding="utf-8")

    pol_text = (ROOT / "examples/voice-policy.toml").read_text(encoding="utf-8")
    sf_pol = tmp_dir / "policy-with.toml"
    sf_pol.write_text(pol_text, encoding="utf-8")
    sf_pol_no_dep = tmp_dir / "policy-plain.toml"
    plain_lines, skip = [], False
    for line in pol_text.splitlines():
        if line.startswith("[tools.") and ".dependent_read]" in line:
            skip = True
            continue
        if skip and (line.startswith("[") or not line.strip()):
            skip = False
        if not skip:
            plain_lines.append(line)
    sf_pol_no_dep.write_text("\n".join(plain_lines) + "\n", encoding="utf-8")

    nemo_srv = NemotronAsrServer(port=18094)
    await nemo_srv.start()
    http = httpx.AsyncClient(timeout=45.0)
    creds = load_cloudflare_credentials()
    cf_client = CloudflareClefClient(credentials=creds) if creds is not None else None

    arms = [
        ("optimized_ordinary", "C", False, False, None),
        ("specflow_transparent", "D", True, False, None),
        ("specflow_verified_evidence", "F", True, True, None),
        ("specflow_clef_omni", "F", True, True, "clef-omni"),
    ]

    arms_out: dict[str, Any] = {}
    ordinary_up = 1
    proc_ps = psutil.Process()
    try:
        # Warmup 1 turn outside paired measurements
        await stream_llm_round(
            http,
            messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": "Say ready."}],
            tools=openai_tools_from_catalog(),
        )
        for arm_name, sf_var, use_sf, inject_ev, clef_mk in arms:
            if clef_mk and cf_client is None:
                continue
            runtime.reset()
            sf = SpecflowServeProcess(
                specflow_bin=SPECFLOW_BIN,
                variant=sf_var,
                upstream_http_url=upstream.mcp_url,
                config_path=sf_cfg_inject if (use_sf and inject_ev) else (sf_cfg if use_sf else sf_cfg_plain),
                policy_path=sf_pol if use_sf else sf_pol_no_dep,
                scopes=ALL_SCOPES,
                sidecar_token=f"vb-sc-{arm_name}",
                mcp_auth_token=f"vb-mcp-{arm_name}",
            )
            await sf.start()
            rows: list[dict[str, Any]] = []
            local_cache: dict[str, Any] | None = {} if arm_name == "optimized_ordinary" else None
            sampler = ResourceSampler()
            sampler.start()
            proc_ps.cpu_percent(interval=None)
            try:
                async with (
                    McpHttpClient(sf.mcp_url, auth_token=sf.mcp_auth_token) as mcp,
                    SpecflowSidecarClient(auth_token=sf.sidecar_token, port=sf.sidecar_port) as sidecar,
                ):
                    for idx, sc in enumerate(scenarios, start=1):
                        wav_dir = M14_2_AUDIO_DIR if sc["id"].startswith("m14_2_") else AUDIO_DIR
                        samples, _ = read_wav(wav_dir / f"{sc['id']}.wav", target_sample_rate=16000)
                        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
                        sess_id = f"vb-{arm_name}"
                        partials: list[str] = []
                        last_p = ""
                        rev = 1
                        clef_coord = (
                            ConcurrentClefCoordinator(
                                cf_client,
                                model_key=clef_mk,
                                sidecar=sidecar,
                                session=sess_id,
                                turn=idx,
                                allow_remote_audio=False,
                            )
                            if clef_mk
                            else None
                        )

                        async def _on_partial(txt: str) -> None:
                            nonlocal last_p, rev
                            if txt != last_p:
                                last_p = txt
                                partials.append(txt)
                                if use_sf:
                                    cur_rev = rev
                                    rev += 1
                                    t_p = make_turn_ref(sess_id, idx, cur_rev)
                                    await sidecar.ingest(make_transcript_delta(**t_p, text=txt, is_final=False))
                                    if clef_coord is not None:
                                        cands = build_clef_candidates_from_snapshot([], txt)
                                        await clef_coord.on_partial(revision=cur_rev, text=txt, candidates=cands)

                        nsess = NemotronStreamingSession(nemo_srv.ws_url, on_partial=_on_partial)
                        await nsess.start()
                        for i in range(0, len(pcm16), 640):
                            await nsess.send_pcm16(pcm16[i : i + 640])
                            await asyncio.sleep(0.02)
                        asr_text, n_partials, asr_fin_ms = await nsess.finalize()
                        if not partials and n_partials:
                            partials = n_partials
                        clef_summary = clef_coord.finalize_turn() if clef_coord is not None else None

                        res = await run_voice_turn(
                            arm=arm_name,
                            scenario=sc,
                            asr_text=asr_text,
                            asr_fin_ms=asr_fin_ms,
                            mcp=mcp,
                            sidecar=sidecar,
                            tts=tts,
                            http=http,
                            use_specflow=use_sf,
                            inject_evidence=inject_ev,
                            parallel_tools=(arm_name != "ordinary"),
                            local_cache=local_cache,
                            session_id=sess_id,
                            turn_idx=idx,
                            rev=rev,
                            clef_summary=clef_summary,
                        )
                        ev = evaluate_voice_turn(sc, res)
                        rows.append({**res.__dict__, "eval": ev})
                        print(
                            f"[VB] {arm_name:26s} {sc['id']:26s} pass={ev['passed']} "
                            f"ttfa={res.speech_end_to_first_audio_ms}ms e2e={res.complete_task_ms}ms rounds={res.llm_rounds}",
                            flush=True,
                        )
            finally:
                sf.stop()
            gpu_stats = await sampler.stop()
            cpu_pct = round(proc_ps.cpu_percent(interval=None), 1)
            ram_mib = round(proc_ps.memory_info().rss / (1024 * 1024), 1)
            stats = runtime.stats()
            if arm_name == "optimized_ordinary":
                ordinary_up = stats["total_calls"]
            passed = [r for r in rows if r["eval"]["passed"]]
            arms_out[arm_name] = {
                "trials": len(rows),
                "passed": len(passed),
                "task_completion": round(len(passed) / len(rows), 4),
                "upstream_calls": stats["total_calls"],
                "upstream_amp": round(stats["total_calls"] / max(1, ordinary_up), 3),
                "asr_fin_p50_ms": _pct([r["asr_finalization_ms"] for r in rows], 50),
                "tool_wait_p50_ms": _pct([r["tool_wait_ms"] for r in rows if r["tool_calls"]], 50) or 0.0,
                "llm_ttft_p50_ms": _pct([r["llm_ttft_ms"] for r in rows], 50),
                "prompt_tok_per_s_p50": _pct([r["prompt_tok_per_s"] for r in rows if r["prompt_tok_per_s"]], 50),
                "gen_tok_per_s_p50": _pct([r["gen_tok_per_s"] for r in rows if r["gen_tok_per_s"]], 50),
                "tts_first_chunk_p50_ms": _pct([r["tts_first_chunk_ms"] for r in rows if r["tts_first_chunk_ms"]], 50),
                "first_audio_p50_ms": _pct([r["speech_end_to_first_audio_ms"] for r in rows], 50),
                "first_grounded_audio_p50_ms": _pct([r["speech_end_to_first_audio_ms"] for r in passed], 50),
                "complete_task_p50_ms": _pct([r["complete_task_ms"] for r in rows], 50),
                "complete_task_p95_ms": _pct([r["complete_task_ms"] for r in rows], 95),
                "total_llm_rounds": sum(r["llm_rounds"] for r in rows),
                "mean_llm_rounds": round(sum(r["llm_rounds"] for r in rows) / len(rows), 3),
                "tool_rounds_eliminated": sum(1 for r in rows if r["tool_round_eliminated"]),
                "evidence_fallbacks": sum(1 for r in rows if r["evidence_fallback_used"]),
                "prompt_tokens": sum(r["prompt_tokens"] for r in rows),
                "total_tokens": sum(r["total_tokens"] for r in rows),
                "cpu_util_pct": cpu_pct,
                "ram_rss_mib": ram_mib,
                **gpu_stats,
                "failed_tasks": [r["scenario_id"] for r in rows if not r["eval"]["passed"]],
                "rows": rows,
            }
    finally:
        if cf_client is not None:
            await cf_client.close()
        await http.aclose()
        nemo_srv.stop()
        await upstream.close()

    report = {
        "benchmark": "voice_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "context_length": context_length,
        "scenarios_count": len(scenarios),
        "arms": arms_out,
    }
    VOICE_BENCH_REPORT.parent.mkdir(parents=True, exist_ok=True)
    VOICE_BENCH_REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu-audit", action="store_true")
    p.add_argument("--voice-bench", action="store_true")
    p.add_argument("--context-length", type=int, default=8192)
    ns = p.parse_args()
    if ns.gpu_audit:
        asyncio.run(run_gpu_audit())
    if ns.voice_bench:
        asyncio.run(run_voice_benchmark(context_length=ns.context_length))
