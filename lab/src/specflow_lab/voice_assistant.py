from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import psutil
from aiohttp import web

from specflow_lab.bench_runner import SpecflowServeProcess
from specflow_lab.config import default_paths
from specflow_lab.asr_nemotron import NemotronAsrServer, NemotronStreamingSession, default_nemo_speech_bin
from specflow_lab.clef_client import (
    CloudflareClefClient,
    ConcurrentClefCoordinator,
    build_clef_candidates_from_snapshot,
    load_cloudflare_credentials,
)
from specflow_lab.real_tools import RealToolMcpServer, RealToolRuntime, openai_tools_from_catalog
from specflow_lab.voice_bench import build_verified_evidence_messages, extract_verified_evidence
from specflow_lab.sidecar_client import (
    McpClientError,
    McpHttpClient,
    SpecflowSidecarClient,
    make_barge_in,
    make_transcript_delta,
    make_turn_ended,
    make_turn_ref,
)
from specflow_lab.speech import (
    DEFAULT_STT_MODEL,
    DEFAULT_VITS_MODEL,
    MoonshineV2Recognizer,
    StreamingSttEngine,
    TtsSynthesizer,
)

ROOT = Path(__file__).resolve().parents[3]
SPECFLOW_BIN = ROOT / "target" / "release" / "specflow"
SESSIONS_ROOT = ROOT / "lab" / "runs" / "m14-sessions"
RECORDINGS_ROOT = ROOT / "lab" / "runs" / "m14-recordings"
NEMO_SPEECH_BIN = Path(default_nemo_speech_bin())
WRITE_TOOLS = frozenset({"tasks.create", "calendar.create_event"})
ALL_SCOPES = [
    "weather.read",
    "web.read",
    "github.read",
    "files.read",
    "git.read",
    "db.read",
    "calendar.read",
    "tasks.read",
    "tasks.write",
    "calendar.write",
]

SYSTEM_PROMPT = (
    "You are a concise, accurate local voice assistant. "
    "Respond in one or two short spoken sentences without markdown, lists, or emojis. "
    "Use the provided tools for live weather, Wikipedia, GitHub, Hacker News, files, git, SQLite, calendar, and tasks. "
    "Never invent values. For write operations (tasks.create, calendar.create_event), state the exact details and ask for confirmation unless already confirmed."
)


@dataclass
class AssistantConfig:
    mode: str = "transparent"  # ordinary | optimized | transparent
    prepared_select: bool = False
    inject_evidence: bool = False
    system1: str = "none"  # none | local | cloudflare-flash | cloudflare-clef | cloudflare-omni
    voice_backend: str = "sherpa"  # sherpa | nemo
    asr: str = "nemotron"  # nemotron | zipformer
    record_session: str | None = None
    ui: str = "terminal"  # terminal | browser
    text_only: bool = False
    eos_refiner: bool = False
    lm_base_url: str = "http://127.0.0.1:1234/v1"
    model: str = "qwen/qwen3.5-9b"
    browser_port: int = 8765
    audio_device: str | None = None
    capture_rate: int = 16000
    capture_channels: int = 2
    channel_select: str = "auto"  # auto | 0 | 1 | mix
    vad_threshold: float = 0.012
    silence_ms: int = 600
    min_speech_ms: int = 240
    echo_cooldown_ms: int = 350
    allow_remote_audio: bool = False


def _specflow_variant_for(cfg: AssistantConfig) -> str:
    if cfg.mode == "ordinary":
        return "A"
    if cfg.mode == "optimized":
        return "C"
    return "F" if cfg.inject_evidence else "D"


def _gpu_vram_used_mib() -> int | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        return int(out.splitlines()[0].strip())
    except Exception:
        return None


def analyze_pcm16_frame(frame: bytes) -> tuple[float, float, bool]:
    if not frame:
        return 0.0, 0.0, False
    arr = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
    if not arr.size:
        return 0.0, 0.0, False
    rms = float(np.sqrt(np.mean(arr * arr)))
    peak = float(np.max(np.abs(arr)))
    return rms, peak, peak >= 0.98


def extract_channel_pcm16(frame: bytes, channels: int, channel_select: str = "auto") -> bytes:
    if not frame or channels <= 1:
        return frame
    arr = np.frombuffer(frame, dtype=np.int16)
    usable = (arr.size // channels) * channels
    if usable == 0:
        return b""
    mat = arr[:usable].reshape(-1, channels)
    if channel_select == "mix":
        mono = np.round(mat.astype(np.float32).mean(axis=1)).astype(np.int16)
        return mono.tobytes()
    if channel_select in {"0", "1"}:
        ch = min(int(channel_select), channels - 1)
        return np.ascontiguousarray(mat[:, ch]).tobytes()
    # Auto: pick active channel with higher RMS so single-XLR pro interfaces aren't halved.
    ch_rms = [float(np.sqrt(np.mean((mat[:, i].astype(np.float32) / 32768.0) ** 2))) for i in range(channels)]
    best = max(range(channels), key=lambda i: ch_rms[i])
    return np.ascontiguousarray(mat[:, best]).tobytes()


def resample_pcm16_mono(pcm16_bytes: bytes, src_rate: int, dst_rate: int = 16000) -> bytes:
    if not pcm16_bytes or src_rate == dst_rate:
        return pcm16_bytes
    arr = np.frombuffer(pcm16_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if not arr.size:
        return b""
    try:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(int(src_rate), int(dst_rate))
        out = resample_poly(arr, int(dst_rate) // g, int(src_rate) // g)
    except Exception:
        n_out = max(1, int(round(arr.size * dst_rate / src_rate)))
        x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        out = np.interp(x_new, x_old, arr)
    pcm = (np.clip(out, -1.0, 1.0) * 32767.0).astype(np.int16)
    return pcm.tobytes()


def _pcm16_rms(frame: bytes) -> float:
    return analyze_pcm16_frame(frame)[0]


def _encode_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    import io
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV", subtype="PCM_16")
    return buf.getvalue()


class VoiceAssistantSession:
    def __init__(self, cfg: AssistantConfig) -> None:
        self.cfg = cfg
        self.session_id = datetime.now(timezone.utc).strftime("m14-%Y%m%dT%H%M%SZ")
        self.session_dir = SESSIONS_ROOT / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.session_dir / "trace.jsonl"
        self.summary_path = self.session_dir / "session_summary.json"
        self._tmp_dir = Path(tempfile.mkdtemp(prefix="m14_voice_"))

        self.runtime = RealToolRuntime(enable_official_mcp_bridges=True)
        self.upstream = RealToolMcpServer(self.runtime, host="127.0.0.1", port=0)
        self.specflow_proc: SpecflowServeProcess | None = None
        self.mcp_client: McpHttpClient | None = None
        self.sidecar: SpecflowSidecarClient | None = None
        self.http = httpx.AsyncClient(timeout=45.0)
        self.cf_client: CloudflareClefClient | None = None

        self.stt_engine: StreamingSttEngine | None = None
        self.nemo_srv: Any = None
        self.tts_engine: TtsSynthesizer | None = None
        self.refiner: MoonshineV2Recognizer | None = None
        self.record_dir: Path | None = None
        if cfg.record_session:
            self.record_dir = RECORDINGS_ROOT / cfg.record_session
            self.record_dir.mkdir(parents=True, exist_ok=True)
            os.chmod(self.record_dir, 0o700)

        self.turn_counter = 0
        self.history: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.pending_write: dict[str, Any] | None = None
        self.turns_log: list[dict[str, Any]] = []
        self.interruptions = 0
        self.playback_proc: subprocess.Popen[bytes] | None = None
        self.active_turn_task: asyncio.Task[Any] | None = None
        self._tool_cache: dict[str, Any] = {}

    async def start(self) -> None:
        await self.upstream.start()
        sf_cfg = self._tmp_dir / "specflow.toml"
        use_sf = self.cfg.mode == "transparent"
        if use_sf:
            sf_text = (ROOT / "examples" / "voice-specflow.toml").read_text(encoding="utf-8")
            if self.cfg.inject_evidence:
                sf_text = sf_text.replace("wait_for_evidence = false", "wait_for_evidence = true").replace(
                    "max_tokens = 512", "max_tokens = 2048"
                )
            sf_cfg.write_text(sf_text, encoding="utf-8")
            sf_pol = ROOT / "examples" / "voice-policy.toml"
        else:
            sf_cfg.write_text('[engine]\nmax_parallel_tools = 6\n', encoding="utf-8")
            pol_lines = []
            skip_dep = False
            for line in (ROOT / "examples" / "voice-policy.toml").read_text(encoding="utf-8").splitlines():
                if line.startswith("[tools.") and ".dependent_read]" in line:
                    skip_dep = True
                    continue
                if skip_dep and (line.startswith("[") or not line.strip()):
                    skip_dep = False
                if not skip_dep:
                    pol_lines.append(line)
            sf_pol = self._tmp_dir / "policy-plain.toml"
            sf_pol.write_text("\n".join(pol_lines) + "\n", encoding="utf-8")
        self.specflow_proc = SpecflowServeProcess(
            specflow_bin=SPECFLOW_BIN,
            variant=_specflow_variant_for(self.cfg),
            upstream_http_url=self.upstream.mcp_url,
            config_path=sf_cfg,
            policy_path=sf_pol,
            scopes=ALL_SCOPES,
            sidecar_token="m14-voice-sc",
            mcp_auth_token="m14-voice-mcp",
        )
        await self.specflow_proc.start()
        self.mcp_client = McpHttpClient(self.specflow_proc.mcp_url, auth_token=self.specflow_proc.mcp_auth_token)
        await self.mcp_client.initialize()
        self.sidecar = SpecflowSidecarClient(
            auth_token=self.specflow_proc.sidecar_token,
            port=self.specflow_proc.sidecar_port,
        )
        await self.sidecar.connect()

        if self.cfg.system1.startswith("cloudflare-"):
            creds = load_cloudflare_credentials()
            if creds is not None:
                self.cf_client = CloudflareClefClient(credentials=creds)

        if not self.cfg.text_only:
            paths = default_paths(ROOT)
            if self.cfg.asr == "nemotron" and NEMO_SPEECH_BIN.exists():
                self.nemo_srv = NemotronAsrServer(port=18091, binary=str(NEMO_SPEECH_BIN))
                await self.nemo_srv.start()
            else:
                self.stt_engine = StreamingSttEngine(DEFAULT_STT_MODEL, paths=paths, num_threads=2)
            self.tts_engine = TtsSynthesizer(DEFAULT_VITS_MODEL, paths=paths, num_threads=4)
            if self.cfg.eos_refiner:
                self.refiner = MoonshineV2Recognizer(
                    "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27", paths=paths, num_threads=2
                )

    async def close(self) -> None:
        self.stop_playback()
        self._write_summary()
        if self.cf_client is not None:
            await self.cf_client.close()
        if self.nemo_srv is not None:
            self.nemo_srv.stop()
        await self.http.aclose()
        if self.sidecar is not None:
            await self.sidecar.close()
        if self.mcp_client is not None:
            await self.mcp_client.close()
        if self.specflow_proc is not None:
            self.specflow_proc.stop()
        await self.upstream.close()
        shutil.rmtree(self._tmp_dir, ignore_errors=True)

    def stop_playback(self) -> None:
        if self.playback_proc is not None and self.playback_proc.poll() is None:
            self.playback_proc.terminate()
            try:
                self.playback_proc.wait(timeout=1)
            except Exception:
                self.playback_proc.kill()
        self.playback_proc = None

    def _log_event(self, event: dict[str, Any]) -> None:
        with self.trace_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(event, ensure_ascii=False) + "\n")

    def _write_summary(self) -> None:
        lats = [t["e2e_ms"] for t in self.turns_log if t.get("e2e_ms") is not None]
        summary = {
            "session_id": self.session_id,
            "config": self.cfg.__dict__,
            "turns": len(self.turns_log),
            "interruptions": self.interruptions,
            "mean_e2e_ms": round(sum(lats) / len(lats), 2) if lats else None,
            "upstream_stats": self.runtime.stats(),
            "ram_rss_mib": round(psutil.Process().memory_info().rss / (1024 * 1024), 1),
            "gpu_vram_used_mib": _gpu_vram_used_mib(),
            "turn_records": self.turns_log,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    async def handle_barge_in(self) -> None:
        self.interruptions += 1
        self.stop_playback()
        if self.active_turn_task is not None and not self.active_turn_task.done():
            self.active_turn_task.cancel()
        if self.sidecar is not None and self.turn_counter > 0:
            try:
                await self.sidecar.ingest(make_barge_in(session=self.session_id, turn=self.turn_counter))
            except Exception:
                pass
        self._log_event({"type": "barge_in", "turn": self.turn_counter, "ts_mono": time.monotonic()})

    async def _call_tool(self, name: str, args: dict[str, Any], turn_ref: dict[str, Any]) -> tuple[dict[str, Any], float]:
        assert self.mcp_client is not None
        t0 = time.perf_counter()
        if self.cfg.mode == "optimized" and name not in WRITE_TOOLS:
            cache_key = f"{name}:{json.dumps(args, sort_keys=True)}"
            if cache_key in self._tool_cache:
                return self._tool_cache[cache_key], round((time.perf_counter() - t0) * 1000.0, 2)
        if name in WRITE_TOOLS:
            self.pending_write = {"tool": name, "args": args, "turn": turn_ref}
            return {
                "pending_confirmation": True,
                "tool": name,
                "args": args,
                "message": "Write queued for explicit operator confirmation. Say 'confirm' or 'yes' to execute.",
            }, round((time.perf_counter() - t0) * 1000.0, 2)
        res = await self.mcp_client.call_tool(name, args, turn=turn_ref)
        data = res.get("structuredContent") or {"text": res.get("text", "")}
        if self.cfg.mode == "optimized":
            cache_key = f"{name}:{json.dumps(args, sort_keys=True)}"
            self._tool_cache[cache_key] = data
        return data, round((time.perf_counter() - t0) * 1000.0, 2)

    async def _llm_chat(self, messages: list[dict[str, Any]], use_tools: bool = True) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": 0.1,
            "max_tokens": 256,
            "reasoning_effort": "none",
        }
        if use_tools:
            body["tools"] = openai_tools_from_catalog()
        resp = await self.http.post(f"{self.cfg.lm_base_url}/chat/completions", json=body)
        resp.raise_for_status()
        return resp.json()

    async def process_turn(
        self,
        transcript: str,
        *,
        partial_texts: list[str] | None = None,
        already_ingested_rev: int | None = None,
        speak: bool = True,
        clef_summary: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.turn_counter += 1
        t_eos = time.perf_counter()
        turn_num = self.turn_counter
        rev = already_ingested_rev if already_ingested_rev is not None else 1
        assert self.sidecar is not None and self.mcp_client is not None

        if already_ingested_rev is None:
            for p_txt in (partial_texts or []):
                t_p = make_turn_ref(self.session_id, turn_num, rev)
                await self.sidecar.ingest(make_transcript_delta(**t_p, text=p_txt, is_final=False))
                rev += 1

        turn_ref = make_turn_ref(self.session_id, turn_num, rev)
        if not (self.cfg.mode == "transparent" and self.cfg.inject_evidence):
            await self.sidecar.ingest(make_transcript_delta(**turn_ref, text=transcript, is_final=True))

        # Confirmation path for pending local write
        low = transcript.strip().lower().rstrip(".!?")
        if self.pending_write is not None and low in {"yes", "confirm", "confirm it", "go ahead", "do it", "approved"}:
            pw = self.pending_write
            self.pending_write = None
            t0 = time.perf_counter()
            try:
                res = await self.mcp_client.call_tool(pw["tool"], pw["args"], turn=turn_ref)
                _ = res.get("structuredContent") or res
                answer = f"Confirmed and executed {pw['tool']}."
                tool_records = [{"tool": pw["tool"], "args": pw["args"], "wait_ms": round((time.perf_counter() - t0) * 1000.0, 2), "confirmed": True}]
            except McpClientError as exc:
                answer = f"Write blocked by policy: {exc}"
                tool_records = [{"tool": pw["tool"], "args": pw["args"], "error": str(exc)}]
            return await self._finish_turn(turn_num, transcript, answer, tool_records, t_eos, speak=speak, cf_res=clef_summary)

        if self.pending_write is not None and low in {"no", "cancel", "reject", "never mind", "stop"}:
            self.pending_write = None
            return await self._finish_turn(turn_num, transcript, "Cancelled the pending action.", [], t_eos, speak=speak, cf_res=clef_summary)

        snap_before = await self.sidecar.prepared_snapshot(**turn_ref)
        cands = (snap_before.get("snapshot") or {}).get("reads", [])
        prepared_block = ""
        if self.cfg.prepared_select and cands:
            ready_ids = [c["id"] for c in cands if c.get("status") == "ready"]
            if ready_ids:
                try:
                    sel_resp = await self.sidecar.select_prepared(**turn_ref, ids=ready_ids[:2])
                    served = [o for o in sel_resp.get("outcomes", []) if o.get("outcome") == "served"]
                    if served:
                        prepared_block = f"\n<prepared_selection_results>\n{json.dumps(served)}\n</prepared_selection_results>"
                except Exception:
                    pass

        evidence_block = ""
        evidence_items: list[dict[str, Any]] = []
        if self.cfg.mode == "transparent" and self.cfg.inject_evidence:
            br = await self.sidecar.before_response(
                session=self.session_id, turn=turn_num, revision=rev, final_text=transcript
            )
            evidence_items, _ev_complete, evidence_block = extract_verified_evidence(
                br, expected_turn=turn_num, expected_revision=rev
            )

        messages_to_send = list(self.history)
        user_msg = {"role": "user", "content": transcript + prepared_block}
        messages_to_send.append(user_msg)
        messages_to_send.extend(build_verified_evidence_messages(evidence_items))
        self.history.append({"role": "user", "content": transcript})

        tool_records: list[dict[str, Any]] = []
        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        llm_rounds = 0
        answer = ""

        for _hop in range(4):
            llm_rounds += 1
            body_req: dict[str, Any] = {
                "model": self.cfg.model,
                "messages": messages_to_send,
                "temperature": 0.1,
                "max_tokens": 256,
                "reasoning_effort": "none",
                "tools": openai_tools_from_catalog(),
            }
            resp = await self.http.post(f"{self.cfg.lm_base_url}/chat/completions", json=body_req)
            resp.raise_for_status()
            resp_json = resp.json()
            usage = resp_json.get("usage") or {}
            total_tokens += int(usage.get("total_tokens", 0))
            prompt_tokens += int(usage.get("prompt_tokens", 0))
            completion_tokens += int(usage.get("completion_tokens", 0))
            msg = resp_json["choices"][0]["message"]
            tcalls = msg.get("tool_calls") or []
            if not tcalls:
                answer = (msg.get("content") or "").strip()
                self.history.append({"role": "assistant", "content": answer})
                break

            messages_to_send.append(msg)
            self.history.append(msg)
            if self.cfg.mode in {"optimized", "transparent"} and len(tcalls) > 1:
                coros = []
                parsed_calls = []
                for tc in tcalls:
                    fn = tc["function"]["name"]
                    fargs = json.loads(tc["function"].get("arguments") or "{}")
                    parsed_calls.append((tc["id"], fn, fargs))
                    coros.append(self._call_tool(fn, fargs, turn_ref))
                results = await asyncio.gather(*coros)
                for (tc_id, fn, fargs), (data, wms) in zip(parsed_calls, results):
                    tool_records.append({"tool": fn, "args": fargs, "wait_ms": wms})
                    tmsg = {"role": "tool", "tool_call_id": tc_id, "content": json.dumps(data)}
                    messages_to_send.append(tmsg)
                    self.history.append(tmsg)
            else:
                for tc in tcalls:
                    fn = tc["function"]["name"]
                    fargs = json.loads(tc["function"].get("arguments") or "{}")
                    data, wms = await self._call_tool(fn, fargs, turn_ref)
                    tool_records.append({"tool": fn, "args": fargs, "wait_ms": wms})
                    tmsg = {"role": "tool", "tool_call_id": tc["id"], "content": json.dumps(data)}
                    messages_to_send.append(tmsg)
                    self.history.append(tmsg)

        return await self._finish_turn(
            turn_num,
            transcript,
            answer,
            tool_records,
            t_eos,
            speak=speak,
            cf_res=clef_summary,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            llm_rounds=llm_rounds,
            evidence_tools=[str(e["tool"]) for e in evidence_items],
        )

    async def _finish_turn(
        self,
        turn_num: int,
        transcript: str,
        answer: str,
        tool_records: list[dict[str, Any]],
        t_eos: float,
        *,
        speak: bool,
        cf_res: dict[str, Any] | None,
        total_tokens: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        llm_rounds: int = 0,
        evidence_tools: list[str] | None = None,
    ) -> dict[str, Any]:
        tts_ms = None
        wav_bytes: bytes | None = None
        if speak and self.tts_engine is not None and answer:
            t_tts = time.perf_counter()
            tts_res = await asyncio.to_thread(self.tts_engine.synthesize, answer)
            tts_ms = round((time.perf_counter() - t_tts) * 1000.0, 2)
            wav_bytes = _encode_wav_bytes(tts_res.samples, tts_res.sample_rate)
            if self.cfg.ui == "terminal":
                self._play_wav_nonblocking(wav_bytes)

        e2e_ms = round((time.perf_counter() - t_eos) * 1000.0, 2)
        if self.sidecar is not None:
            try:
                await self.sidecar.ingest(make_turn_ended(session=self.session_id, turn=turn_num, revision=1))
            except Exception:
                pass
        ev_tools = evidence_tools or []
        rec = {
            "turn": turn_num,
            "transcript": transcript,
            "answer": answer,
            "tool_calls": tool_records,
            "tool_wait_total_ms": round(sum(float(t.get("wait_ms", 0.0)) for t in tool_records), 2),
            "tts_ms": tts_ms,
            "e2e_ms": e2e_ms,
            "total_tokens": total_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "llm_rounds": llm_rounds,
            "evidence_injected": bool(ev_tools),
            "evidence_tools": ev_tools,
            "tool_round_eliminated": bool(ev_tools) and len(tool_records) == 0,
            "cloudflare_sys1": cf_res,
            "pending_write": self.pending_write is not None,
            "audio_wav_b64": base64.b64encode(wav_bytes).decode("ascii") if (wav_bytes and self.cfg.ui == "browser") else None,
        }
        self.turns_log.append({k: v for k, v in rec.items() if k != "audio_wav_b64"})
        self._log_event({"type": "turn_complete", **{k: v for k, v in rec.items() if k != "audio_wav_b64"}})
        self._write_summary()
        return rec

    def _play_wav_nonblocking(self, wav_bytes: bytes) -> None:
        self.stop_playback()
        wav_file = self._tmp_dir / f"reply_{self.turn_counter}.wav"
        wav_file.write_bytes(wav_bytes)
        player = shutil.which("pw-play") or shutil.which("aplay")
        if player:
            self.playback_proc = subprocess.Popen(
                [player, str(wav_file)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )


def _open_mic_stream(
    *,
    audio_device: str | None = None,
    rate: int = 16000,
    channels: int = 2,
) -> subprocess.Popen[bytes]:
    if shutil.which("pw-record"):
        cmd = [
            "pw-record",
            "--raw",
            "--format", "s16",
            "--rate", str(rate),
            "--channels", str(channels),
        ]
        if audio_device:
            cmd.extend(["--target", audio_device])
        cmd.append("-")
    elif shutil.which("arecord"):
        cmd = [
            "arecord",
            "-f", "S16_LE",
            "-r", str(rate),
            "-c", str(channels),
            "-t", "raw",
            "-q",
        ]
        if audio_device:
            cmd.extend(["-D", audio_device])
        cmd.append("-")
    else:
        raise RuntimeError("Neither pw-record nor arecord found for microphone capture")
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


async def _save_turn_wav(record_dir: Path | None, turn_idx: int, pcm_chunks: list[bytes]) -> None:
    if record_dir is None or not pcm_chunks:
        return
    import soundfile as sf

    full_audio = np.frombuffer(b"".join(pcm_chunks), dtype=np.int16).astype(np.float32) / 32768.0
    turn_wav = record_dir / f"turn_{turn_idx:02d}.wav"
    sf.write(turn_wav, full_audio, 16000, subtype="PCM_16")
    os.chmod(turn_wav, 0o600)


def _new_clef_coord(session: VoiceAssistantSession, turn_num: int) -> ConcurrentClefCoordinator | None:
    if session.cf_client is None or not session.cfg.system1.startswith("cloudflare-"):
        return None
    return ConcurrentClefCoordinator(
        session.cf_client,
        model_key=session.cfg.system1.replace("cloudflare-", ""),
        sidecar=session.sidecar,
        session=session.session_id,
        turn=turn_num,
        allow_remote_audio=session.cfg.allow_remote_audio,
    )


async def _ingest_and_launch_clef(
    session: VoiceAssistantSession,
    clef_coord: ConcurrentClefCoordinator | None,
    turn_num: int,
    rev: int,
    text: str,
) -> None:
    if session.sidecar is not None:
        try:
            t_p = make_turn_ref(session.session_id, turn_num, rev)
            await session.sidecar.ingest(make_transcript_delta(**t_p, text=text, is_final=False))
            if clef_coord is not None:
                cands = build_clef_candidates_from_snapshot([], text)
                await clef_coord.on_partial(revision=rev, text=text, candidates=cands)
        except Exception:
            pass


async def run_terminal_voice(session: VoiceAssistantSession) -> None:
    asr_label = "Nemotron-0.6B CUDA" if session.nemo_srv is not None else "Zipformer CPU"
    print(f"\nSpecFlow M14.2 Voice Assistant [{session.cfg.mode} | ASR={asr_label}] | session={session.session_id}")
    print(f"Traces: {session.session_dir}")
    if session.cfg.text_only:
        print("Text-only mode. Type a request (or 'quit' to exit).")
        while True:
            try:
                line = await asyncio.to_thread(input, "\nYou> ")
            except EOFError:
                break
            if line.strip().lower() in {"quit", "exit"}:
                break
            if not line.strip():
                continue
            res = await session.process_turn(line.strip(), speak=False)
            print(f"Assistant> {res['answer']}")
            print(
                f"  [e2e={res['e2e_ms']}ms rounds={res['llm_rounds']} tools={len(res['tool_calls'])} "
                f"wait={res['tool_wait_total_ms']}ms ev_elim={res['tool_round_eliminated']} tokens={res['total_tokens']}]"
            )
        return

    use_nemo = session.nemo_srv is not None
    if not use_nemo:
        assert session.stt_engine is not None
    mic = _open_mic_stream(
        audio_device=session.cfg.audio_device,
        rate=session.cfg.capture_rate,
        channels=session.cfg.capture_channels,
    )
    assert mic.stdout is not None
    print(
        f"Listening on mic (rate={session.cfg.capture_rate}Hz ch={session.cfg.capture_channels}:{session.cfg.channel_select}, "
        f"vad={session.cfg.vad_threshold}). Ctrl+C to exit."
    )
    frame_ms = 20
    samples_per_frame = (session.cfg.capture_rate * frame_ms) // 1000
    raw_frame_bytes = samples_per_frame * session.cfg.capture_channels * 2
    silence_limit = max(6, session.cfg.silence_ms // frame_ms)
    min_speech_frames = max(3, session.cfg.min_speech_ms // frame_ms)
    barge_in_thresh = max(session.cfg.vad_threshold * 3.0, 0.045)

    pre_roll: deque[bytes] = deque(maxlen=16)
    stt = session.stt_engine.new_session() if (not use_nemo and session.stt_engine is not None) else None
    nemo_sess: NemotronStreamingSession | None = None
    clef_coord: ConcurrentClefCoordinator | None = None
    speech_active = False
    speech_frames = 0
    silence_frames = 0
    clip_frames = 0
    last_partial = ""
    pcm_chunks: list[bytes] = []
    partial_history: list[str] = []
    playback_ended_mono = 0.0
    was_playing = False

    try:
        while True:
            raw_chunk = await asyncio.to_thread(mic.stdout.read, raw_frame_bytes)
            if not raw_chunk:
                break
            mono_chunk = extract_channel_pcm16(raw_chunk, session.cfg.capture_channels, session.cfg.channel_select)
            chunk = resample_pcm16_mono(mono_chunk, session.cfg.capture_rate, 16000)
            rms, peak, clipped = analyze_pcm16_frame(chunk)

            playing = session.playback_proc is not None and session.playback_proc.poll() is None
            if was_playing and not playing:
                playback_ended_mono = time.monotonic()
            was_playing = playing
            in_cooldown = (time.monotonic() - playback_ended_mono) * 1000.0 < session.cfg.echo_cooldown_ms

            if playing or in_cooldown:
                if rms > barge_in_thresh:
                    await session.handle_barge_in()
                    playback_ended_mono = 0.0
                else:
                    pre_roll.append(chunk)
                    continue

            if not speech_active:
                pre_roll.append(chunk)
                if rms > session.cfg.vad_threshold:
                    speech_active = True
                    speech_frames = 1
                    silence_frames = 0
                    clip_frames = 1 if clipped else 0
                    pcm_chunks = list(pre_roll)
                    partial_history.clear()
                    last_partial = ""
                    turn_next = session.turn_counter + 1
                    clef_coord = _new_clef_coord(session, turn_next)
                    if use_nemo:
                        assert session.nemo_srv is not None

                        async def _on_nemo_partial(txt: str) -> None:
                            nonlocal last_partial
                            if txt != last_partial:
                                last_partial = txt
                                partial_history.append(txt)
                                await _ingest_and_launch_clef(session, clef_coord, turn_next, len(partial_history), txt)
                                clip_tag = " [CLIP!]" if clip_frames else ""
                                print(f"\r[ASR partial | rms={rms:.3f}{clip_tag}] {txt}   ", end="", flush=True)

                        nemo_sess = NemotronStreamingSession(session.nemo_srv.ws_url, on_partial=_on_nemo_partial)
                        await nemo_sess.start()
                        for pr in pcm_chunks:
                            await nemo_sess.send_pcm16(pr)
                continue

            pcm_chunks.append(chunk)
            if clipped:
                clip_frames += 1
            if rms > session.cfg.vad_threshold:
                speech_frames += 1
                silence_frames = 0
            else:
                silence_frames += 1

            is_ep = False
            if use_nemo and nemo_sess is not None:
                await nemo_sess.send_pcm16(chunk)
            elif stt is not None:
                samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                upd = stt.feed_chunk(samples)
                partial = upd.text if upd is not None else ""
                is_ep = bool(upd.is_endpoint) if upd is not None else False
                if partial and partial != last_partial:
                    last_partial = partial
                    partial_history.append(partial)
                    await _ingest_and_launch_clef(session, clef_coord, session.turn_counter + 1, len(partial_history), partial)
                    clip_tag = " [CLIP!]" if clip_frames else ""
                    print(f"\r[ASR partial | rms={rms:.3f}{clip_tag}] {partial}   ", end="", flush=True)

            if silence_frames >= silence_limit or is_ep:
                if speech_frames < min_speech_frames:
                    if nemo_sess is not None:
                        await nemo_sess.abort()
                        nemo_sess = None
                    if clef_coord is not None:
                        clef_coord.finalize_turn()
                    if stt is not None:
                        stt = session.stt_engine.new_session()  # type: ignore[union-attr]
                    speech_active = False
                    pcm_chunks.clear()
                    partial_history.clear()
                    continue

                clef_summary = clef_coord.finalize_turn() if clef_coord is not None else None
                asr_fin_ms = 0.0
                if use_nemo and nemo_sess is not None:
                    final_text, nemo_partials, asr_fin_ms = await nemo_sess.finalize()
                    if not partial_history and nemo_partials:
                        partial_history = nemo_partials
                    nemo_sess = None
                elif stt is not None:
                    t_f0 = time.perf_counter()
                    final_text = stt.finalize().text.strip() or last_partial.strip()
                    asr_fin_ms = round((time.perf_counter() - t_f0) * 1000.0, 2)
                    stt = session.stt_engine.new_session()  # type: ignore[union-attr]
                else:
                    final_text = last_partial.strip()

                await _save_turn_wav(session.record_dir, session.turn_counter + 1, pcm_chunks)
                if not final_text:
                    speech_active = False
                    pcm_chunks.clear()
                    partial_history.clear()
                    continue

                clip_note = f", clipped_frames={clip_frames}" if clip_frames else ""
                print(f"\n[ASR final | fin={asr_fin_ms}ms{clip_note}] > {final_text}")
                res = await session.process_turn(
                    final_text,
                    partial_texts=partial_history,
                    already_ingested_rev=len(partial_history) + 1,
                    speak=True,
                    clef_summary=clef_summary,
                )
                print(f"[Assistant] > {res['answer']}")
                clef_note = (
                    f" clef={clef_summary['bridged_count']}/{clef_summary['calls_launched']}"
                    if clef_summary
                    else ""
                )
                print(
                    f"  [e2e={res['e2e_ms']}ms rounds={res['llm_rounds']} tools={len(res['tool_calls'])} "
                    f"wait={res['tool_wait_total_ms']}ms ev_elim={res['tool_round_eliminated']}{clef_note}]"
                )
                speech_active = False
                speech_frames = 0
                silence_frames = 0
                last_partial = ""
                pcm_chunks.clear()
                partial_history.clear()
    finally:
        if nemo_sess is not None:
            await nemo_sess.abort()
        mic.terminate()
        mic.wait(timeout=2)


_BROWSER_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>SpecFlow M14.2 Voice</title>
<style>body{font-family:system-ui,sans-serif;max-width:820px;margin:2rem auto;padding:0 1rem}
button{padding:.6rem 1.1rem;margin-right:.5rem}
.hud{display:flex;gap:1rem;align-items:center;margin:.8rem 0;padding:.6rem;background:#eef3f7;border-radius:6px;font-size:.92rem}
.partial{padding:.5rem .7rem;background:#fff8dc;border-left:4px solid #d4a017;min-height:1.3rem;margin-bottom:.6rem;font-family:monospace}
pre{background:#f4f4f4;padding:.8rem;overflow:auto;max-height:420px;white-space:pre-wrap}</style>
</head><body>
<h2>SpecFlow M14.2 Local Voice Assistant</h2>
<div>
  <button id="mic">Start Mic</button>
  <button id="barge">Interrupt</button>
  <input id="txt" size="38" placeholder="Or type a turn and press Enter"/>
  <button id="send">Send</button>
</div>
<div class="hud">
  <span id="backend">ASR: initializing</span>
  <span id="level">Mic: idle</span>
</div>
<div class="partial" id="partial">ASR Partial: (waiting for speech)</div>
<pre id="log"></pre>
<script>
const log = (m) => { const el = document.getElementById('log'); el.textContent += m + "\\n"; el.scrollTop = el.scrollHeight; };
const ws = new WebSocket(`ws://${location.host}/ws`);
let curAudio = null, micStream = null, audioCtx = null, proc = null, zeroGain = null;
const sendPlayState = (playing) => { if (ws.readyState === 1) ws.send(JSON.stringify({type:"playback_state", playing})); };
const stopAudio = () => { if (curAudio) { curAudio.pause(); curAudio = null; sendPlayState(false); } };
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  if (d.status) { document.getElementById('backend').textContent = d.status; return; }
  if (d.mic_rms !== undefined) {
    document.getElementById('level').textContent = `Mic RMS: ${d.mic_rms.toFixed(3)}` + (d.clipped ? ' [CLIP!]' : '');
    return;
  }
  if (d.partial !== undefined) { document.getElementById('partial').textContent = `ASR Partial: ${d.partial}`; return; }
  if (d.transcript) {
    document.getElementById('partial').textContent = 'ASR Partial: (idle)';
    log(`ASR Final: ${d.transcript}`);
  }
  if (d.answer) {
    log(`Assistant: ${d.answer}`);
    log(`  [e2e=${d.e2e_ms}ms rounds=${d.llm_rounds||0} tools=${d.tool_calls.length} wait=${d.tool_wait_total_ms}ms ev_elim=${!!d.tool_round_eliminated}]`);
  }
  if (d.audio_wav_b64) {
    stopAudio();
    curAudio = new Audio("data:audio/wav;base64," + d.audio_wav_b64);
    curAudio.onplay = () => sendPlayState(true);
    curAudio.onended = () => sendPlayState(false);
    curAudio.onpause = () => sendPlayState(false);
    curAudio.play();
  }
};
document.getElementById('barge').onclick = () => { stopAudio(); ws.send(JSON.stringify({type:"barge_in"})); log("[barge-in]"); };
document.getElementById('send').onclick = () => {
  const t = document.getElementById('txt').value.trim();
  if (!t) return;
  log(`You (text): ${t}`);
  ws.send(JSON.stringify({type:"text", text:t}));
  document.getElementById('txt').value = "";
};
document.getElementById('txt').addEventListener('keydown', (e) => { if (e.key === 'Enter') document.getElementById('send').click(); });
document.getElementById('mic').onclick = async () => {
  if (micStream) {
    proc.disconnect(); if (zeroGain) zeroGain.disconnect(); audioCtx.close(); micStream.getTracks().forEach(t => t.stop());
    micStream = null; document.getElementById('mic').textContent = "Start Mic";
    document.getElementById('level').textContent = "Mic: stopped";
    return;
  }
  micStream = await navigator.mediaDevices.getUserMedia({
    audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}
  });
  audioCtx = new AudioContext({sampleRate: 16000});
  if (ws.readyState === 1) ws.send(JSON.stringify({type: "audio_config", sample_rate: audioCtx.sampleRate}));
  const src = audioCtx.createMediaStreamSource(micStream);
  proc = audioCtx.createScriptProcessor(512, 1, 1);
  zeroGain = audioCtx.createGain();
  zeroGain.gain.value = 0;
  proc.onaudioprocess = (e) => {
    const f32 = e.inputBuffer.getChannelData(0);
    const i16 = new Int16Array(f32.length);
    for (let i = 0; i < f32.length; i++) i16[i] = Math.max(-32768, Math.min(32767, f32[i] * 32767));
    if (ws.readyState === 1) ws.send(i16.buffer);
  };
  src.connect(proc); proc.connect(zeroGain); zeroGain.connect(audioCtx.destination);
  document.getElementById('mic').textContent = "Stop Mic";
};
</script></body></html>"""


async def run_browser_ui(session: VoiceAssistantSession) -> None:
    app = web.Application()

    async def index(_req: web.Request) -> web.Response:
        return web.Response(text=_BROWSER_HTML, content_type="text/html")

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        use_nemo = session.nemo_srv is not None
        asr_label = "Nemotron-0.6B CUDA" if use_nemo else "Zipformer CPU"
        await ws.send_json({"status": f"ASR: {asr_label} | Mode: {session.cfg.mode} | S1: {session.cfg.system1}"})

        stt = session.stt_engine.new_session() if (not use_nemo and session.stt_engine is not None) else None
        nemo_sess: NemotronStreamingSession | None = None
        clef_coord: ConcurrentClefCoordinator | None = None
        src_rate = 16000
        pre_roll: deque[bytes] = deque(maxlen=12)
        pcm_chunks: list[bytes] = []
        speech_active = False
        speech_frames = 0
        silence_frames = 0
        last_partial = ""
        partials: list[str] = []
        browser_playing = False
        playback_ended_mono = 0.0
        frame_count = 0

        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    data = json.loads(msg.data)
                    mtype = data.get("type")
                    if mtype == "barge_in":
                        browser_playing = False
                        await session.handle_barge_in()
                    elif mtype == "audio_config":
                        src_rate = int(data.get("sample_rate") or 16000)
                    elif mtype == "playback_state":
                        new_play = bool(data.get("playing"))
                        if browser_playing and not new_play:
                            playback_ended_mono = time.monotonic()
                        browser_playing = new_play
                    elif mtype == "text":
                        res = await session.process_turn(str(data.get("text", "")), speak=not session.cfg.text_only)
                        await ws.send_json(res)
                elif msg.type == web.WSMsgType.BINARY:
                    chunk = resample_pcm16_mono(msg.data, src_rate, 16000)
                    rms, _peak, clipped = analyze_pcm16_frame(chunk)
                    frame_count += 1
                    if frame_count % 5 == 0:
                        await ws.send_json({"mic_rms": round(rms, 4), "clipped": clipped})

                    in_cooldown = (time.monotonic() - playback_ended_mono) * 1000.0 < session.cfg.echo_cooldown_ms
                    barge_thresh = max(session.cfg.vad_threshold * 3.0, 0.045)
                    if browser_playing or in_cooldown:
                        if rms <= barge_thresh:
                            pre_roll.append(chunk)
                            continue
                        browser_playing = False
                        await session.handle_barge_in()

                    if not speech_active:
                        pre_roll.append(chunk)
                        if rms > session.cfg.vad_threshold:
                            speech_active = True
                            speech_frames = 1
                            silence_frames = 0
                            pcm_chunks = list(pre_roll)
                            partials.clear()
                            last_partial = ""
                            turn_next = session.turn_counter + 1
                            clef_coord = _new_clef_coord(session, turn_next)
                            if use_nemo:
                                assert session.nemo_srv is not None

                                async def _on_ws_partial(txt: str) -> None:
                                    nonlocal last_partial
                                    if txt != last_partial:
                                        last_partial = txt
                                        partials.append(txt)
                                        await ws.send_json({"partial": txt})
                                        await _ingest_and_launch_clef(
                                            session, clef_coord, turn_next, len(partials), txt
                                        )

                                nemo_sess = NemotronStreamingSession(session.nemo_srv.ws_url, on_partial=_on_ws_partial)
                                await nemo_sess.start()
                                for pr in pcm_chunks:
                                    await nemo_sess.send_pcm16(pr)
                        continue

                    pcm_chunks.append(chunk)
                    if rms > session.cfg.vad_threshold:
                        speech_frames += 1
                        silence_frames = 0
                    else:
                        silence_frames += 1

                    is_ep = False
                    if use_nemo and nemo_sess is not None:
                        await nemo_sess.send_pcm16(chunk)
                    elif stt is not None:
                        samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
                        upd = stt.feed_chunk(samples)
                        partial = upd.text if upd is not None else ""
                        is_ep = bool(upd.is_endpoint) if upd is not None else False
                        if partial and partial != last_partial:
                            last_partial = partial
                            partials.append(partial)
                            await ws.send_json({"partial": partial})
                            await _ingest_and_launch_clef(
                                session, clef_coord, session.turn_counter + 1, len(partials), partial
                            )

                    frame_ms_approx = max(16.0, (len(chunk) / 2) / 16.0)
                    silence_limit = max(5, int(session.cfg.silence_ms / frame_ms_approx))
                    min_speech_frames = max(3, int(session.cfg.min_speech_ms / frame_ms_approx))

                    if silence_frames >= silence_limit or is_ep:
                        if speech_frames < min_speech_frames:
                            if nemo_sess is not None:
                                await nemo_sess.abort()
                                nemo_sess = None
                            if clef_coord is not None:
                                clef_coord.finalize_turn()
                            if stt is not None:
                                stt = session.stt_engine.new_session()  # type: ignore[union-attr]
                            speech_active = False
                            pcm_chunks.clear()
                            partials.clear()
                            continue

                        clef_summary = clef_coord.finalize_turn() if clef_coord is not None else None
                        if use_nemo and nemo_sess is not None:
                            final_text, nemo_partials, _ = await nemo_sess.finalize()
                            if not partials and nemo_partials:
                                partials = nemo_partials
                            nemo_sess = None
                        elif stt is not None:
                            final_text = stt.finalize().text.strip() or last_partial.strip()
                            stt = session.stt_engine.new_session()  # type: ignore[union-attr]
                        else:
                            final_text = last_partial.strip()

                        await _save_turn_wav(session.record_dir, session.turn_counter + 1, pcm_chunks)
                        if final_text:
                            res = await session.process_turn(
                                final_text,
                                partial_texts=partials,
                                already_ingested_rev=len(partials) + 1,
                                speak=not session.cfg.text_only,
                                clef_summary=clef_summary,
                            )
                            await ws.send_json(res)
                        speech_active = False
                        speech_frames = 0
                        silence_frames = 0
                        last_partial = ""
                        pcm_chunks.clear()
                        partials.clear()
        finally:
            if nemo_sess is not None:
                await nemo_sess.abort()
        return ws

    app.router.add_get("/", index)
    app.router.add_get("/ws", ws_handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", session.cfg.browser_port)
    await site.start()
    print(f"Browser UI ready at http://127.0.0.1:{session.cfg.browser_port} (Ctrl+C to stop)")
    try:
        while True:
            await asyncio.sleep(3600)
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()


def summarize_sessions(sessions_dir: Path = SESSIONS_ROOT) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    if sessions_dir.exists():
        for p in sorted(sessions_dir.glob("*/session_summary.json")):
            try:
                rows.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                pass
    return {"sessions_dir": str(sessions_dir), "count": len(rows), "sessions": rows}


def _replay_mode_config(mode_key: str, asr: str) -> AssistantConfig:
    m = mode_key.strip()
    if m == "verified_evidence":
        return AssistantConfig(mode="transparent", inject_evidence=True, asr=asr)
    if m == "clef_flash":
        return AssistantConfig(mode="transparent", inject_evidence=True, system1="cloudflare-flash", asr=asr)
    if m == "clef_omni":
        return AssistantConfig(mode="transparent", inject_evidence=True, system1="cloudflare-omni", asr=asr)
    return AssistantConfig(mode=m, asr=asr)


async def replay_recording(name: str, compare_modes: list[str], *, asr: str = "nemotron") -> dict[str, Any]:
    rec_dir = RECORDINGS_ROOT / name
    wavs = sorted(rec_dir.glob("turn_*.wav"))
    if not wavs:
        raise FileNotFoundError(f"No recorded WAV turns found in {rec_dir}")

    from specflow_lab.speech import read_wav

    runtime = RealToolRuntime(enable_official_mcp_bridges=False)
    upstream = RealToolMcpServer(runtime, host="127.0.0.1", port=0)
    await upstream.start()
    nemo_srv: NemotronAsrServer | None = None
    stt_engine: StreamingSttEngine | None = None
    if asr == "nemotron" and NEMO_SPEECH_BIN.exists():
        nemo_srv = NemotronAsrServer(port=18092, binary=str(NEMO_SPEECH_BIN))
        await nemo_srv.start()
    else:
        stt_engine = StreamingSttEngine(DEFAULT_STT_MODEL, paths=default_paths(ROOT), num_threads=2)

    comparison: dict[str, Any] = {}
    try:
        for mode in compare_modes:
            runtime.reset()
            cfg = _replay_mode_config(mode, asr)
            sess = VoiceAssistantSession(cfg)
            sess.upstream = upstream
            sess.runtime = runtime
            sess.nemo_srv = nemo_srv
            sess.stt_engine = stt_engine
            if cfg.system1.startswith("cloudflare-"):
                creds = load_cloudflare_credentials()
                if creds is not None:
                    sess.cf_client = CloudflareClefClient(credentials=creds)

            sf_cfg = sess._tmp_dir / "specflow.toml"
            use_sf = cfg.mode == "transparent"
            if use_sf:
                sf_text = (ROOT / "examples/voice-specflow.toml").read_text(encoding="utf-8")
                if cfg.inject_evidence:
                    sf_text = sf_text.replace("wait_for_evidence = false", "wait_for_evidence = true").replace(
                        "max_tokens = 512", "max_tokens = 2048"
                    )
                sf_cfg.write_text(sf_text, encoding="utf-8")
                sf_pol = ROOT / "examples/voice-policy.toml"
            else:
                sf_cfg.write_text("[engine]\nmax_parallel_tools = 6\n", encoding="utf-8")
                pol_lines, skip_dep = [], False
                for line in (ROOT / "examples/voice-policy.toml").read_text(encoding="utf-8").splitlines():
                    if line.startswith("[tools.") and ".dependent_read]" in line:
                        skip_dep = True
                        continue
                    if skip_dep and (line.startswith("[") or not line.strip()):
                        skip_dep = False
                    if not skip_dep:
                        pol_lines.append(line)
                sf_pol = sess._tmp_dir / "policy-plain.toml"
                sf_pol.write_text("\n".join(pol_lines) + "\n", encoding="utf-8")

            sess.specflow_proc = SpecflowServeProcess(
                specflow_bin=SPECFLOW_BIN,
                variant=_specflow_variant_for(cfg),
                upstream_http_url=upstream.mcp_url,
                config_path=sf_cfg,
                policy_path=sf_pol,
                scopes=ALL_SCOPES,
                sidecar_token="rep-sc",
                mcp_auth_token="rep-mcp",
            )
            await sess.specflow_proc.start()
            sess.mcp_client = McpHttpClient(sess.specflow_proc.mcp_url, auth_token=sess.specflow_proc.mcp_auth_token)
            await sess.mcp_client.initialize()
            sess.sidecar = SpecflowSidecarClient(auth_token=sess.specflow_proc.sidecar_token, port=sess.specflow_proc.sidecar_port)
            await sess.sidecar.connect()
            turns_out: list[dict[str, Any]] = []
            try:
                for wpath in wavs:
                    samples, _ = read_wav(wpath, target_sample_rate=16000)
                    partials: list[str] = []
                    last_p = ""
                    rev = 1
                    turn_next = sess.turn_counter + 1
                    clef_coord = _new_clef_coord(sess, turn_next)
                    if nemo_srv is not None:
                        pcm16 = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()

                        async def _on_rep_partial(txt: str) -> None:
                            nonlocal last_p, rev
                            if txt != last_p:
                                last_p = txt
                                partials.append(txt)
                                await _ingest_and_launch_clef(sess, clef_coord, turn_next, rev, txt)
                                rev += 1

                        nsess = NemotronStreamingSession(nemo_srv.ws_url, on_partial=_on_rep_partial)
                        await nsess.start()
                        for i in range(0, len(pcm16), 640):
                            await nsess.send_pcm16(pcm16[i : i + 640])
                            await asyncio.sleep(0.02)
                        final_txt, n_partials, _ = await nsess.finalize()
                        if not partials and n_partials:
                            partials = n_partials
                    else:
                        assert stt_engine is not None
                        stt = stt_engine.new_session()
                        full = np.concatenate([samples, np.zeros(8000, dtype=np.float32)])
                        for i in range(0, len(full), 320):
                            u = stt.feed_chunk(full[i : i + 320])
                            if u and u.text and u.text != last_p:
                                last_p = u.text
                                partials.append(u.text)
                                await _ingest_and_launch_clef(sess, clef_coord, turn_next, rev, u.text)
                                rev += 1
                            await asyncio.sleep(0.02)
                        final_txt = stt.finalize().text.strip() or last_p.strip()

                    clef_summary = clef_coord.finalize_turn() if clef_coord is not None else None
                    res = await sess.process_turn(
                        final_txt,
                        partial_texts=partials,
                        already_ingested_rev=rev,
                        speak=False,
                        clef_summary=clef_summary,
                    )
                    turns_out.append({"wav": wpath.name, **{k: v for k, v in res.items() if k != "audio_wav_b64"}})
            finally:
                if sess.cf_client is not None:
                    await sess.cf_client.close()
                await sess.http.aclose()
                await sess.sidecar.close()
                await sess.mcp_client.close()
                sess.specflow_proc.stop()
            e2es = [t["e2e_ms"] for t in turns_out]
            waits = [t["tool_wait_total_ms"] for t in turns_out]
            comparison[mode] = {
                "turns": len(turns_out),
                "mean_e2e_ms": round(sum(e2es) / len(e2es), 2),
                "mean_tool_wait_ms": round(sum(waits) / len(waits), 2),
                "upstream_calls": runtime.stats()["total_calls"],
                "rows": turns_out,
            }
    finally:
        if nemo_srv is not None:
            nemo_srv.stop()
        await upstream.close()
    out_path = rec_dir / "comparison_report.json"
    out_path.write_text(json.dumps({"recording": name, "asr": asr, "modes": comparison}, indent=2), encoding="utf-8")
    return {"recording": name, "report_path": str(out_path), "modes": comparison}


async def main_async(cfg: AssistantConfig) -> None:
    session = VoiceAssistantSession(cfg)
    await session.start()
    try:
        if cfg.ui == "browser":
            await run_browser_ui(session)
        else:
            await run_terminal_voice(session)
    finally:
        await session.close()


def main() -> None:
    p = argparse.ArgumentParser(description="SpecFlow M14 Interactive Local Voice Assistant")
    p.add_argument("--mode", choices=["ordinary", "optimized", "transparent"], default="transparent")
    p.add_argument("--prepared-select", action="store_true")
    p.add_argument("--inject-evidence", action="store_true")
    p.add_argument(
        "--system1",
        choices=["none", "local", "cloudflare-flash", "cloudflare-clef", "cloudflare-omni"],
        default="none",
    )
    p.add_argument("--voice-backend", choices=["sherpa", "nemo"], default="sherpa")
    p.add_argument("--asr", choices=["nemotron", "zipformer"], default="nemotron")
    p.add_argument("--record-session", type=str, default=None)
    p.add_argument("--replay-recording", type=str, default=None)
    p.add_argument("--compare", type=str, default="ordinary,optimized,transparent")
    p.add_argument("--ui", choices=["terminal", "browser"], default="terminal")
    p.add_argument("--text-only", action="store_true")
    p.add_argument("--eos-refiner", action="store_true")
    p.add_argument("--browser-port", type=int, default=8765)
    p.add_argument("--audio-device", type=str, default=None)
    p.add_argument("--capture-rate", type=int, default=16000)
    p.add_argument("--capture-channels", type=int, default=2)
    p.add_argument("--channel-select", choices=["auto", "0", "1", "mix"], default="auto")
    p.add_argument("--vad-threshold", type=float, default=0.012)
    p.add_argument("--silence-ms", type=int, default=600)
    p.add_argument("--allow-remote-audio", action="store_true")
    p.add_argument("--summarize", type=Path, default=None)
    ns = p.parse_args()

    if ns.summarize is not None:
        rep = summarize_sessions(ns.summarize)
        print(json.dumps(rep, indent=2))
        return

    if ns.replay_recording is not None:
        modes = [m.strip() for m in ns.compare.split(",") if m.strip()]
        rep = asyncio.run(replay_recording(ns.replay_recording, modes, asr=ns.asr))
        for m, stats in rep["modes"].items():
            print(f"{m:14s} turns={stats['turns']} mean_e2e={stats['mean_e2e_ms']}ms mean_wait={stats['mean_tool_wait_ms']}ms upstream={stats['upstream_calls']}")
        print("Report:", rep["report_path"])
        return

    cfg = AssistantConfig(
        mode=ns.mode,
        prepared_select=ns.prepared_select,
        inject_evidence=ns.inject_evidence,
        system1=ns.system1,
        voice_backend=ns.voice_backend,
        asr=ns.asr,
        record_session=ns.record_session,
        ui=ns.ui,
        text_only=ns.text_only,
        eos_refiner=ns.eos_refiner,
        browser_port=ns.browser_port,
        audio_device=ns.audio_device,
        capture_rate=ns.capture_rate,
        capture_channels=ns.capture_channels,
        channel_select=ns.channel_select,
        vad_threshold=ns.vad_threshold,
        silence_ms=ns.silence_ms,
        allow_remote_audio=ns.allow_remote_audio,
    )
    try:
        asyncio.run(main_async(cfg))
    except KeyboardInterrupt:
        sys.exit(0)


if __name__ == "__main__":
    main()
