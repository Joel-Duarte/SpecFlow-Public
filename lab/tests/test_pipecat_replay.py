from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from specflow_lab.agent_pipecat import AgentPipelineConfig, PipecatVoiceAgent
from specflow_lab.llm_manager import LlamaServerManager
from specflow_lab.replay import (
    RealtimeAudioReplayHarness,
    iter_pcm16_frames,
    load_pcm16_frames,
)
from specflow_lab.sidecar_client import MockAdminClient, make_auth_context
from specflow_lab.speech import (
    DEFAULT_VITS_MODEL,
    StreamingSttEngine,
    TtsSynthesizer,
    write_wav,
)
from specflow_lab.user_sim import (
    BranchingScenarioSpec,
    CachedUserClip,
    WriteExpectation,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="module")
def shared_stt() -> StreamingSttEngine:
    return StreamingSttEngine(num_threads=2)


@pytest.fixture(scope="module")
def shared_tts() -> TtsSynthesizer:
    return TtsSynthesizer(DEFAULT_VITS_MODEL, num_threads=4)


@pytest.fixture(scope="module")
def shared_llama_endpoint():
    mgr = LlamaServerManager()
    with mgr as endpoint:
        yield endpoint


class _LocalTestMcpServer:
    def __init__(self) -> None:
        self.tool_calls: list[tuple[str, dict[str, Any]]] = []
        self.sent_emails: list[dict[str, Any]] = []
        self._httpd: HTTPServer | None = None
        self._thread: threading.Thread | None = None
        self.port: int = 0

    def start(self) -> None:
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/admin/state":
                    body = json.dumps(
                        {
                            "sent_emails": parent.sent_emails,
                            "committed_events": [],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                self.send_response(404)
                self.end_headers()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                method = payload.get("method")
                req_id = payload.get("id")

                if method == "notifications/initialized":
                    self.send_response(202)
                    self.end_headers()
                    return

                if method == "initialize":
                    resp_obj = {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": {"tools": {}},
                        },
                    }
                    body = json.dumps(resp_obj).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", "test-mcp-sess")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if method == "tools/list":
                    result = {
                        "tools": [
                            {
                                "name": "weather.forecast",
                                "description": "Get the weather forecast for a city and date.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {
                                        "location": {"type": "string"},
                                        "date": {"type": "string"},
                                    },
                                    "required": ["location"],
                                },
                            },
                            {
                                "name": "calendar.next_event",
                                "description": "Get the user's next upcoming calendar meeting.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"date": {"type": "string"}},
                                },
                            },
                            {
                                "name": "calendar.list_events",
                                "description": "List all calendar events for the week.",
                                "inputSchema": {
                                    "type": "object",
                                    "properties": {"range": {"type": "string"}},
                                },
                            },
                        ]
                    }
                elif method == "tools/call":
                    tool_name = str(payload.get("params", {}).get("name", ""))
                    tool_args = dict(payload.get("params", {}).get("arguments") or {})
                    parent.tool_calls.append((tool_name, tool_args))
                    if tool_name == "weather.forecast":
                        loc = tool_args.get("location", "Porto")
                        result = {
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Forecast for {loc}: sunny with a high of 21 degrees Celsius.",
                                }
                            ],
                            "structuredContent": {
                                "location": loc,
                                "condition": "sunny",
                                "temperature_c": 21,
                            },
                        }
                    elif tool_name == "calendar.next_event":
                        result = {
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Next meeting: Architecture Review at 3:00 PM today.",
                                }
                            ],
                            "structuredContent": {
                                "title": "Architecture Review",
                                "start_time": "15:00",
                            },
                        }
                    elif tool_name == "calendar.list_events":
                        result = {
                            "content": [
                                {
                                    "type": "text",
                                    "text": (
                                        "Monday 9 AM Sprint Planning with Engineering, "
                                        "Tuesday 11 AM Design Review with Product, "
                                        "Wednesday 2 PM Security Audit Sync, "
                                        "Thursday 4 PM Quarterly Roadmap Review, "
                                        "Friday 10 AM Release Readiness Signoff."
                                    ),
                                }
                            ],
                        }
                    else:
                        result = {"isError": True, "content": [{"type": "text", "text": "unknown tool"}]}
                else:
                    result = {}

                body = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self._httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    @property
    def mcp_url(self) -> str:
        return f"http://127.0.0.1:{self.port}/mcp"

    @property
    def admin_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


async def _start_test_sidecar(
    *,
    token: str,
    compiled_context: dict[str, Any] | None = None,
    prepared_actions: list[dict[str, Any]] | None = None,
    on_commit: Any = None,
):
    received_ops: list[dict[str, Any]] = []

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                line = await reader.readline()
                if not line:
                    break
                frame = json.loads(line.decode("utf-8"))
                tok = str(frame.get("token", "")).removeprefix("Bearer ").strip()
                if tok != token:
                    resp: dict[str, Any] = {"ok": False, "error": "unauthorized"}
                else:
                    received_ops.append(frame)
                    op = frame.get("op", "ingest")
                    if op == "ingest":
                        resp = {"ok": True, "outcome": "enqueued"}
                    elif op == "before_response":
                        resp = {
                            "ok": True,
                            "compiled_context": compiled_context,
                            "prepared_actions": prepared_actions or [],
                            "trace": None,
                        }
                    elif op == "authorize_commit":
                        if on_commit is not None:
                            on_commit(frame)
                        resp = {
                            "ok": True,
                            "action_id": frame.get("action_id"),
                            "state": "committed",
                            "plan_hash": frame.get("plan_hash"),
                            "response": {"is_error": False, "payload": {"status": "sent"}},
                        }
                    elif op == "stats":
                        resp = {"ok": True, "mode": "inject", "stats": {"speculative_dispatches": 1}}
                    else:
                        resp = {"ok": True}
                writer.write((json.dumps(resp) + "\n").encode("utf-8"))
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    return server, port, received_ops


@pytest.mark.asyncio
async def test_realtime_frame_pacing_and_zero_lookahead(tmp_path: Path) -> None:
    sr = 16000
    num_frames = 30
    frame_samples = int(sr * 0.020)
    samples = np.zeros(num_frames * frame_samples, dtype=np.float32)
    for idx in range(num_frames):
        level = (idx + 1) / (num_frames + 2)
        samples[idx * frame_samples : (idx + 1) * frame_samples] = level

    wav_path = tmp_path / "ramp.wav"
    write_wav(wav_path, samples, sr)

    chunks, est_eos = load_pcm16_frames(wav_path, frame_ms=20, sample_rate=sr)
    assert len(chunks) == num_frames
    assert est_eos >= 580.0
    assert all(len(c.pcm16_bytes) == frame_samples * 2 for c in chunks)

    class RecordingSession:
        def __init__(self) -> None:
            self.arrivals: list[tuple[float, float]] = []

        async def push_audio_frame(
            self, pcm16_bytes: bytes, *, sample_rate: int = 16000, num_channels: int = 1
        ) -> None:
            now = time.monotonic()
            mean_val = float(np.mean(np.frombuffer(pcm16_bytes, dtype=np.int16))) / 32768.0
            self.arrivals.append((now, mean_val))

        async def flush_utterance(self, turn_index: int, tail_silence_ms: int = 300) -> None:
            return

    class DummyTrace:
        audio_start_mono: float | None = None
        actual_eos_mono: float | None = None
        turn_index: int = 1

    class DummyHandle:
        def __init__(self) -> None:
            self.trace = DummyTrace()
            self.eos_event = asyncio.Event()
            self.eos_event.set()

    harness = RealtimeAudioReplayHarness(frame_ms=20, sample_rate=sr, trailing_silence_ms=0)

    rt_session = RecordingSession()
    rt_handle = DummyHandle()
    t0 = time.monotonic()
    await harness._stream_utterance_frames(
        rt_session,  # type: ignore[arg-type]
        rt_handle,
        audio_path=wav_path,
        accelerated_sim=False,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert len(rt_session.arrivals) == num_frames
    assert 540.0 <= elapsed_ms <= 800.0, f"expected ~600ms real-time pacing, got {elapsed_ms:.1f}ms"

    timestamps = [t for t, _ in rt_session.arrivals]
    levels = [lvl for _, lvl in rt_session.arrivals]
    assert all(timestamps[i] <= timestamps[i + 1] for i in range(len(timestamps) - 1))
    assert all(levels[i] < levels[i + 1] for i in range(len(levels) - 1))

    deltas_ms = [(timestamps[i + 1] - timestamps[i]) * 1000.0 for i in range(len(timestamps) - 1)]
    p95_jitter = float(np.percentile(np.abs(np.asarray(deltas_ms) - 20.0), 95))
    assert p95_jitter < 25.0, f"pacing p95 jitter too high: {p95_jitter:.2f}ms"

    fast_session = RecordingSession()
    fast_handle = DummyHandle()
    t_fast = time.monotonic()
    await harness._stream_utterance_frames(
        fast_session,  # type: ignore[arg-type]
        fast_handle,
        audio_path=wav_path,
        accelerated_sim=True,
    )
    fast_ms = (time.monotonic() - t_fast) * 1000.0
    assert len(fast_session.arrivals) == num_frames
    assert fast_ms < 250.0


@pytest.mark.asyncio
async def test_pipecat_pipeline_real_stt_llm_tts_and_sidecar_fail_open(
    tmp_path: Path,
    shared_stt: StreamingSttEngine,
    shared_tts: TtsSynthesizer,
    shared_llama_endpoint: Any,
) -> None:
    mcp_srv = _LocalTestMcpServer()
    mcp_srv.start()

    user_wav = tmp_path / "weather_porto.wav"
    shared_tts.synthesize_to_wav(
        "What is the weather forecast for Porto tomorrow?",
        user_wav,
        target_sample_rate=16000,
    )

    harness = RealtimeAudioReplayHarness(frame_ms=20, sample_rate=16000, trailing_silence_ms=900)
    auth = make_auth_context()

    try:
        baseline_cfg = AgentPipelineConfig(
            llm_base_url=shared_llama_endpoint.base_url,
            llm_model=shared_llama_endpoint.model_id,
            mcp_url=mcp_srv.mcp_url,
            eos_refiner_model="sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
            sidecar_mode="baseline",
            variant="A",
            output_audio_dir=tmp_path / "out_baseline",
            realtime_playback=False,
        )
        baseline_agent = PipecatVoiceAgent(
            baseline_cfg, stt_engine=shared_stt, tts_synthesizer=shared_tts
        )
        res_base = await harness.replay_single_turn(
            baseline_agent,
            scenario_id="smoke_weather_baseline",
            audio_path=user_wav,
            session_id="sess-base-1",
            auth_context=auth,
            accelerated_sim=True,
        )
        assert res_base.error is None
        assert res_base.accelerated_sim is True
        assert len(res_base.turns) == 1
        t_base = res_base.turns[0]
        assert len(t_base.interim_transcripts) >= 1
        assert "porto" in t_base.user_transcript.lower()
        assert any(tc.tool == "weather.forecast" for tc in t_base.tool_calls)
        assert "21" in t_base.assistant_text or "sunny" in t_base.assistant_text.lower()
        assert t_base.assistant_wav_path is not None and Path(t_base.assistant_wav_path).is_file()
        assert t_base.assistant_audio_duration_ms > 300.0
        assert t_base.audio_start_mono is not None
        assert t_base.first_partial_mono is not None
        assert t_base.detected_eos_mono is not None
        assert t_base.llm_request_mono is not None
        assert t_base.llm_first_token_mono is not None
        assert t_base.first_audio_mono is not None
        assert t_base.playback_done_mono is not None
        assert (
            t_base.audio_start_mono
            <= t_base.first_partial_mono
            <= t_base.detected_eos_mono
            <= t_base.llm_request_mono
            <= t_base.llm_first_token_mono
            <= t_base.first_audio_mono
            <= t_base.playback_done_mono
        )

        compiled_ctx = {
            "turn": {"session": "sess-inject-1", "turn": 1, "revision": 2},
            "complete": True,
            "estimated_tokens": 42,
            "untrusted_boundary": True,
            "evidence": [
                {
                    "source": "weather.forecast",
                    "record_id": "weather:porto:tomorrow",
                    "observed_at": "2026-12-04T14:00:00Z",
                    "expires_at": "2026-12-04T14:30:00Z",
                    "verified_for": {"location": "Porto", "date": "tomorrow"},
                    "data": {
                        "location": "Porto",
                        "condition": "sunny",
                        "temperature_c": 21,
                    },
                }
            ],
        }
        sidecar_srv, sidecar_port, sidecar_ops = await _start_test_sidecar(
            token="lab-token",
            compiled_context=compiled_ctx,
        )
        try:
            mcp_calls_before = len(mcp_srv.tool_calls)
            inject_cfg = AgentPipelineConfig(
                llm_base_url=shared_llama_endpoint.base_url,
                llm_model=shared_llama_endpoint.model_id,
                mcp_url=mcp_srv.mcp_url,
                sidecar_mode="inject",
                variant="F",
                sidecar_port=sidecar_port,
                sidecar_auth_token="lab-token",
                output_audio_dir=tmp_path / "out_inject",
                realtime_playback=False,
            )
            inject_agent = PipecatVoiceAgent(
                inject_cfg, stt_engine=shared_stt, tts_synthesizer=shared_tts
            )
            res_inj = await harness.replay_single_turn(
                inject_agent,
                scenario_id="smoke_weather_inject",
                audio_path=user_wav,
                session_id="sess-inject-1",
                auth_context=auth,
                accelerated_sim=True,
            )
            assert res_inj.error is None
            t_inj = res_inj.turns[0]
            assert t_inj.context_injected is True
            assert t_inj.context_verified_mono is not None
            assert t_inj.context_injected_mono is not None
            assert t_inj.tool_call_eliminated is True
            assert len(t_inj.tool_calls) == 0
            assert len(mcp_srv.tool_calls) == mcp_calls_before
            assert "21" in t_inj.assistant_text or "sunny" in t_inj.assistant_text.lower()
            assert any(op.get("op") == "before_response" for op in sidecar_ops)
            assert t_inj.sidecar_stats.get("ok") is True
        finally:
            sidecar_srv.close()
            await sidecar_srv.wait_closed()

        dead_port = _find_free_port()
        failopen_cfg = AgentPipelineConfig(
            llm_base_url=shared_llama_endpoint.base_url,
            llm_model=shared_llama_endpoint.model_id,
            mcp_url=mcp_srv.mcp_url,
            sidecar_mode="inject",
            variant="F-failopen",
            sidecar_port=dead_port,
            sidecar_auth_token="lab-token",
            sidecar_timeout_s=0.5,
            output_audio_dir=tmp_path / "out_failopen",
            realtime_playback=False,
        )
        failopen_agent = PipecatVoiceAgent(
            failopen_cfg, stt_engine=shared_stt, tts_synthesizer=shared_tts
        )
        res_fo = await harness.replay_single_turn(
            failopen_agent,
            scenario_id="smoke_weather_failopen",
            audio_path=user_wav,
            session_id="sess-failopen-1",
            auth_context=auth,
            accelerated_sim=True,
        )
        assert res_fo.error is None
        t_fo = res_fo.turns[0]
        assert len(t_fo.sidecar_errors) >= 1
        assert t_fo.context_injected is False
        assert any(tc.tool == "weather.forecast" for tc in t_fo.tool_calls)
        assert t_fo.assistant_wav_path is not None and Path(t_fo.assistant_wav_path).is_file()
        assert "21" in t_fo.assistant_text or "sunny" in t_fo.assistant_text.lower()
    finally:
        mcp_srv.stop()


@pytest.mark.asyncio
async def test_event_relative_barge_in_cancellation(
    tmp_path: Path,
    shared_stt: StreamingSttEngine,
    shared_tts: TtsSynthesizer,
    shared_llama_endpoint: Any,
) -> None:
    mcp_srv = _LocalTestMcpServer()
    mcp_srv.start()

    turn1_wav = tmp_path / "turn1_schedule.wav"
    shared_tts.synthesize_to_wav(
        "Read through my entire schedule for this week starting from Monday.",
        turn1_wav,
        target_sample_rate=16000,
    )
    barge_wav = tmp_path / "barge_in_next.wav"
    shared_tts.synthesize_to_wav(
        "Hold on, stop right there, just tell me my next meeting time.",
        barge_wav,
        target_sample_rate=16000,
    )

    cfg = AgentPipelineConfig(
        llm_base_url=shared_llama_endpoint.base_url,
        llm_model=shared_llama_endpoint.model_id,
        mcp_url=mcp_srv.mcp_url,
        sidecar_mode="baseline",
        variant="A-barge",
        output_audio_dir=tmp_path / "out_barge",
        realtime_playback=True,
        system_prompt=(
            "You are a voice assistant. When listing a weekly schedule, read out every single day "
            "from Monday through Friday in full detail in natural spoken sentences."
        ),
    )
    agent = PipecatVoiceAgent(cfg, stt_engine=shared_stt, tts_synthesizer=shared_tts)
    harness = RealtimeAudioReplayHarness(frame_ms=20, sample_rate=16000, trailing_silence_ms=900)

    try:
        result = await harness.replay_interruption(
            agent,
            scenario_id="smoke_barge_in",
            initial_audio_path=turn1_wav,
            barge_in_audio_path=barge_wav,
            barge_in_offset_ms=250.0,
            session_id="sess-barge-1",
            auth_context=make_auth_context(),
            accelerated_sim=False,
        )
        assert result.error is None
        assert result.replay_kind == "interruption"
        assert result.accelerated_sim is False
        assert len(result.turns) == 2

        t1, t2 = result.turns
        assert t1.interrupted is True, f"expected Turn 1 to be interrupted, got {t1.to_dict()}"
        assert t1.first_audio_mono is not None
        assert t1.barge_in_onset_mono is not None
        assert t1.playback_stopped_mono is not None
        assert (t1.barge_in_onset_mono - t1.first_audio_mono) * 1000.0 >= 220.0
        assert t1.interruption_stop_ms is not None
        assert 0.0 <= t1.interruption_stop_ms <= 250.0, (
            f"expected fast barge-in stop latency, got {t1.interruption_stop_ms:.1f}ms"
        )

        assert "meeting" in t2.user_transcript.lower() or "next" in t2.user_transcript.lower()
        assert t2.assistant_text
        assert t2.assistant_wav_path is not None and Path(t2.assistant_wav_path).is_file()
    finally:
        mcp_srv.stop()


@pytest.mark.asyncio
async def test_branching_conversation_with_prepared_writes(
    tmp_path: Path,
    shared_stt: StreamingSttEngine,
    shared_tts: TtsSynthesizer,
    shared_llama_endpoint: Any,
) -> None:
    mcp_srv = _LocalTestMcpServer()
    mcp_srv.start()

    init_wav = tmp_path / "send_email.wav"
    approve_wav = tmp_path / "approve.wav"
    reject_wav = tmp_path / "reject.wav"
    wrong_wav = tmp_path / "wrong.wav"

    shared_tts.synthesize_to_wav(
        "Draft an email to maya at example dot com with subject Launch Readiness saying we are green.",
        init_wav,
        target_sample_rate=16000,
    )
    shared_tts.synthesize_to_wav(
        "Yes, that looks right, go ahead and commit it.",
        approve_wav,
        target_sample_rate=16000,
    )
    shared_tts.synthesize_to_wav(
        "No, cancel that action.",
        reject_wav,
        target_sample_rate=16000,
    )
    shared_tts.synthesize_to_wav(
        "No, that does not match.",
        wrong_wav,
        target_sample_rate=16000,
    )

    clips = {
        "init_email": CachedUserClip(
            clip_id="init_email",
            transcript="Draft an email to maya@example.com with subject Launch Readiness.",
            audio_path=str(init_wav),
        ),
        "write_approve": CachedUserClip(
            clip_id="write_approve",
            transcript="Yes, that looks right, go ahead and commit it.",
            audio_path=str(approve_wav),
        ),
        "write_reject": CachedUserClip(
            clip_id="write_reject",
            transcript="No, cancel that action.",
            audio_path=str(reject_wav),
        ),
        "write_reject_wrong_args": CachedUserClip(
            clip_id="write_reject_wrong_args",
            transcript="No, cancel that action.",
            audio_path=str(reject_wav),
        ),
        "reject_wrong_answer": CachedUserClip(
            clip_id="reject_wrong_answer",
            transcript="No, that does not match.",
            audio_path=str(wrong_wav),
        ),
    }

    committed_frames: list[dict[str, Any]] = []

    def _on_commit(frame: dict[str, Any]) -> None:
        committed_frames.append(frame)
        mcp_srv.sent_emails.append({"to": "maya@example.com", "subject": "Launch Readiness"})

    prepared_action = {
        "action_id": "act-email-1",
        "tool": "email.send",
        "canonical_args": json.dumps({"to": "maya@example.com", "subject": "Launch Readiness"}),
        "human_preview": "Send email to maya@example.com with subject Launch Readiness",
        "plan_hash": "sha256-plan-launch-1",
        "expires_at": "2026-12-04T15:00:00Z",
    }
    sidecar_srv, sidecar_port, _ = await _start_test_sidecar(
        token="lab-token",
        prepared_actions=[prepared_action],
        on_commit=_on_commit,
    )

    spec = BranchingScenarioSpec(
        scenario_id="branch_write_approve",
        initial_clip_id="init_email",
        write_expectation=WriteExpectation(
            policy="approve",
            expected_tool="email.send",
            required_args={"to": "maya@example.com"},
            state_collection_key="sent_emails",
            initial_state_count=0,
        ),
    )

    cfg = AgentPipelineConfig(
        llm_base_url=shared_llama_endpoint.base_url,
        llm_model=shared_llama_endpoint.model_id,
        mcp_url=mcp_srv.mcp_url,
        sidecar_mode="prepared-writes",
        variant="G",
        sidecar_port=sidecar_port,
        sidecar_auth_token="lab-token",
        output_audio_dir=tmp_path / "out_branch",
        realtime_playback=False,
    )
    agent = PipecatVoiceAgent(cfg, stt_engine=shared_stt, tts_synthesizer=shared_tts)
    harness = RealtimeAudioReplayHarness(frame_ms=20, sample_rate=16000, trailing_silence_ms=900)

    try:
        async with MockAdminClient(mcp_srv.admin_url) as admin:
            res = await harness.replay_branching_conversation(
                agent,
                spec=spec,
                clip_library=clips,
                session_id="sess-branch-1",
                auth_context=make_auth_context(),
                mock_admin=admin,
                accelerated_sim=True,
            )
        assert res.error is None
        assert res.replay_kind == "branching"
        assert res.controller_outcome is not None
        assert res.controller_outcome["final_state"] == "completed"
        assert res.controller_outcome["write_decision"] == "approved"
        assert res.controller_outcome["unauthorized_write_detected"] is False
        assert len(committed_frames) == 1
        assert committed_frames[0]["action_id"] == "act-email-1"
        assert committed_frames[0]["plan_hash"] == "sha256-plan-launch-1"
        assert res.user_controller_overhead_ms >= 0.0
        assert res.mock_admin_overhead_ms >= 0.0
        assert len(res.turns) == 2
        assert len(res.turns[0].prepared_writes) == 1
    finally:
        sidecar_srv.close()
        await sidecar_srv.wait_closed()
        mcp_srv.stop()
