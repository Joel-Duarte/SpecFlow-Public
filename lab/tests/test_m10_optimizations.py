from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest

from specflow_lab.agent_pipecat import (
    AgentPipelineConfig,
    HeadlessAudioOutputCapture,
    LocalOpenAIMcpLLMProcessor,
    SherpaStreamingSTTService,
    SpecflowSidecarProcessor,
    SpecflowTurnContextFrame,
    TurnTraceRecord,
    _is_dangling_tail,
    _SessionCoordinator,
    _TurnHandle,
)
from specflow_lab.evaluator import HierarchicalEvaluator
from specflow_lab.sidecar_client import SpecflowSidecarClient
from specflow_lab.speech import SttUpdate
from pipecat.frames.frames import (
    InterimTranscriptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
)


def test_dangling_tail_detection() -> None:
    assert _is_dangling_tail("WHAT IS THE WEATHER IN") is True
    assert _is_dangling_tail("LOOK UP") is True
    assert _is_dangling_tail("CONVERT 72") is True
    assert _is_dangling_tail("CONVERT 100") is True
    assert _is_dangling_tail("CALCULATE EIGHTEEN PER CENT") is True
    assert _is_dangling_tail("HELLO") is True
    assert _is_dangling_tail("WHAT IS THE WEATHER IN PORTO") is False
    assert _is_dangling_tail("CONVERT 72 FAHRENHEIT TO CELSIUS") is False
    assert _is_dangling_tail("SUMMARIZE EVERY CALENDAR COMMITMENT SLATED FOR TUESDAY") is False


def test_reference_date_injected_into_system_prompt(tmp_path: Path) -> None:
    cfg = AgentPipelineConfig(
        llm_base_url="http://127.0.0.1:9999/v1",
        llm_model="test-model",
        reference_date="2026-12-04",
    )
    coord = _SessionCoordinator(
        session_id="s1",
        auth_context=None,
        output_audio_dir=tmp_path,
        realtime_playback=False,
    )
    llm = LocalOpenAIMcpLLMProcessor(cfg, coord, mcp_client=None)
    sys_msg = llm._messages[0]["content"]
    assert "Current date: 2026-12-04 (Friday)." in sys_msg


def test_split_first_clause_fast_path(tmp_path: Path) -> None:
    cfg = AgentPipelineConfig(
        llm_base_url="http://127.0.0.1:9999/v1",
        llm_model="test-model",
    )
    coord = _SessionCoordinator(
        session_id="s-clause",
        auth_context=None,
        output_audio_dir=tmp_path,
        realtime_playback=False,
    )
    llm = LocalOpenAIMcpLLMProcessor(cfg, coord, mcp_client=None)
    s1 = "The forecast for Porto on 2026-05-12 is partly cloudy with a temperature of 17 degrees Celsius."
    c1, r1 = llm._split_first_clause(s1)
    assert c1 and r1
    assert f"{c1} {r1}" == s1
    assert len(c1.split()) <= 6
    s2 = "Short answer."
    assert llm._split_first_clause(s2) == ("Short answer.", "")


@pytest.mark.asyncio
async def test_smart_endpointing_fast_vs_dangling(tmp_path: Path) -> None:
    class FakeSession:
        def __init__(self, text: str) -> None:
            self.text = text
            self.samples_fed = 0

        def feed_chunk(self, samples_f32: np.ndarray) -> SttUpdate | None:
            prev = self.samples_fed
            self.samples_fed += int(samples_f32.size)
            if prev == 0:
                return SttUpdate(
                    text=self.text,
                    is_final=False,
                    is_endpoint=False,
                    audio_end_sample=self.samples_fed,
                    audio_time_ms=20.0,
                    wall_ms=1.0,
                )
            return None

        def finalize(self, tail_silence_ms: int = 0) -> SttUpdate:
            return SttUpdate(
                text=self.text,
                is_final=True,
                is_endpoint=True,
                audio_end_sample=self.samples_fed,
                audio_time_ms=100.0,
                wall_ms=1.0,
            )

    class FakeEngine:
        sample_rate = 16000
        model_spec = MagicMock(name="zipformer")

        def __init__(self, text: str) -> None:
            self._text = text

        def new_session(self) -> FakeSession:
            return FakeSession(self._text)

    class FakeRefiner:
        def transcribe(self, audio: np.ndarray, sample_rate: int = 16000) -> tuple[str, float]:
            return "What is the weather in Porto?", 12.0

    async def _run_case(text: str, silence_frames: int, use_refiner: bool = False) -> tuple[bool, list[Any]]:
        coord = _SessionCoordinator(
            session_id="s-ep",
            auth_context=None,
            output_audio_dir=tmp_path,
            realtime_playback=False,
        )
        turn = _TurnHandle(
            TurnTraceRecord(scenario_id="ep", session_id="s-ep", turn_index=1, variant="M10", mode="inject")
        )
        coord.activate_turn(turn)
        stt = SherpaStreamingSTTService(
            FakeEngine(text),  # type: ignore[arg-type]
            coord,
            eos_refiner=FakeRefiner() if use_refiner else None,  # type: ignore[arg-type]
            smart_endpointing=True,
            endpoint_silence_ms=140,
            dangling_silence_ms=380,
            speculative_refine_silence_ms=60,
        )
        speech = (np.ones(320, dtype=np.float32) * 0.1 * 32767.0).astype(np.int16).tobytes()
        silence = np.zeros(320, dtype=np.int16).tobytes()
        frames: list[Any] = []
        async for f in stt.run_stt(speech):
            if f is not None:
                frames.append(f)
        for _ in range(silence_frames):
            await asyncio.sleep(0.005)
            async for f in stt.run_stt(silence):
                if f is not None:
                    frames.append(f)
        return turn.eos_emitted, frames

    # Complete unpunctuated ALL-CAPS utterance endpoints within ~140-160ms (8 frames of 20ms)
    ep_ok, frames_ok = await _run_case("WHAT IS THE WEATHER IN PORTO", 8, use_refiner=True)
    assert ep_ok is True
    assert any(isinstance(f, TranscriptionFrame) and f.text == "What is the weather in Porto?" for f in frames_ok)
    assert any(
        isinstance(f, InterimTranscriptionFrame)
        and isinstance(f.result, dict)
        and f.result.get("speculative_candidate") is True
        for f in frames_ok
    )

    # Dangling utterance does NOT prematurely cut at 160ms (8 frames)
    ep_dang, _ = await _run_case("WHAT IS THE WEATHER IN", 8, use_refiner=False)
    assert ep_dang is False


@pytest.mark.asyncio
async def test_sidecar_ingest_forwards_session_auth_context(tmp_path: Path) -> None:
    client = SpecflowSidecarClient(host="127.0.0.1", port=9999, auth_token="tok")
    sent_frames: list[dict[str, Any]] = []

    async def _fake_send(frame: dict[str, Any]) -> dict[str, Any]:
        sent_frames.append(frame)
        return {"ok": True}

    client._send_frame = _fake_send  # type: ignore[method-assign]
    auth = {"tenant": "t1", "principal": "p1", "scopes": ["weather.read"], "policy_epoch": 1}
    coord = _SessionCoordinator(
        session_id="s-auth",
        auth_context=auth,
        output_audio_dir=tmp_path,
        realtime_playback=False,
    )
    proc = SpecflowSidecarProcessor(
        coord,
        mode="inject",
        sidecar_client=client,
    )
    turn = _TurnHandle(
        TurnTraceRecord(scenario_id="a1", session_id="s-auth", turn_index=1, variant="M10", mode="inject")
    )
    coord.activate_turn(turn)
    proc.push_frame = AsyncMock()  # type: ignore[method-assign]
    await proc.process_frame(
        InterimTranscriptionFrame(text="Check my", user_id="u", timestamp="0"),
        None,  # type: ignore[arg-type]
    )
    await asyncio.sleep(0.02)
    await proc.process_frame(
        TranscriptionFrame(text="Check my calendar", user_id="u", timestamp="1"),
        None,  # type: ignore[arg-type]
    )
    await proc.drain_background()
    assert len(sent_frames) >= 2
    assert any(f.get("op") == "ingest" for f in sent_frames)
    assert all(f.get("auth_context") == auth for f in sent_frames)


def test_evaluator_multitool_and_injected_arg_verification() -> None:
    ev = HierarchicalEvaluator(enable_l1=False, enable_l2=False, verify_spoken_wav=False)
    # Multi-tool dependent read should match expected_args across combined tool calls
    verdict_dep = ev.evaluate_turn(
        trace={
            "scenario_id": "dep1",
            "tool_calls": [
                {"tool": "contacts.search", "args": {"query": "Clara Jensen"}, "completed_mono": 1.0},
                {"tool": "contacts.get", "args": {"contact_id": "cnt-clara"}, "completed_mono": 1.2},
            ],
            "assistant_text": "Clara Jensen's phone is +1-555-0100.",
            "first_audio_mono": 1.5,
            "actual_eos_mono": 0.5,
        },
        ground_truth={
            "scenario_id": "dep1",
            "expected_tools": ["contacts.search", "contacts.get"],
            "expected_args": {"query": "Clara Jensen"},
            "required_facts": ["+1-555-0100"],
        },
    )
    assert verdict_dep.passed is True

    # Injected evidence with wrong verified_for arg must fail arg_mismatch
    verdict_bad_inj = ev.evaluate_turn(
        trace={
            "scenario_id": "inj1",
            "context_injected": True,
            "injected_evidence_sources": ["weather.forecast"],
            "compiled_context": {
                "complete": True,
                "evidence": [{"source": "weather.forecast", "verified_for": {"location": "Boston"}}],
            },
            "tool_calls": [],
            "assistant_text": "It is 15C in Tokyo.",
            "first_audio_mono": 0.9,
            "actual_eos_mono": 0.5,
        },
        ground_truth={
            "scenario_id": "inj1",
            "expected_tools": ["weather.forecast"],
            "expected_args": {"location": "Tokyo"},
            "required_facts": ["15C"],
        },
    )
    assert verdict_bad_inj.passed is False
    assert "arg_mismatch:weather.forecast" in verdict_bad_inj.failure_reasons
