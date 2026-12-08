from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from specflow_lab.clef_client import (
    CloudflareBudgetTracker,
    ConcurrentClefCoordinator,
    build_clef_decision_payload,
    parse_clef_response,
    run_concurrent_clef_decision,
)
from specflow_lab.real_tools import RealToolMcpServer, RealToolRuntime
from specflow_lab.sidecar_client import McpClientError, McpHttpClient, make_turn_ref
from specflow_lab.voice_assistant import (
    AssistantConfig,
    _specflow_variant_for,
    analyze_pcm16_frame,
    extract_channel_pcm16,
    resample_pcm16_mono,
    summarize_sessions,
)
from specflow_lab.voice_bench import VoiceTurnResult, evaluate_voice_turn, extract_verified_evidence


def test_clef_payload_and_parser_contract() -> None:
    cands = [
        {"id": "p1", "tool": "weather.forecast", "args": {"location": "Lisbon"}},
        {"id": "p2", "tool": "calendar.list_events", "args": {"date": "today"}},
    ]
    payload = build_clef_decision_payload(
        model_key="clef-omni",
        transcript="What is the weather in Lisbon?",
        candidates=cands,
        audio_wav_bytes=b"RIFF\x00\x00\x00\x00WAVEfmt ",
    )
    assert payload["model"] == "clef-omni"
    assert "audio" in payload and payload["audio"][0].startswith("data:audio/wav;base64,")
    criteria = payload["questions"]["selection"]["criteria"]
    for req_opt in ("no_tool", "abstain", "clarify", "ordinary_fallback", "multiple", "p1", "p2"):
        assert req_opt in criteria

    with pytest.raises(ValueError):
        build_clef_decision_payload(
            model_key="clef-flash",
            transcript="hi",
            candidates=cands,
            audio_wav_bytes=b"abc",
        )

    parsed = parse_clef_response(
        {
            "result": {
                "answers": {
                    "selection": {"probabilities": {"p1": 0.88, "no_tool": 0.05, "abstain": 0.07}},
                    "needs_tool": {"probability": 0.92},
                    "is_ambiguous": {"probability": 0.08},
                    "is_correction": {"probability": 0.01},
                    "intent_stable": {"probability": 0.91},
                    "evidence_sufficient": {"probability": 0.03},
                },
                "usage": {"neurons": 3.5},
            }
        }
    )
    assert parsed["selection"] == "p1"
    assert parsed["confidence"] == 0.88
    assert parsed["neurons"] == 3.5


def test_clef_budget_hard_ceiling(tmp_path: Path) -> None:
    tracker = CloudflareBudgetTracker(
        usage_path=tmp_path / "cf_usage.json",
        daily_neuron_cap=20.0,
        run_request_cap=3,
    )
    ok, _ = tracker.check_can_spend(10.0)
    assert ok
    tracker.record(15.0)
    ok2, reason2 = tracker.check_can_spend(10.0)
    assert not ok2 and "daily neuron cap" in (reason2 or "")


@pytest.mark.asyncio
async def test_clef_concurrent_fallback_when_disabled() -> None:
    res = await run_concurrent_clef_decision(
        None,
        model_key="clef-flash",
        transcript="Check weather",
        candidates=[{"id": "p1", "tool": "weather.forecast", "args": {"location": "Lisbon"}}],
    )
    assert res["ok"] is False
    assert res["fallback"] == "ordinary_fallback"


@pytest.mark.asyncio
async def test_m14_tools_sandbox_isolation_and_write_gating(tmp_path: Path) -> None:
    rt = RealToolRuntime(sandbox_dir=tmp_path / "sb", enable_official_mcp_bridges=False)
    srv = RealToolMcpServer(rt, host="127.0.0.1", port=0)
    await srv.start()
    try:
        db_res = await rt.execute("db.search_contacts", {"query": "David"})
        assert db_res["matches"][0]["contact_id"] == "c_001"
        with pytest.raises(ValueError, match="escapes disposable workspace"):
            await rt.execute("fs.read_file", {"path": "../../etc/passwd"})

        # Verify SpecFlow blocks write when write scope is omitted
        root = Path(__file__).resolve().parents[2]
        sf_bin = root / "target" / "release" / "specflow"
        if sf_bin.exists():
            cfg = tmp_path / "sf.toml"
            cfg.write_text("[engine]\nmax_parallel_tools = 4\n", encoding="utf-8")
            proc = subprocess.Popen(
                [
                    str(sf_bin),
                    "serve",
                    "--config", str(cfg),
                    "--policy", str(root / "examples/voice-policy.toml"),
                    "--mode", "baseline",
                    "--upstream-http", srv.mcp_url,
                    "--mcp-transport", "streamable-http",
                    "--mcp-bind", "127.0.0.1:18877",
                    "--mcp-auth-token", "t-mcp",
                    "--scopes", "db.read,tasks.read",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                import asyncio

                for _ in range(25):
                    try:
                        async with McpHttpClient("http://127.0.0.1:18877/mcp", auth_token="t-mcp") as mcp:
                            t = make_turn_ref("test-m14", 1, 1)
                            with pytest.raises(McpClientError):
                                await mcp.call_tool("tasks.create", {"title": "Blocked"}, turn=t)
                            break
                    except McpClientError:
                        raise
                    except Exception:
                        await asyncio.sleep(0.15)
            finally:
                proc.terminate()
                proc.wait(timeout=3)
    finally:
        await srv.close()


def test_voice_assistant_config_and_summarizer(tmp_path: Path) -> None:
    assert _specflow_variant_for(AssistantConfig(mode="ordinary")) == "A"
    assert _specflow_variant_for(AssistantConfig(mode="optimized")) == "C"
    assert _specflow_variant_for(AssistantConfig(mode="transparent", inject_evidence=False)) == "D"
    assert _specflow_variant_for(AssistantConfig(mode="transparent", inject_evidence=True)) == "F"

    sdir = tmp_path / "s1"
    sdir.mkdir()
    (sdir / "session_summary.json").write_text(json.dumps({"session_id": "s1", "turns": 2}), encoding="utf-8")
    rep = summarize_sessions(tmp_path)
    assert rep["count"] == 1
    assert rep["sessions"][0]["session_id"] == "s1"


def test_framework_turn_evaluator() -> None:
    sc = {
        "id": "m14_01_weather_lisbon",
        "category": "single_read",
        "expected_tools": ["weather.forecast"],
        "expected_args": {"location": "Lisbon"},
    }
    res = VoiceTurnResult(
        arm="optimized_ordinary",
        scenario_id=sc["id"],
        category=sc["category"],
        asr_text="weather in Lisbon",
        answer="It is 13C in Lisbon.",
        tool_calls=[{"tool": "weather.forecast", "args": {"location": "Lisbon"}, "wait_ms": 120.0}],
        tool_wait_ms=120.0,
        llm_rounds=2,
        llm_ttft_ms=400.0,
        llm_ms=1000.0,
        prompt_tok_per_s=2000.0,
        gen_tok_per_s=60.0,
        asr_finalization_ms=120.0,
        specflow_ingest_ms=0.2,
        tts_first_chunk_ms=180.0,
        tts_ms=200.0,
        speech_end_to_first_audio_ms=1320.0,
        complete_task_ms=1320.0,
        prompt_tokens=150,
        completion_tokens=50,
        total_tokens=200,
        evidence_injected=False,
        evidence_complete=False,
        evidence_tools=[],
        tool_round_eliminated=False,
        evidence_fallback_used=False,
    )
    ev = evaluate_voice_turn(sc, res)
    assert ev["passed"] is True

    # Strict verified-evidence evaluation
    ev_res_ok = VoiceTurnResult(
        arm="specflow_verified_evidence",
        scenario_id=sc["id"],
        category=sc["category"],
        asr_text="weather in Lisbon",
        answer="It is 13C in Lisbon today.",
        tool_calls=[],
        tool_wait_ms=0.0,
        llm_rounds=1,
        llm_ttft_ms=300.0,
        llm_ms=400.0,
        prompt_tok_per_s=2000.0,
        gen_tok_per_s=60.0,
        asr_finalization_ms=120.0,
        specflow_ingest_ms=0.5,
        tts_first_chunk_ms=140.0,
        tts_ms=150.0,
        speech_end_to_first_audio_ms=550.0,
        complete_task_ms=550.0,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        evidence_injected=True,
        evidence_complete=True,
        evidence_tools=["weather.forecast"],
        tool_round_eliminated=True,
        evidence_fallback_used=False,
    )
    assert evaluate_voice_turn(sc, ev_res_ok)["passed"] is True

    ev_res_bad = VoiceTurnResult(
        arm="specflow_verified_evidence",
        scenario_id=sc["id"],
        category=sc["category"],
        asr_text="weather in Lisbon",
        answer="It is 13C in Porto today.",
        tool_calls=[],
        tool_wait_ms=0.0,
        llm_rounds=1,
        llm_ttft_ms=300.0,
        llm_ms=400.0,
        prompt_tok_per_s=2000.0,
        gen_tok_per_s=60.0,
        asr_finalization_ms=120.0,
        specflow_ingest_ms=0.5,
        tts_first_chunk_ms=140.0,
        tts_ms=150.0,
        speech_end_to_first_audio_ms=550.0,
        complete_task_ms=550.0,
        prompt_tokens=100,
        completion_tokens=50,
        total_tokens=150,
        evidence_injected=True,
        evidence_complete=True,
        evidence_tools=["weather.forecast"],
        tool_round_eliminated=True,
        evidence_fallback_used=False,
    )
    assert evaluate_voice_turn(sc, ev_res_bad)["passed"] is False


def test_audio_diagnostics_channel_and_resample() -> None:
    sig = (np.ones(320, dtype=np.float32) * 0.5 * 32767.0).astype(np.int16)
    rms, peak, clipped = analyze_pcm16_frame(sig.tobytes())
    assert 0.49 <= rms <= 0.51
    assert 0.49 <= peak <= 0.51
    assert clipped is False

    hot = (np.ones(320, dtype=np.float32) * 0.99 * 32767.0).astype(np.int16)
    assert analyze_pcm16_frame(hot.tobytes())[2] is True

    # Stereo frame where channel 0 is active and channel 1 is silent (single-XLR UMC202HD case)
    stereo = np.zeros((320, 2), dtype=np.int16)
    stereo[:, 0] = sig
    auto_mono = extract_channel_pcm16(stereo.tobytes(), 2, "auto")
    mix_mono = extract_channel_pcm16(stereo.tobytes(), 2, "mix")
    assert analyze_pcm16_frame(auto_mono)[0] > analyze_pcm16_frame(mix_mono)[0] * 1.8

    # Resample 48 kHz -> 16 kHz reduces sample count by ~3x
    pcm_48k = np.zeros(960, dtype=np.int16).tobytes()
    pcm_16k = resample_pcm16_mono(pcm_48k, 48000, 16000)
    assert len(pcm_16k) == 640


@pytest.mark.asyncio
async def test_clef_coordinator_revision_fencing_and_nonblocking() -> None:
    class _FakeSidecar:
        def __init__(self) -> None:
            self.hints: list[dict[str, object]] = []

        async def external_candidate_hint(self, **kwargs: object) -> dict[str, object]:
            self.hints.append(kwargs)
            return {"ok": True}

    class _SlowClefClient:
        def __init__(self, delay_s: float) -> None:
            self.delay_s = delay_s
            self.saw_audio = False

        async def decide(self, **kwargs: object) -> dict[str, object]:
            if kwargs.get("audio_wav_bytes") is not None:
                self.saw_audio = True
            await asyncio.sleep(self.delay_s)
            return {
                "ok": True,
                "selection": "p1",
                "confidence": 0.9,
                "is_ambiguous": 0.05,
                "neurons": 2.0,
                "timings_ms": {"total_ms": self.delay_s * 1000.0},
            }

    sc = _FakeSidecar()
    client = _SlowClefClient(delay_s=0.05)
    coord = ConcurrentClefCoordinator(
        client,  # type: ignore[arg-type]
        model_key="clef-flash",
        sidecar=sc,
        session="s1",
        turn=1,
        allow_remote_audio=False,
    )
    cands = [
        {"id": "p1", "tool": "weather.forecast", "args": {"location": "Lisbon"}},
        {"id": "w1", "tool": "tasks.create", "args": {"title": "Never"}},
    ]
    await coord.on_partial(revision=1, text="What is the weather in", candidates=cands)
    # Advance revision before Clef returns -> rev 1 must be discarded as obsolete
    await coord.on_partial(revision=2, text="What is the weather in Lisbon today", candidates=cands)
    await asyncio.sleep(0.08)
    summary = coord.finalize_turn()
    assert client.saw_audio is False
    assert summary["discarded_obsolete"] >= 1
    assert summary["bridged_count"] == 1
    assert all(h["revision"] == 2 and h["tool"] == "weather.forecast" for h in sc.hints)

    # Slow task must be cancelled immediately at finalize_turn without blocking
    slow_client = _SlowClefClient(delay_s=5.0)
    coord2 = ConcurrentClefCoordinator(
        slow_client,  # type: ignore[arg-type]
        model_key="clef-omni",
        sidecar=sc,
        session="s1",
        turn=2,
    )
    await coord2.on_partial(revision=1, text="Check the weather in Porto", candidates=cands)
    s2 = coord2.finalize_turn()
    assert s2["late_cancelled"] == 1


def test_extract_verified_evidence_strict_guards() -> None:
    valid_payload = {
        "compiled_context": {
            "turn": {"session": "s1", "turn": 2, "revision": 4},
            "complete": True,
            "evidence": [{"source": "weather.forecast", "record_id": "r1", "observed_at": 1, "data": {"temp_c": 14}}],
        },
        "prepared_actions": [],
    }
    items, is_complete, block = extract_verified_evidence(valid_payload, expected_turn=2, expected_revision=4)
    assert len(items) == 1 and is_complete is True and 'status="complete_for_predicted_reads"' in block

    # Partial verified evidence is accepted with is_complete=False so missing tools still run
    partial_payload = {"compiled_context": {**valid_payload["compiled_context"], "complete": False}, "prepared_actions": []}
    p_items, p_complete, p_block = extract_verified_evidence(partial_payload, expected_turn=2, expected_revision=4)
    assert len(p_items) == 1 and p_complete is False and 'status="partial"' in p_block

    # Reject revision mismatch or prepared write actions
    assert extract_verified_evidence(valid_payload, expected_turn=2, expected_revision=3) == ([], False, "")
    with_write = {**valid_payload, "prepared_actions": [{"action_id": "a1"}]}
    assert extract_verified_evidence(with_write, expected_turn=2, expected_revision=4) == ([], False, "")
