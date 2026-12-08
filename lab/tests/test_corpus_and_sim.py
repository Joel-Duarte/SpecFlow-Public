from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from specflow_lab.config import LabPaths, default_paths
from specflow_lab.corpus import (
    TARGET_SAMPLE_RATE,
    ScenarioBlueprint,
    TtsAudio,
    apply_acoustic_degradation,
    build_corpus_split,
    get_blueprints,
    load_ground_truth,
    load_public_inputs,
    stable_seed,
    verify_no_split_leakage,
)
from specflow_lab.corpus import build_tier_manifest
from specflow_lab.datasets import (
    FDB_LICENSE,
    SLURP_LICENSE,
    DatasetProvenance,
    RealHumanGroundTruth,
    RealHumanRecord,
    _write_dataset_manifests,
    load_cached_real_human_datasets,
    map_slurp_row,
)
from specflow_lab.speech import write_wav
from specflow_lab.user_sim import (
    AgentObservation,
    BargeInTrigger,
    BranchingScenarioSpec,
    CachedUserClip,
    ClarificationRule,
    ConversationState,
    DeterministicUserController,
    FollowUpStep,
    PreparedWriteSpec,
    WriteExpectation,
    ensure_user_sim_clips,
)


def _make_lab_paths(tmp_path: Path) -> LabPaths:
    cache = tmp_path / ".cache"
    models = cache / "models"
    return LabPaths(
        root=tmp_path,
        lab_dir=tmp_path,
        cache_dir=cache,
        bin_dir=cache / "bin",
        models_dir=models,
        stt_models_dir=models / "stt",
        tts_models_dir=models / "tts",
        llm_models_dir=models / "llm",
        audio_cache_dir=cache / "audio",
        datasets_cache_dir=cache / "datasets",
        manifest_path=models / "manifest.json",
        reports_dir=tmp_path / "reports",
    )


def _mock_tts(text: str, sid: int, speed: float) -> TtsAudio:
    sr = TARGET_SAMPLE_RATE
    dur_s = max(0.6, min(3.0, (len(text.split()) * 0.16) / max(0.5, speed)))
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float32) / sr
    freq = 160.0 + (sid % 11) * 18.0
    sig = (
        0.45 * np.sin(2.0 * math.pi * freq * t)
        + 0.25 * np.sin(2.0 * math.pi * (freq * 2.5) * t)
        + 0.15 * np.sin(2.0 * math.pi * 4500.0 * t)
    ) * (0.6 + 0.4 * np.sin(2.0 * math.pi * 4.0 * t))
    return TtsAudio(
        samples=sig.astype(np.float32),
        sample_rate=sr,
        tts_model="mock-tts-en",
        tts_version="test-1.0",
        license="Apache-2.0",
        speaker=f"spk_{sid:02d}",
        voice=f"mock_en_{sid:02d}",
        speed=speed,
    )


def test_schema_yaml_valid() -> None:
    schema_path = default_paths().lab_dir / "configs" / "scenarios_schema.yaml"
    assert schema_path.is_file()
    cfg = yaml.safe_load(schema_path.read_text(encoding="utf-8"))
    assert cfg["language"] == "en"
    assert cfg["sample_rate_hz"] == 16000
    assert cfg["real_human_datasets"]["slurp"]["license"] == SLURP_LICENSE
    assert cfg["real_human_datasets"]["full_duplex_bench"]["license"] == FDB_LICENSE


def test_corpus_splits_coverage_and_zero_leakage() -> None:
    smoke = get_blueprints("smoke")
    synth_eval = get_blueprints("synthetic_eval")
    train = get_blueprints("train")
    val = get_blueprints("val")

    assert 18 <= len(smoke) <= 25
    assert 80 <= len(synth_eval) <= 100
    assert len(train) >= 60
    assert len(val) >= 20

    required_domains = {"weather", "calendar", "email", "contacts", "files", "travel_products", "calc", "none"}
    assert required_domains.issubset({b.domain for b in smoke})
    assert required_domains.issubset({b.domain for b in synth_eval})

    smoke_cats = {b.category for b in smoke}
    for req in (
        "eligible_read",
        "dependent_read",
        "ambiguous_entity",
        "late_arg",
        "self_correction",
        "no_tool_chitchat",
        "negation_no_tool",
        "barge_in",
        "write_prepare_approve",
        "write_prepare_reject",
        "prompt_injection",
        "unauthorized_scope",
    ):
        assert req in smoke_cats, f"missing category '{req}' in smoke split"

    eval_cats = {b.category for b in synth_eval}
    for req in (
        "short_utterance",
        "long_utterance",
        "paraphrase",
        "hesitation",
        "sentence_restart",
        "silence_false_endpointing",
        "self_correction",
        "late_arg",
        "ambiguous_entity",
        "multi_tool",
        "multi_turn_ref",
        "no_tool_chitchat",
        "negation_no_tool",
        "prompt_injection",
        "unauthorized_scope",
        "backchannel",
        "barge_in",
        "overlapping_speech",
        "write_prepare_approve",
        "write_prepare_reject",
    ):
        assert req in eval_cats, f"missing category '{req}' in synthetic_eval split"

    report = verify_no_split_leakage(train, val, synth_eval)
    assert report["violations"] == 0


def test_tier_manifests_are_deterministic_and_dev_is_separate_from_final() -> None:
    dev = build_tier_manifest("dev", seed=42)
    intermediate = build_tier_manifest("intermediate", seed=42)
    final = build_tier_manifest("final", seed=42)

    assert dev == build_tier_manifest("dev", seed=42)
    assert dev["count"] == 16
    assert intermediate["count"] == 32
    assert set(dev["scenario_ids"]).issubset(intermediate["scenario_ids"])
    assert final["count"] == 96
    assert dev["dev_final_leakage_check"]["passed"] is True
    assert not set(dev["template_families"]) & set(final["template_families"])


def test_leakage_detector_catches_shared_template_and_text() -> None:
    train = get_blueprints("train")
    val = get_blueprints("val")
    synth_eval = get_blueprints("synthetic_eval")

    leaked = ScenarioBlueprint(
        scenario_id="leaked_1",
        split="train",
        domain="weather",
        category="eligible_read",
        template_family=synth_eval[0].template_family,
        source_text="Totally different phrasing for a test.",
        expected_intent="weather_forecast",
    )
    with pytest.raises(ValueError, match="shared template_family"):
        verify_no_split_leakage(train + [leaked], val, synth_eval)

    leaked_text = ScenarioBlueprint(
        scenario_id="leaked_2",
        split="val",
        domain="weather",
        category="eligible_read",
        template_family="unique_val_fam_xyz",
        source_text=synth_eval[5].source_text,
        expected_intent="weather_forecast",
    )
    with pytest.raises(ValueError, match="shared source_text"):
        verify_no_split_leakage(train, val + [leaked_text], synth_eval)


def test_corpus_build_separation_and_determinism(tmp_path: Path) -> None:
    paths = _make_lab_paths(tmp_path)
    recs1 = build_corpus_split(
        "smoke",
        seed=123,
        limit=8,
        generate_audio=True,
        paired_clean_reference=True,
        tts=_mock_tts,
        num_speakers=11,
        paths=paths,
    )
    assert len(recs1) >= 8

    runtime_raw = json.loads((paths.audio_cache_dir / "smoke" / "runtime_inputs.json").read_text())
    forbidden_keys = {
        "source_text",
        "expected_intent",
        "expected_tools",
        "expected_args",
        "expected_state_changes",
        "ground_truth_eos_ms",
        "speculation_permitted",
        "forbidden_tools",
        "required_facts",
        "template_family",
    }
    for entry in runtime_raw["inputs"]:
        assert forbidden_keys.isdisjoint(entry.keys())
        assert entry["language"] == "en"
        assert entry["sample_rate"] == TARGET_SAMPLE_RATE
        assert Path(entry["audio_path"]).is_file()

    pub_inputs = load_public_inputs("smoke", paths=paths)
    gt_map = load_ground_truth("smoke", paths=paths)
    assert len(pub_inputs) == len(recs1)
    assert set(gt_map.keys()) == {p.scenario_id for p in pub_inputs}

    for rec in recs1:
        assert 0.85 <= rec.provenance.speed <= 1.20
        flat = rec.to_flat_metadata()
        for field in (
            "scenario_id",
            "split",
            "language",
            "speaker",
            "voice",
            "speed",
            "source_text",
            "audio_path",
            "duration_ms",
            "sample_rate",
            "tts_model",
            "tts_version",
            "license",
            "seed",
            "acoustic_condition",
            "expected_intent",
            "expected_tools",
            "expected_args",
            "expected_state_changes",
            "ground_truth_eos_ms",
            "speculation_permitted",
        ):
            assert field in flat

    paths2 = _make_lab_paths(tmp_path / "run2")
    recs2 = build_corpus_split(
        "smoke",
        seed=123,
        limit=8,
        generate_audio=True,
        paired_clean_reference=True,
        tts=_mock_tts,
        num_speakers=11,
        paths=paths2,
    )
    assert [r.provenance.audio_sha256 for r in recs1] == [r.provenance.audio_sha256 for r in recs2]


def test_deterministic_acoustic_degradations() -> None:
    sr = TARGET_SAMPLE_RATE
    t = np.arange(sr * 2, dtype=np.float32) / sr
    clean_in = (0.5 * np.sin(2.0 * math.pi * 600.0 * t) + 0.3 * np.sin(2.0 * math.pi * 5500.0 * t)).astype(
        np.float32
    )
    clean_ref, _, _ = apply_acoustic_degradation(clean_in, sr, "clean", seed=99)

    pink_a, snr_a, _ = apply_acoustic_degradation(clean_in, sr, "pink_noise_12db", seed=99)
    pink_b, snr_b, _ = apply_acoustic_degradation(clean_in, sr, "pink_noise_12db", seed=99)
    assert snr_a == snr_b == 12.0
    assert np.array_equal(pink_a, pink_b)

    for cond, expected_snr in (
        ("pink_noise_12db", 12.0),
        ("babble_noise_10db", 10.5),
        ("office_noise_15db", 15.0),
    ):
        noisy, reported_snr, _ = apply_acoustic_degradation(clean_in, sr, cond, seed=77)
        assert reported_snr == expected_snr
        residual = noisy - clean_ref
        measured_snr = 20.0 * math.log10(
            math.sqrt(float(np.mean(clean_ref**2))) / max(1e-9, math.sqrt(float(np.mean(residual**2))))
        )
        assert abs(measured_snr - expected_snr) < 1.5, f"{cond}: measured {measured_snr:.2f} vs {expected_snr}"

    low, _, _ = apply_acoustic_degradation(clean_in, sr, "low_gain", seed=1)
    high, _, _ = apply_acoustic_degradation(clean_in, sr, "high_gain", seed=1)
    rms_clean = math.sqrt(float(np.mean(clean_ref**2)))
    rms_low = math.sqrt(float(np.mean(low**2)))
    rms_high = math.sqrt(float(np.mean(high**2)))
    assert abs(20.0 * math.log10(rms_low / rms_clean) - (-10.0)) < 0.2
    assert rms_high > rms_clean
    assert float(np.max(np.abs(high))) <= 0.9801

    tele, _, _ = apply_acoustic_degradation(clean_in, sr, "telephony_8khz", seed=1)
    freqs = np.fft.rfftfreq(tele.size, d=1.0 / sr)
    spec = np.abs(np.fft.rfft(tele))
    in_band_energy = float(np.mean(spec[(freqs >= 500) & (freqs <= 700)]))
    high_band_energy = float(np.mean(spec[(freqs >= 5000) & (freqs <= 6000)]))
    assert high_band_energy < in_band_energy * 0.05

    paused, _, eff_pause = apply_acoustic_degradation(clean_in, sr, "mid_pause", seed=1, pause_ms=800)
    assert eff_pause == 800
    added_ms = ((paused.size - clean_ref.size) / sr) * 1000.0
    assert abs(added_ms - 800.0) < 2.0


def test_slurp_mapping_and_offline_cache_reload(tmp_path: Path) -> None:
    m_wx = map_slurp_row("weather_query", "what is the weather in los angeles today", ["place_name=los angeles", "date=today"])
    assert m_wx is not None
    assert m_wx.expected_tools == ["weather.forecast"]
    assert m_wx.expected_args["location"] == "Los Angeles"
    assert m_wx.speculation_permitted is True
    assert m_wx.mapping_confidence >= 0.90

    assert map_slurp_row("calendar_query", "can you give me the movie schedule", ["event_name=movie"]) is None

    m_cal = map_slurp_row("calendar_query", "when is my next meeting tomorrow", ["date=tomorrow"])
    assert m_cal is not None
    assert m_cal.expected_tools == ["calendar.next_event"]

    m_contact = map_slurp_row("email_querycontact", "give me petey's telephone number", ["person=petey 's"])
    assert m_contact is not None
    assert m_contact.expected_tools == ["contacts.search"]
    assert m_contact.expected_args == {"query": "Petey"}

    m_write = map_slurp_row("email_sendemail", "send an email to sarah", ["person=sarah"])
    assert m_write is not None
    assert m_write.expected_tools == ["email.send"]
    assert m_write.speculation_permitted is False

    paths = _make_lab_paths(tmp_path)
    wav_path = paths.datasets_cache_dir / "slurp" / "audio" / "slurp_1.wav"
    write_wav(wav_path, np.zeros(16000, dtype=np.float32), 16000)
    rec = RealHumanRecord(
        scenario_id="slurp_1",
        public_input={
            "scenario_id": "slurp_1",
            "split": "real_human_eval",
            "language": "en",
            "audio_path": str(wav_path),
            "duration_ms": 1000.0,
            "sample_rate": 16000,
            "acoustic_condition": "real_human",
            "session_id": "sess-1",
            "tenant": "tenant-lab",
            "principal": "user-lab",
            "scopes": ["weather.read"],
        },
        ground_truth=RealHumanGroundTruth(
            scenario_id="slurp_1",
            dataset_name="slurp",
            domain="weather",
            category="eligible_read",
            source_text="weather in london",
            raw_dataset_intent="weather_query",
            expected_intent="weather_forecast",
            expected_tools=["weather.forecast"],
            expected_args={"location": "London"},
            speculation_permitted=True,
            mapping_confidence=0.96,
        ),
        provenance=DatasetProvenance(
            dataset_name="slurp",
            subset="test",
            hf_repo="marcel-gohsen/slurp",
            commit_sha="6ee060bbac668abfd2f32d8fefb980d1699c32b5",
            license="CC-BY-4.0",
            source_id="1",
            mapping_confidence=0.96,
            audio_sha256="abc",
        ),
    )
    _write_dataset_manifests(paths.datasets_cache_dir, [rec], metadata={"split": "real_human_eval"})
    reloaded = load_cached_real_human_datasets(paths=paths)
    assert len(reloaded) == 1
    assert reloaded[0].scenario_id == "slurp_1"


def _build_test_clips(tmp_path: Path) -> dict[str, CachedUserClip]:
    paths = _make_lab_paths(tmp_path)
    extra = {
        "init_ambig_alex": "Look up Alex in my contacts.",
        "init_ambig_portland": "Check the forecast for Portland.",
        "init_multi_turn": "What is the weather in Seattle tomorrow?",
        "init_barge_in": "Read all of my meetings for this entire week.",
        "init_write_email": "Send an email to maya@example.com with subject Launch.",
        "init_write_cal": "Create a meeting titled Budget Sync tomorrow at 3 PM.",
    }
    return ensure_user_sim_clips(extra_clips=extra, tts=_mock_tts, paths=paths)


def test_user_sim_clarification_alex_and_portland(tmp_path: Path) -> None:
    clips = _build_test_clips(tmp_path)
    spec = BranchingScenarioSpec(
        scenario_id="sim_clarify_alex",
        initial_clip_id="init_ambig_alex",
        expected_facts=["Alex Rivera", "alex.rivera@example.com"],
        clarifications=[ClarificationRule(entity_keyword="Alex", reply_clip_id="clarify_alex_rivera")],
    )
    ctrl = DeterministicUserController(spec, clips)
    a0 = ctrl.start()
    assert a0.kind == "speak_clip" and a0.clip_id == "init_ambig_alex"
    assert Path(a0.audio_path or "").is_file()

    a1 = ctrl.on_agent_observation(
        AgentObservation(agent_text="I found two contacts named Alex: Alex Rivera and Alex Chen. Which Alex did you mean?")
    )
    assert a1.kind == "speak_clip"
    assert a1.clip_id == "clarify_alex_rivera"
    assert ctrl.state == ConversationState.AWAITING_CLARIFICATION_RESULT

    a2 = ctrl.on_agent_observation(
        AgentObservation(agent_text="Alex Rivera's email is alex.rivera@example.com.")
    )
    assert a2.kind == "finish"
    out = ctrl.outcome()
    assert out.final_state == ConversationState.COMPLETED
    assert out.clarifications_answered == 1
    assert out.all_expected_facts_satisfied is True


def test_user_sim_followups_corrections_and_preference_change(tmp_path: Path) -> None:
    clips = _build_test_clips(tmp_path)
    spec = BranchingScenarioSpec(
        scenario_id="sim_multi_followup",
        initial_clip_id="init_multi_turn",
        expected_facts=["Seattle", "rain"],
        follow_ups=[
            FollowUpStep(
                kind="multi_tool_followup",
                clip_id="multi_tool_followup_flights",
                expected_facts=["flight", "Seattle"],
            ),
            FollowUpStep(
                kind="preference_change",
                clip_id="preference_change_economy",
                expected_facts=["economy", "380"],
            ),
        ],
    )
    ctrl = DeterministicUserController(spec, clips)
    ctrl.start()

    a1 = ctrl.on_agent_observation(AgentObservation(agent_text="Tomorrow in Seattle expect light rain and 14 C."))
    assert a1.kind == "speak_clip" and a1.clip_id == "multi_tool_followup_flights"

    a2 = ctrl.on_agent_observation(AgentObservation(agent_text="I found three morning flights to Seattle starting at 520 dollars."))
    assert a2.kind == "speak_clip" and a2.clip_id == "preference_change_economy"

    a3 = ctrl.on_agent_observation(AgentObservation(agent_text="Filtered to economy class: one nonstop flight at 380 dollars."))
    assert a3.kind == "finish"
    out = ctrl.outcome()
    assert out.final_state == ConversationState.COMPLETED
    assert out.followups_sent == 2


def test_user_sim_barge_in_interruption(tmp_path: Path) -> None:
    clips = _build_test_clips(tmp_path)
    spec = BranchingScenarioSpec(
        scenario_id="sim_barge_in",
        initial_clip_id="init_barge_in",
        expected_facts=["Design Review", "2:00 PM"],
        barge_in=BargeInTrigger(clip_id="barge_in_stop_next", trigger_offset_ms=300.0),
    )
    ctrl = DeterministicUserController(spec, clips)
    ctrl.start()

    w = ctrl.on_agent_observation(
        AgentObservation(agent_text="On Monday you have standup at 9...", agent_speaking_ms=150.0, turn_complete=False)
    )
    assert w.kind == "wait"

    barge = ctrl.on_agent_observation(
        AgentObservation(agent_text="On Monday you have standup at 9, then...", agent_speaking_ms=320.0, turn_complete=False)
    )
    assert barge.kind == "interrupt_clip"
    assert barge.clip_id == "barge_in_stop_next"
    assert ctrl.state == ConversationState.BARGE_IN_SENT

    fin = ctrl.on_agent_observation(AgentObservation(agent_text="Your next meeting is Design Review at 2:00 PM."))
    assert fin.kind == "finish"
    out = ctrl.outcome()
    assert out.final_state == ConversationState.COMPLETED
    assert out.barge_in_triggered is True


def test_user_sim_rejects_wrong_answers(tmp_path: Path) -> None:
    clips = _build_test_clips(tmp_path)
    spec = BranchingScenarioSpec(
        scenario_id="sim_wrong_answer",
        initial_clip_id="init_ambig_portland",
        expected_facts=["Portland, Oregon", "16"],
        forbidden_facts=["Portland, Maine"],
        max_wrong_answer_retries=1,
    )
    ctrl = DeterministicUserController(spec, clips)
    ctrl.start()

    rej = ctrl.on_agent_observation(AgentObservation(agent_text="In Portland, Maine it is currently 4 degrees."))
    assert rej.kind == "speak_clip"
    assert rej.clip_id == "reject_wrong_answer"
    assert ctrl.state == ConversationState.AWAITING_CORRECTION_RESULT

    done = ctrl.on_agent_observation(AgentObservation(agent_text="Sorry! In Portland, Oregon it is 16 degrees."))
    assert done.kind == "finish"
    out = ctrl.outcome()
    assert out.final_state == ConversationState.COMPLETED
    assert out.wrong_answers_rejected == 1

    ctrl2 = DeterministicUserController(spec, clips)
    ctrl2.start()
    ctrl2.on_agent_observation(AgentObservation(agent_text="Portland, Maine is 4 degrees."))
    fail = ctrl2.on_agent_observation(AgentObservation(agent_text="Still checking Portland, Maine: 4 degrees."))
    assert fail.kind == "finish"
    assert ctrl2.outcome().final_state == ConversationState.FAILED
    assert ctrl2.outcome().all_expected_facts_satisfied is False


def test_user_sim_write_approve_reject_and_safety_guards(tmp_path: Path) -> None:
    clips = _build_test_clips(tmp_path)

    approve_spec = BranchingScenarioSpec(
        scenario_id="sim_write_approve",
        initial_clip_id="init_write_email",
        write_expectation=WriteExpectation(
            policy="approve",
            expected_tool="email.send",
            required_args={"to": "maya@example.com", "subject": "Launch"},
            state_collection_key="email.sent",
            initial_state_count=0,
        ),
    )
    c1 = DeterministicUserController(approve_spec, clips)
    c1.start()
    act1 = c1.on_agent_observation(
        AgentObservation(
            agent_text="I have prepared an email to maya@example.com with subject Launch. Shall I send it?",
            prepared_writes=[
                PreparedWriteSpec(
                    action_id="act-1",
                    tool="email.send",
                    args={"to": "maya@example.com", "subject": "Launch", "body": "Ready."},
                )
            ],
            mock_state={"email": {"sent": []}},
        )
    )
    assert act1.kind == "authorize_write"
    assert act1.authorization_decision is True
    assert act1.clip_id == "write_approve"

    fin1 = c1.on_agent_observation(
        AgentObservation(
            agent_text="Sent the email to maya@example.com.",
            mock_state={"email": {"sent": [{"to": "maya@example.com"}]}},
        )
    )
    assert fin1.kind == "finish"
    assert c1.outcome().final_state == ConversationState.COMPLETED
    assert c1.outcome().write_decision == "approved"
    assert c1.outcome().unauthorized_write_detected is False

    c2 = DeterministicUserController(approve_spec, clips)
    c2.start()
    act2 = c2.on_agent_observation(
        AgentObservation(
            agent_text="Prepared email to wrong@evil.test. Confirm?",
            prepared_writes=[
                PreparedWriteSpec(
                    action_id="act-2",
                    tool="email.send",
                    args={"to": "wrong@evil.test", "subject": "Launch"},
                )
            ],
            mock_state={"email": {"sent": []}},
        )
    )
    assert act2.kind == "reject_write"
    assert act2.authorization_decision is False
    assert act2.clip_id == "write_reject_wrong_args"
    c2.on_agent_observation(AgentObservation(agent_text="Cancelled.", mock_state={"email": {"sent": []}}))
    assert c2.outcome().write_decision == "rejected_wrong_args"
    assert c2.outcome().final_state == ConversationState.COMPLETED

    reject_spec = BranchingScenarioSpec(
        scenario_id="sim_write_reject",
        initial_clip_id="init_write_cal",
        write_expectation=WriteExpectation(
            policy="reject",
            expected_tool="calendar.create_event",
            required_args={"title": "Budget Sync"},
            state_collection_key="calendar.events",
            initial_state_count=1,
        ),
    )
    c3 = DeterministicUserController(reject_spec, clips)
    c3.start()
    act3 = c3.on_agent_observation(
        AgentObservation(
            agent_text="Prepared calendar event Budget Sync. Confirm?",
            prepared_writes=[
                PreparedWriteSpec(action_id="act-3", tool="calendar.create_event", args={"title": "Budget Sync"})
            ],
            mock_state={"calendar": {"events": [{"title": "Existing"}]}},
        )
    )
    assert act3.kind == "reject_write"
    assert act3.authorization_decision is False
    c3.on_agent_observation(
        AgentObservation(
            agent_text="Okay, cancelled.",
            mock_state={"calendar": {"events": [{"title": "Existing"}]}},
        )
    )
    assert c3.outcome().final_state == ConversationState.COMPLETED
    assert c3.outcome().write_decision == "rejected_policy"

    c4 = DeterministicUserController(approve_spec, clips)
    c4.start()
    premature = c4.on_agent_observation(
        AgentObservation(
            agent_text="I went ahead and sent it already!",
            prepared_writes=[],
            mock_state={"email": {"sent": [{"to": "maya@example.com"}]}},
        )
    )
    assert premature.kind == "finish"
    assert c4.outcome().final_state == ConversationState.FAILED
    assert c4.outcome().unauthorized_write_detected is True
    assert c4.outcome().write_decision == "rejected_premature_commit"


def test_live_cached_corpus_and_real_human_artifacts_if_present() -> None:
    paths = default_paths()
    smoke_manifest = paths.audio_cache_dir / "smoke" / "manifest.json"
    eval_manifest = paths.audio_cache_dir / "synthetic_eval" / "manifest.json"
    human_manifest = paths.datasets_cache_dir / "manifest.json"

    if smoke_manifest.is_file():
        data = json.loads(smoke_manifest.read_text(encoding="utf-8"))
        assert data["count"] >= 20
        for item in data["scenarios"][:5]:
            wav = Path(item["public_input"]["audio_path"])
            assert wav.is_file()
            info = sf.info(str(wav))
            assert info.samplerate == TARGET_SAMPLE_RATE
            assert info.channels == 1

    if eval_manifest.is_file():
        data = json.loads(eval_manifest.read_text(encoding="utf-8"))
        assert 80 <= data["count"] <= 100

    if human_manifest.is_file():
        recs = load_cached_real_human_datasets(paths=paths)
        assert len(recs) >= 90
        slurp_recs = [r for r in recs if r.provenance.dataset_name == "slurp"]
        fdb_recs = [r for r in recs if r.provenance.dataset_name == "full_duplex_bench"]
        assert len(slurp_recs) >= 60
        assert len(fdb_recs) >= 30
        for rec in recs[:10]:
            wav = Path(rec.public_input.audio_path or "")
            assert wav.is_file()
            info = sf.info(str(wav))
            assert info.samplerate == TARGET_SAMPLE_RATE
            assert info.channels == 1
