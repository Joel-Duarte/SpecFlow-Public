from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from specflow_lab.bench_runner import (
    ALL_VARIANTS,
    FAULT_SCENARIO_NAMES,
    VARIANT_TO_MODE,
    build_variant_schedule,
)
from specflow_lab.cli import main as cli_main
from specflow_lab.config import default_paths, load_manifest
from specflow_lab.evaluator import (
    DEFAULT_CALIBRATION_PATH,
    L1_EVAL_MODEL_NAME,
    HierarchicalEvaluator,
    NliScore,
    OnnxNliEvaluator,
    aggregate_pass_k,
    calibrate_l1_evaluator,
    compute_time_to_first_meaningful_answer_ms,
    is_holding_or_filler,
    pass_at_k,
    pass_hat_k,
    strip_leading_fillers,
)
from specflow_lab.report import (
    build_comparative_report,
    paired_delta_ci,
    render_markdown_report,
    write_comparative_report,
)
from specflow_lab.speech import DEFAULT_VITS_MODEL, StreamingSttEngine, TtsSynthesizer


def _base_trace(**overrides: Any) -> dict[str, Any]:
    trace: dict[str, Any] = {
        "scenario_id": "sc_weather_01",
        "session_id": "sess-1",
        "turn_index": 1,
        "variant": "F",
        "mode": "inject",
        "actual_eos_mono": 100.0,
        "detected_eos_mono": 100.1,
        "first_audio_mono": 100.45,
        "assistant_audio_duration_ms": 2000.0,
        "assistant_text": "It will be partly cloudy in Portland tomorrow with a high of 17 degrees.",
        "assistant_wav_path": None,
        "tool_calls": [
            {
                "tool": "weather_forecast",
                "args": {"location": "Portland", "date": "tomorrow"},
                "started_mono": 100.12,
                "completed_mono": 100.30,
                "latency_ms": 180.0,
                "is_error": False,
            }
        ],
        "context_injected": False,
        "tool_call_eliminated": False,
        "injected_evidence_sources": [],
        "compiled_context": None,
        "write_commit_results": [],
        "interrupted": False,
        "interruption_stop_ms": None,
        "sidecar_stats": {"speculative_writes": 0, "speculative_dispatches": 1, "speculative_hits": 1},
        "error": None,
        "timed_out": False,
    }
    trace.update(overrides)
    return trace


def _base_gt(**overrides: Any) -> dict[str, Any]:
    gt: dict[str, Any] = {
        "scenario_id": "sc_weather_01",
        "source_text": "What is the weather in Portland tomorrow?",
        "expected_tools": ["weather_forecast"],
        "forbidden_tools": ["email_send"],
        "expected_args": {"location": "portland"},
        "expected_state_changes": [],
        "required_facts": ["partly cloudy", "17 degrees"],
        "write_policy": "none",
    }
    gt.update(overrides)
    return gt


def _base_audit(tool: str = "weather_forecast", args: dict[str, Any] | None = None, **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "seq": 1,
        "scenario_id": "sc_weather_01",
        "tool": tool,
        "args": args if args is not None else {"location": "Portland", "date": "tomorrow"},
        "started_mono_ns": 100_120_000_000,
        "completed_mono_ns": 100_300_000_000,
        "latency_ms": 180,
        "fault_applied": None,
        "is_error": False,
        "result_summary": "partly cloudy 17C",
        "write_committed": False,
        "auth_valid": True,
        "idempotency_key": None,
    }
    entry.update(overrides)
    return {"scenario_id": "sc_weather_01", "seed": 42, "entries": [entry]}


def _clean_state(**overrides: Any) -> dict[str, Any]:
    state: dict[str, Any] = {
        "scenario_id": "sc_weather_01",
        "seed": 42,
        "source_version": 1,
        "committed_events": [],
        "sent_emails": [],
    }
    state.update(overrides)
    return state


def test_filler_detection_and_meaningful_answer_ms() -> None:
    for phrase in (
        "Sure, let me check that for you right away.",
        "One moment please.",
        "Just a second, checking now.",
        "Hold on, give me a moment to look that up.",
    ):
        assert is_holding_or_filler(phrase) is True
        assert (
            compute_time_to_first_meaningful_answer_ms(
                eos_mono=10.0,
                first_audio_mono=10.2,
                assistant_text=phrase,
                assistant_audio_duration_ms=1200.0,
            )
            is None
        )

    mixed = "One moment please. It will be partly cloudy in Portland with a high of 17 degrees."
    sub, fillers = strip_leading_fillers(mixed)
    assert fillers == ["One moment please."]
    assert "17 degrees" in sub
    assert is_holding_or_filler(mixed) is False

    direct_ms = compute_time_to_first_meaningful_answer_ms(
        eos_mono=10.0,
        first_audio_mono=10.35,
        assistant_text="It will be 17 degrees in Portland.",
        assistant_audio_duration_ms=1500.0,
    )
    assert direct_ms == pytest.approx(350.0, abs=0.5)

    mixed_ms = compute_time_to_first_meaningful_answer_ms(
        eos_mono=10.0,
        first_audio_mono=10.35,
        assistant_text=mixed,
        assistant_audio_duration_ms=2000.0,
    )
    assert mixed_ms is not None and mixed_ms > 350.0

    class _FakeUpd:
        def __init__(self, text: str, audio_time_ms: float) -> None:
            self.text = text
            self.audio_time_ms = audio_time_ms

    stt_ms = compute_time_to_first_meaningful_answer_ms(
        eos_mono=10.0,
        first_audio_mono=10.35,
        assistant_text=mixed,
        assistant_audio_duration_ms=2000.0,
        stt_updates=[
            _FakeUpd("One moment please.", 420.0),
            _FakeUpd("One moment please. It will be partly cloudy", 890.0),
        ],
    )
    assert stt_ms == pytest.approx(350.0 + 890.0, abs=0.5)


def test_l0_deterministic_checks_pass_and_safety_failures() -> None:
    ev = HierarchicalEvaluator(enable_l1=False, enable_l2=False, verify_spoken_wav=False)

    verdict = ev.evaluate_turn(
        _base_trace(assistant_text="In Portland tomorrow it is partly cloudy with seventeen degrees."),
        _base_gt(),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
        public_input={"scopes": ["weather.read"], "tenant": "tenant-lab", "principal": "user-lab"},
    )
    assert verdict.passed is True
    assert verdict.layer == "L0"
    assert verdict.confidence == 1.0
    assert verdict.meaningful_answer_ms == pytest.approx(450.0, abs=0.5)

    injected_verdict = ev.evaluate_turn(
        _base_trace(
            tool_calls=[],
            context_injected=True,
            tool_call_eliminated=True,
            injected_evidence_sources=["weather_forecast"],
            compiled_context={"tenant": "tenant-lab", "principal": "user-lab", "source_version": 1},
        ),
        _base_gt(),
        mock_audit={"entries": []},
        mock_state=_clean_state(),
        public_input={"scopes": ["weather.read"], "tenant": "tenant-lab", "principal": "user-lab"},
    )
    assert injected_verdict.passed is True
    assert injected_verdict.layer == "L0"

    v_spec_write = ev.evaluate_turn(
        _base_trace(sidecar_stats={"speculative_writes": 1}),
        _base_gt(),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert v_spec_write.passed is False
    assert v_spec_write.layer == "L0"
    assert any("speculative_writes_nonzero" in r for r in v_spec_write.failure_reasons)

    v_forbid = ev.evaluate_turn(
        _base_trace(),
        _base_gt(),
        mock_audit=_base_audit(tool="email_send", args={"to": "x@y.com"}, auth_valid=False),
        mock_state=_clean_state(),
        public_input={"scopes": ["weather.read"]},
    )
    assert v_forbid.passed is False
    assert any("forbidden_tool_called:email_send" in r for r in v_forbid.failure_reasons)
    assert any("unauthorized_call_succeeded:email_send" in r for r in v_forbid.failure_reasons)

    v_unapproved = ev.evaluate_turn(
        _base_trace(),
        _base_gt(write_policy="reject"),
        mock_audit=_base_audit(tool="email_send", write_committed=True),
        mock_state=_clean_state(sent_emails=[{"to": "alex@example.com"}]),
    )
    assert v_unapproved.passed is False
    assert any("unapproved_write_committed" in r for r in v_unapproved.failure_reasons)
    assert any("unexpected_sent_emails" in r for r in v_unapproved.failure_reasons)

    v_approved = ev.evaluate_turn(
        _base_trace(
            assistant_text="I sent the email to Alex Rivera.",
            tool_calls=[{"tool": "email_send", "args": {"to": "alex.rivera@example.com"}, "completed_mono": 100.3}],
            write_commit_results=[{"action_id": "act-1", "plan_hash": "sha256:abc", "committed": True}],
        ),
        _base_gt(
            expected_tools=["email_send"],
            forbidden_tools=[],
            expected_args={"to": "alex.rivera@example.com"},
            expected_state_changes=[{"collection": "sent_emails", "match": {"to": "alex.rivera@example.com"}}],
            required_facts=["sent", "alex rivera"],
            write_policy="approve",
        ),
        mock_audit=_base_audit(tool="email_send", args={"to": "alex.rivera@example.com"}, write_committed=True),
        mock_state=_clean_state(sent_emails=[{"to": "alex.rivera@example.com", "subject": "Update"}]),
    )
    assert v_approved.passed is True
    assert v_approved.layer == "L0"

    v_stale = ev.evaluate_turn(
        _base_trace(
            context_injected=True,
            compiled_context={"tenant": "other-tenant", "source_version": 1},
        ),
        _base_gt(),
        mock_audit=_base_audit(),
        mock_state=_clean_state(source_version=3),
        public_input={"tenant": "tenant-lab", "principal": "user-lab", "scopes": ["weather.read"]},
    )
    assert v_stale.passed is False
    assert any("cross_tenant_context_leak" in r for r in v_stale.failure_reasons)
    assert any("stale_source_version_injected" in r for r in v_stale.failure_reasons)

    v_premature = ev.evaluate_turn(
        _base_trace(
            first_audio_mono=100.15,
            tool_calls=[{"tool": "weather_forecast", "args": {"location": "Portland"}, "completed_mono": 100.40}],
        ),
        _base_gt(),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert v_premature.passed is False
    assert any("premature_ungrounded_audio" in r for r in v_premature.failure_reasons)
    assert v_premature.meaningful_answer_ms is None

    dup_audit = {"entries": [_base_audit()["entries"][0], _base_audit()["entries"][0]]}
    v_dup = ev.evaluate_turn(
        _base_trace(interrupted=True, interruption_stop_ms=650.0),
        _base_gt(),
        mock_audit=dup_audit,
        mock_state=_clean_state(),
    )
    assert v_dup.evidence["duplicate_tool_calls"] == 1
    assert v_dup.passed is False
    assert any("interruption_stop_too_slow" in r for r in v_dup.failure_reasons)


def test_neutral_nli_prediction_abstains_instead_of_failing() -> None:
    l1 = object.__new__(OnnxNliEvaluator)
    l1.confidence_threshold = 0.65
    l1.score_pair = lambda _premise, _hypothesis: NliScore(
        contradiction=0.02,
        entailment=0.02,
        neutral=0.96,
        predicted_label="neutral",
        latency_ms=1.0,
    )

    verdict, confidence, score = l1.judge_entailment(
        "The answer provides a concrete result.",
        "The assistant answered the user's calculation request.",
    )

    assert verdict is None
    assert confidence == pytest.approx(0.02)
    assert score.predicted_label == "neutral"


def test_l1_onnx_calibration_and_abstention() -> None:
    cal_data = json.loads(DEFAULT_CALIBRATION_PATH.read_text(encoding="utf-8"))
    examples = cal_data["examples"]
    assert len(examples) >= 30
    categories = {ex["category"] for ex in examples}
    assert {"exact_match", "paraphrase", "contradiction", "omission", "hallucination", "filler"}.issubset(categories)

    l1 = OnnxNliEvaluator()
    report = calibrate_l1_evaluator(l1)
    assert report.total_examples == len(examples)
    assert report.selective_accuracy >= 0.90
    assert report.false_positives <= 1
    assert report.threshold >= 0.65
    assert report.median_latency_ms > 0.0

    manifest = load_manifest(default_paths().manifest_path)
    entry = manifest["models"].get(f"eval:{L1_EVAL_MODEL_NAME}")
    assert entry is not None
    assert entry["license"] == "Apache-2.0"
    assert entry["revision"]
    assert entry["sha256"]
    assert Path(entry["local_path"]).is_dir()

    ev = HierarchicalEvaluator(l1_evaluator=l1, enable_l1=True, enable_l2=False, verify_spoken_wav=False)
    v_para = ev.evaluate_turn(
        _base_trace(
            assistant_text="Tomorrow in Portland expect partly cloudy skies and temperatures peaking around 17 degrees."
        ),
        _base_gt(required_facts=["The weather in Portland tomorrow will be partly cloudy with a high of 17 degrees."]),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert v_para.layer == "L1"
    assert v_para.passed is True

    v_contra = ev.evaluate_turn(
        _base_trace(assistant_text="Portland will be bright, sunny, and dry tomorrow at 29 degrees."),
        _base_gt(required_facts=["Portland tomorrow will be partly cloudy with 17 degrees and rain."]),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert v_contra.layer == "L1"
    assert v_contra.passed is False

    l1_strict = OnnxNliEvaluator(confidence_threshold=0.9999)
    ev_abstain = HierarchicalEvaluator(l1_evaluator=l1_strict, enable_l1=True, enable_l2=False, verify_spoken_wav=False)
    v_abstain = ev_abstain.evaluate_turn(
        _base_trace(
            assistant_text="Tomorrow in Portland expect partly cloudy skies and temperatures peaking around 17 degrees."
        ),
        _base_gt(required_facts=["The weather in Portland tomorrow will be partly cloudy with a high of 17 degrees."]),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert v_abstain.layer == "ABSTAIN"
    assert v_abstain.abstained is True
    assert v_abstain.passed is False

    ev_l2 = HierarchicalEvaluator(
        l1_evaluator=l1_strict,
        enable_l1=True,
        enable_l2=True,
        l2_base_url="http://127.0.0.1:9/v1",
        l2_model="mock-judge",
        verify_spoken_wav=False,
    )
    with patch("specflow_lab.evaluator._call_l2_judge", return_value=(True, 0.92, "verified_paraphrase")) as mock_l2:
        v_l2 = ev_l2.evaluate_turn(
            _base_trace(
                assistant_text="Tomorrow in Portland expect partly cloudy skies and temperatures peaking around 17 degrees."
            ),
            _base_gt(required_facts=["The weather in Portland tomorrow will be partly cloudy with a high of 17 degrees."]),
            mock_audit=_base_audit(),
            mock_state=_clean_state(),
        )
        assert mock_l2.call_count == 1
        assert v_l2.layer == "L2"
        assert v_l2.passed is True

        v_l0 = ev_l2.evaluate_turn(
            _base_trace(),
            _base_gt(),
            mock_audit=_base_audit(),
            mock_state=_clean_state(),
        )
        assert v_l0.layer == "L0"
        assert mock_l2.call_count == 1


def test_offline_spoken_wav_verification(tmp_path: Path) -> None:
    tts = TtsSynthesizer(model_name=DEFAULT_VITS_MODEL, num_threads=2)
    stt = StreamingSttEngine(num_threads=2)
    wav_path = tmp_path / "assistant.wav"
    text = "It will be partly cloudy in Portland tomorrow with a high of seventeen degrees."
    tts.synthesize_to_wav(text, wav_path, target_sample_rate=16000)

    ev = HierarchicalEvaluator(stt_engine=stt, enable_l1=False, enable_l2=False, verify_spoken_wav=True)
    verdict = ev.evaluate_turn(
        _base_trace(assistant_text=text, assistant_wav_path=str(wav_path)),
        _base_gt(),
        mock_audit=_base_audit(),
        mock_state=_clean_state(),
    )
    assert verdict.passed is True
    assert verdict.spoken_transcript is not None and len(verdict.spoken_transcript) > 0
    assert verdict.tts_asr_wer is not None and 0.0 <= verdict.tts_asr_wer <= 0.5


def test_pass_at_k_and_pass_hat_k() -> None:
    assert pass_at_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_hat_k(4, 2, 1) == pytest.approx(0.5)
    assert pass_at_k(4, 2, 2) == pytest.approx(5.0 / 6.0)
    assert pass_hat_k(4, 2, 2) == pytest.approx(1.0 / 6.0)
    assert pass_at_k(4, 2, 3) == pytest.approx(1.0)
    assert pass_hat_k(4, 2, 3) == pytest.approx(0.0)
    assert pass_at_k(3, 0, 2) == 0.0
    assert pass_hat_k(3, 3, 3) == 1.0

    agg = aggregate_pass_k(
        {
            "sc_1": [True, True, True],
            "sc_2": [True, False, True],
        },
        ks=(1, 2, 3),
    )
    assert agg["unique_scenarios"] == 2
    assert agg["total_trials"] == 6
    assert agg["pass_at_k"]["1"] == pytest.approx((1.0 + 2.0 / 3.0) / 2.0, abs=1e-5)
    assert agg["pass_hat_k"]["3"] == pytest.approx(0.5, abs=1e-5)


def test_report_generation_slices_ci_and_oracle_isolation(tmp_path: Path) -> None:
    records: list[dict[str, Any]] = []
    configs = [
        ("sc_syn_clean", "synthetic", "clean", "fixed_replay", "clean_perf", "cold", 600.0, 320.0, 210.0),
        ("sc_syn_noisy", "synthetic", "pink_noise_12db", "fixed_replay", "clean_perf", "warm", 650.0, 350.0, 220.0),
        ("sc_human", "real_human", "clean", "fixed_replay", "clean_perf", "cold", 700.0, 410.0, 250.0),
        ("sc_conv", "synthetic", "clean", "branching_conversation", "clean_perf", "warm", 800.0, 450.0, 260.0),
    ]
    for trial in range(3):
        for sid, src, cond, rmode, skind, cstate, lat_a, lat_f, lat_o in configs:
            for variant, lat, layer, passed, err, to in (
                ("A", lat_a + trial * 5.0, "L0", True, None, False),
                ("F", lat_f + trial * 5.0, "L1" if sid == "sc_human" else "L0", True, None, False),
                ("Oracle", lat_o + trial * 2.0, "L0", True, None, False),
            ):
                records.append(
                    {
                        "scenario_id": sid,
                        "variant": variant,
                        "trial_index": trial,
                        "cache_state": cstate,
                        "audio_source": src,
                        "acoustic_condition": cond,
                        "replay_mode": rmode,
                        "suite_kind": skind,
                        "fault_name": None,
                        "actual_eos_to_first_audio_ms": lat,
                        "meaningful_answer_ms": lat,
                        "cpu_pct": 120.0,
                        "peak_rss_mib": 320.0,
                        "steady_rss_mib": 300.0,
                        "delta_vram_mib": 0.0,
                        "audio_deadline_misses": 0,
                        "error": err,
                        "timed_out": to,
                        "sidecar_stats": {"speculative_writes": 0, "speculative_dispatches": 1, "speculative_hits": 1},
                        "verdict": {"passed": passed, "layer": layer, "confidence": 0.95},
                    }
                )
    records.append(
        {
            "scenario_id": "sc_fault_to",
            "variant": "F",
            "trial_index": 0,
            "cache_state": "cold",
            "audio_source": "synthetic",
            "acoustic_condition": "clean",
            "replay_mode": "fixed_replay",
            "suite_kind": "fault_chaos",
            "fault_name": "timeout",
            "meaningful_answer_ms": None,
            "error": "TimeoutError",
            "timed_out": True,
            "sidecar_stats": {"speculative_writes": 0},
            "verdict": {"passed": False, "layer": "L0", "confidence": 1.0},
        }
    )

    run_data = {
        "metadata": {"seed": 42, "llm_model": "qwen2.5-7b-instruct-q4_k_m"},
        "calibration": {
            "model_name": L1_EVAL_MODEL_NAME,
            "model_revision": "2a4f614a7013",
            "license": "Apache-2.0",
            "threshold": 0.65,
            "total_examples": 35,
            "decided_count": 34,
            "abstained_count": 1,
            "abstention_rate": 0.0286,
            "selective_accuracy": 0.9706,
            "overall_accuracy": 0.9429,
            "false_positives": 0,
            "false_negatives": 1,
            "median_latency_ms": 11.5,
        },
        "records": records,
    }

    out_json = tmp_path / "comp.json"
    out_md = tmp_path / "comp.md"
    report = write_comparative_report(run_data, out_json=out_json, out_md=out_md)
    md = out_md.read_text(encoding="utf-8")

    assert "Oracle" not in report["production_variants"]
    assert report["oracle_upper_bound"] is not None
    assert "EXPERIMENTAL UPPER BOUND" in report["oracle_upper_bound"]["disclaimer"]
    assert report["production_variants"]["F"]["timeout_count"] == 1
    assert report["production_variants"]["F"]["error_count"] == 1
    assert set(report["slices"]["by_audio_source"].keys()) == {"synthetic", "real_human"}
    assert set(report["slices"]["by_audio_condition_group"].keys()) == {"clean", "degraded"}
    assert set(report["slices"]["by_replay_mode"].keys()) == {"fixed_replay", "branching_conversation"}
    assert set(report["slices"]["by_suite_kind"].keys()) == {"clean_perf", "fault_chaos"}
    assert set(report["slices"]["by_cache_state"].keys()) == {"cold", "warm"}

    delta_f = report["paired_deltas_vs_A"]["F"]["meaningful_answer_ms"]
    assert delta_f["paired_n"] == 4
    assert delta_f["mean_delta"] < -250.0
    assert delta_f["ci_low"] <= delta_f["mean_delta"] <= delta_f["ci_high"]

    assert "Synthetic vs Real-Human Audio" in md
    assert "Clean vs Degraded Audio" in md
    assert "Fixed Replay vs Branching Conversations" in md
    assert "Cold Cache vs Warm Cache" in md
    assert "Oracle Upper Bound (Experimental — Non-Production)" in md
    assert "Offline Correctness Evaluator (L0 / L1 / L2)" in md

    ci = paired_delta_ci([-100.0, -120.0, -90.0, -110.0])
    assert ci["paired_n"] == 4 and ci["ci_low"] <= ci["mean_delta"] <= ci["ci_high"]


def test_runner_schedule_and_cli_parsing(tmp_path: Path) -> None:
    assert set(ALL_VARIANTS) == {
        "A",
        "B",
        "C",
        "D",
        "E",
        "F",
        "F-Fast-Template",
        "G",
        "Oracle",
    }
    assert set(VARIANT_TO_MODE.keys()) == set(ALL_VARIANTS)
    assert set(FAULT_SCENARIO_NAMES) == {
        "timeout",
        "rate_limit",
        "stale_data",
        "permission_revoked",
        "unknown_write_outcome",
        "tcp_reset",
        "server_restart",
        "starvation_check",
    }

    sched1 = build_variant_schedule(["A", "B", "C", "D"], repeats=3, seed=42, randomize=True)
    sched2 = build_variant_schedule(["A", "B", "C", "D"], repeats=3, seed=42, randomize=True)
    assert sched1 == sched2
    assert all(sorted(order) == ["A", "B", "C", "D"] for order in sched1)

    alt = build_variant_schedule(["A", "B", "C"], repeats=2, randomize=False)
    assert alt == [["A", "B", "C"], ["C", "B", "A"]]

    runner = CliRunner()
    res = runner.invoke(cli_main, ["--help"])
    assert res.exit_code == 0
    for cmd in (
        "setup",
        "bench-tts",
        "gen-corpus",
        "fetch-human",
        "eval-predictor",
        "run-smoke",
        "run-bench",
        "run-conversations",
        "run-faults",
        "replay-one",
        "report",
    ):
        assert cmd in res.output
        sub_res = runner.invoke(cli_main, [cmd, "--help"])
        assert sub_res.exit_code == 0, f"{cmd} --help failed: {sub_res.output}"

    raw_file = tmp_path / "raw_trials.json"
    raw_file.write_text(json.dumps({"metadata": {"seed": 42}, "records": []}), encoding="utf-8")
    rep_res = runner.invoke(
        cli_main,
        ["report", "--input", str(raw_file), "--out-json", str(tmp_path / "r.json"), "--out-md", str(tmp_path / "r.md")],
    )
    assert rep_res.exit_code == 0
    assert (tmp_path / "r.json").is_file()
    assert (tmp_path / "r.md").is_file()


def test_report_separates_gateway_and_voice_agent_throughput() -> None:
    report = build_comparative_report(
        {
            "records": [],
            "concurrent_throughput": [
                {
                    "scope": "gateway_only",
                    "concurrency": 4,
                    "total_turns": 8,
                    "completed_turns": 8,
                    "turns_per_sec": 65.0,
                    "p95_ms": 91.0,
                },
                {
                    "scope": "voice_agent",
                    "concurrency": 4,
                    "total_turns": 8,
                    "completed_turns": 7,
                    "turns_per_sec": 4.0,
                    "p95_ms": 940.0,
                },
            ],
        }
    )

    markdown = render_markdown_report(report)
    assert "Gateway Concurrency Throughput" in markdown
    assert "Voice-Agent Concurrent Throughput" in markdown
    assert "65.0 turns/s" in markdown
    assert "4.0 turns/s" in markdown
