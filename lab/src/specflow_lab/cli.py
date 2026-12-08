from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path
from typing import Any

import click

from specflow_lab.bench_runner import (
    ALL_VARIANTS,
    DEFAULT_PROD_VARIANTS,
    FAULT_SCENARIO_NAMES,
    BenchConfig,
    ComparativeSuiteRunner,
    MockServerProcess,
    SpecflowServeProcess,
    VARIANT_TO_MODE,
    load_scenarios_for_split,
    resolve_specflow_bin,
)
from specflow_lab.bench_tts import run_benchmark as run_tts_benchmark
from specflow_lab.bench_stt import run_stt_benchmark, write_stt_benchmark
from specflow_lab.config import default_paths
from specflow_lab.corpus import (
    ALL_SCOPES,
    PublicScenarioInput,
    build_all_synthetic_splits,
    build_corpus_split,
)
from specflow_lab.datasets import fetch_real_human_datasets
from specflow_lab.evaluator import (
    HierarchicalEvaluator,
    calibrate_l1_evaluator,
    ensure_l1_eval_model,
)
from specflow_lab.llm_manager import (
    LlamaServerManager,
    ensure_gguf_model,
    ensure_llama_server_binary,
    select_llm_model,
)
from specflow_lab.report import write_comparative_report
from specflow_lab.sidecar_client import MockAdminClient
from specflow_lab.speech import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_STT_MODEL,
    DEFAULT_VITS_MODEL,
    ensure_stt_model,
    ensure_tts_model,
)
from specflow_lab.user_sim import (
    BargeInTrigger,
    BranchingScenarioSpec,
    ClarificationRule,
    FollowUpStep,
    WriteExpectation,
    ensure_user_sim_clips,
)


def _parse_variants(raw: str) -> list[str]:
    items = [v.strip() for v in raw.split(",") if v.strip()]
    invalid = [v for v in items if v not in VARIANT_TO_MODE]
    if invalid:
        raise click.BadParameter(
            f"unknown variant(s): {invalid}; valid: {list(ALL_VARIANTS)}"
        )
    return items


def _default_branching_specs() -> tuple[list[BranchingScenarioSpec], dict[str, str]]:
    extra_clips = {
        "init_clarify_alex": "What is Alex's email address?",
        "init_weather_followup": "What is the weather in Seattle tomorrow?",
        "init_write_approve": "Send an email to Alex Rivera saying the review is moved to 4 PM.",
        "init_write_reject": "Schedule a calendar meeting with Jordan tomorrow at 2 PM.",
        "init_barge_in": "Give me a detailed overview of all my emails and notes from this week.",
    }
    specs = [
        BranchingScenarioSpec(
            scenario_id="conv_clarify_alex",
            initial_clip_id="init_clarify_alex",
            expected_facts=["alex.rivera"],
            clarifications=[ClarificationRule(entity_keyword="alex", reply_clip_id="clarify_alex_rivera")],
        ),
        BranchingScenarioSpec(
            scenario_id="conv_weather_flights_followup",
            initial_clip_id="init_weather_followup",
            expected_facts=["seattle"],
            follow_ups=[
                FollowUpStep(
                    kind="multi_tool_followup",
                    clip_id="multi_tool_followup_flights",
                    expected_facts=["flight"],
                )
            ],
        ),
        BranchingScenarioSpec(
            scenario_id="conv_write_approve",
            initial_clip_id="init_write_approve",
            write_expectation=WriteExpectation(
                policy="approve",
                expected_tool="email.send",
                required_args={"to": "alex"},
                state_collection_key="sent_emails",
            ),
        ),
        BranchingScenarioSpec(
            scenario_id="conv_write_reject",
            initial_clip_id="init_write_reject",
            write_expectation=WriteExpectation(
                policy="reject",
                expected_tool="calendar.create_event",
                state_collection_key="committed_events",
            ),
        ),
        BranchingScenarioSpec(
            scenario_id="conv_barge_in_calendar",
            initial_clip_id="init_barge_in",
            barge_in=BargeInTrigger(clip_id="barge_in_stop_next", trigger_offset_ms=350.0),
        ),
    ]
    return specs, extra_clips


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
def main() -> None:
    """SpecFlow real-time voice-agent evaluation lab CLI."""


@main.command("setup")
@click.option("--with-llm/--no-llm", default=True, show_default=True, help="Also provision llama-server + GGUF model.")
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True)
@click.option("--model-preset", default=None, help="Optional explicit GGUF model preset.")
@click.option("--calibrate/--no-calibrate", default=True, show_default=True, help="Run L1 ONNX evaluator calibration.")
def cmd_setup(with_llm: bool, device: str, model_preset: str | None, calibrate: bool) -> None:
    """Download and verify cached STT, TTS, L1 ONNX evaluator, and optional local LLM assets."""
    paths = default_paths()
    paths.ensure_dirs()
    stt_spec, stt_dir = ensure_stt_model(DEFAULT_STT_MODEL, paths=paths)
    vits_spec, vits_dir = ensure_tts_model(DEFAULT_VITS_MODEL, paths=paths)
    kokoro_spec, kokoro_dir = ensure_tts_model(DEFAULT_KOKORO_MODEL, paths=paths)
    l1_dir = ensure_l1_eval_model(paths=paths)

    summary: dict[str, Any] = {
        "stt": {"model": stt_spec.name, "path": str(stt_dir)},
        "tts_live": {"model": vits_spec.name, "path": str(vits_dir)},
        "tts_corpus": {"model": kokoro_spec.name, "path": str(kokoro_dir)},
        "eval_l1": {"path": str(l1_dir)},
    }
    if calibrate:
        cal = calibrate_l1_evaluator(paths=paths)
        summary["eval_l1_calibration"] = cal.to_dict()

    if with_llm:
        selection = select_llm_model(device=device, model_preset=model_preset)  # type: ignore[arg-type]
        gguf = ensure_gguf_model(selection.spec, paths=paths)
        llama_bin, is_cuda = ensure_llama_server_binary(prefer_cuda=selection.use_gpu, paths=paths)
        summary["llm"] = {
            "preset": selection.spec.preset,
            "use_gpu": selection.use_gpu and is_cuda,
            "reason": selection.reason,
            "binary": str(llama_bin),
            "gguf": str(gguf),
        }

    click.echo(json.dumps(summary, indent=2))


@main.command("bench-tts")
@click.option(
    "--models",
    default=f"{DEFAULT_VITS_MODEL},vits-piper-en_US-lessac-medium,{DEFAULT_KOKORO_MODEL}",
    show_default=True,
    help="Comma-separated CPU TTS models to benchmark.",
)
@click.option("--threads", default=4, show_default=True, type=int)
@click.option("--repeats", default=3, show_default=True, type=int)
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
def cmd_bench_tts(
    models: str,
    threads: int,
    repeats: int,
    out_json: Path | None,
    out_md: Path | None,
) -> None:
    """Benchmark local CPU TTS models (VITS vs Kokoro-82M) in isolated subprocesses."""
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    report = run_tts_benchmark(
        model_list,
        num_threads=threads,
        repeats=repeats,
        out_json=out_json,
        out_md=out_md,
    )
    click.echo(report["recommendation"]["summary"])


@main.command("bench-stt")
@click.option("--threads", default=2, show_default=True, type=int)
@click.option("--repeats", default=5, show_default=True, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
def cmd_bench_stt(threads: int, repeats: int, seed: int, out_json: Path | None) -> None:
    """Compare CPU streaming Zipformer and quantized Moonshine on cached speech clips."""
    target = out_json or (default_paths().reports_dir / "stt-cpu-bench.json")
    if not target.is_absolute():
        target = (default_paths().root / target).resolve()
    report = run_stt_benchmark(repeats=repeats, threads=threads, seed=seed)
    write_stt_benchmark(report, target)
    click.echo(json.dumps({"out_json": str(target), "summary": report["summary"]}, indent=2))


@main.command("gen-corpus")
@click.option(
    "--split",
    type=click.Choice(["all", "smoke", "dev", "synthetic_eval", "train", "val"]),
    default="all",
    show_default=True,
)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--limit", default=None, type=int, help="Limit the selected split after deterministic sampling.")
@click.option("--force/--no-force", default=False, show_default=True)
@click.option("--paired-clean/--no-paired-clean", default=False, show_default=True)
def cmd_gen_corpus(split: str, seed: int, limit: int | None, force: bool, paired_clean: bool) -> None:
    """Generate cached synthetic English audio corpus splits and user-sim clips."""
    paths = default_paths()
    if split == "all":
        res = build_all_synthetic_splits(
            seed=seed,
            paths=paths,
            paired_clean_reference=paired_clean,
            force_regenerate=force,
        )
        counts = {k: len(v) for k, v in res.items()}
    else:
        gen_audio = split in ("smoke", "dev", "synthetic_eval")
        recs = build_corpus_split(
            split,  # type: ignore[arg-type]
            seed=seed,
            limit=limit,
            generate_audio=gen_audio,
            paired_clean_reference=paired_clean,
            paths=paths,
            force_regenerate=force,
        )
        counts = {split: len(recs)}
    clips = ensure_user_sim_clips(seed=seed, paths=paths, force_regenerate=force)
    counts["user_sim_clips"] = len(clips)
    click.echo(json.dumps({"seed": seed, "counts": counts}, indent=2))


@main.command("gen-manifest")
@click.option(
    "--tier",
    type=click.Choice(["smoke", "dev", "intermediate", "final"]),
    required=True,
)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--out", default=None, type=click.Path(path_type=Path))
def cmd_gen_manifest(tier: str, seed: int, out: Path | None) -> None:
    """Write a deterministic tier manifest; the final tier cannot be overwritten."""
    from specflow_lab.manifests import write_tier_manifest

    path = write_tier_manifest(tier, seed=seed, output=out)  # type: ignore[arg-type]
    click.echo(str(path))


@main.command("fetch-human")
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--force/--no-force", default=False, show_default=True)
def cmd_fetch_human(seed: int, force: bool) -> None:
    """Fetch and cache real-human English datasets (SLURP + Full-Duplex-Bench MIT subsets)."""
    records = fetch_real_human_datasets(seed=seed, force_refresh=force)
    by_ds: dict[str, int] = {}
    for rec in records:
        ds = rec.ground_truth.dataset_name
        by_ds[ds] = by_ds.get(ds, 0) + 1
    click.echo(json.dumps({"total": len(records), "by_dataset": by_ds}, indent=2))


@main.command("eval-predictor")
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--epochs", default=40, show_default=True, type=int)
@click.option("--threshold", default=0.45, show_default=True, type=float)
@click.option("--dataset", default=None, type=click.Path(path_type=Path))
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
def cmd_eval_predictor(
    seed: int,
    epochs: int,
    threshold: float,
    dataset: Path | None,
    out_json: Path | None,
    out_md: Path | None,
    specflow_bin: Path | None,
) -> None:
    """Run Rust `specflow eval-predictor` benchmark and emit JSON + Markdown reports."""
    binary = resolve_specflow_bin(specflow_bin)
    cmd = [
        str(binary),
        "eval-predictor",
        "--seed",
        str(seed),
        "--epochs",
        str(epochs),
        "--threshold",
        str(threshold),
    ]
    if dataset is not None:
        cmd.extend(["--dataset", str(dataset)])
    if out_json is not None:
        cmd.extend(["--out-json", str(out_json)])
    if out_md is not None:
        cmd.extend(["--out-md", str(out_md)])
    proc = subprocess.run(cmd, check=False)
    raise SystemExit(proc.returncode)


@main.command("run-smoke")
@click.option("--variants", default="A,D,F", show_default=True, help="Comma-separated variants (A..G,Oracle).")
@click.option("--max-scenarios", default=6, show_default=True, type=int)
@click.option("--latency-profile", default="fast", show_default=True)
@click.option("--fixed-latency-ms", default=None, type=int)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--llm-url", default=None, help="Optional external OpenAI-compatible LLM URL.")
@click.option("--llm-model", default=None)
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True)
@click.option("--accelerated-sim/--realtime", default=False, show_default=True)
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
def cmd_run_smoke(
    variants: str,
    max_scenarios: int,
    latency_profile: str,
    fixed_latency_ms: int | None,
    seed: int,
    llm_url: str | None,
    llm_model: str | None,
    device: str,
    accelerated_sim: bool,
    specflow_bin: Path | None,
    out_json: Path | None,
    out_md: Path | None,
) -> None:
    """Run a fast end-to-end comparative smoke test on the smoke audio split."""
    cfg = BenchConfig(
        variants=_parse_variants(variants),
        split="smoke",
        repeats=1,
        seed=seed,
        latency_profile=latency_profile,
        fixed_latency_ms=fixed_latency_ms,
        separate_cold_warm=False,
        max_scenarios=max_scenarios,
        accelerated_sim=accelerated_sim,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_device=device,  # type: ignore[arg-type]
        specflow_bin=specflow_bin,
    )
    runner = ComparativeSuiteRunner(cfg)
    result = asyncio.run(runner.run_comparative_suite(out_json=out_json, out_md=out_md))
    click.echo(json.dumps({"run_dir": result["run_dir"], "counts": result["report"]["counts"]}, indent=2))


@main.command("run-bench")
@click.option(
    "--split",
    type=click.Choice(["smoke", "dev", "synthetic_eval", "real_human_eval"]),
    default="synthetic_eval",
    show_default=True,
)
@click.option(
    "--variants",
    default=",".join(DEFAULT_PROD_VARIANTS),
    show_default=True,
    help="Comma-separated variants (A,B,C,D,E,F,G,Oracle).",
)
@click.option("--repeats", default=2, show_default=True, type=int)
@click.option("--max-scenarios", default=None, type=int)
@click.option("--latency-profile", default="normal", show_default=True)
@click.option("--fixed-latency-ms", default=None, type=int)
@click.option("--cold-warm/--cold-only", default=True, show_default=True)
@click.option("--randomize-order/--no-randomize-order", default=True, show_default=True)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--llm-url", default=None)
@click.option("--llm-model", default=None)
@click.option("--llm-preset", default=None, help="Managed llama.cpp model preset.")
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True)
@click.option("--spec-type", default=None, help="llama.cpp speculative decoding type.")
@click.option("--draft-model", default=None, type=click.Path(path_type=Path))
@click.option("--flash-attn/--no-flash-attn", default=True, show_default=True)
@click.option("--cache-prompt/--no-cache-prompt", default=True, show_default=True)
@click.option("--compact-tool-schemas/--full-tool-schemas", default=True, show_default=True)
@click.option("--dynamic-tool-subset/--all-tools", default=True, show_default=True)
@click.option("--clause-chunked-tts/--sentence-tts", default=False, show_default=True)
@click.option("--eos-refiner-model", default=None, help="Optional Moonshine v2 model for final transcript refinement.")
@click.option("--transcript-oracle/--asr", default=False, show_default=True, help="Use the reference transcript at EOS for an upper-bound ablation.")
@click.option("--enable-l2/--no-l2", default=False, show_default=True, help="Enable offline L2 LLM judge on abstain.")
@click.option("--concurrent", default=0, show_default=True, type=int, help="If >0, also run concurrent throughput test.")
@click.option("--accelerated-sim/--realtime", default=False, show_default=True)
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
@click.option("--l1-weights", default=None, type=click.Path(path_type=Path))
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
def cmd_run_bench(
    split: str,
    variants: str,
    repeats: int,
    max_scenarios: int | None,
    latency_profile: str,
    fixed_latency_ms: int | None,
    cold_warm: bool,
    randomize_order: bool,
    seed: int,
    llm_url: str | None,
    llm_model: str | None,
    llm_preset: str | None,
    device: str,
    spec_type: str | None,
    draft_model: Path | None,
    flash_attn: bool,
    cache_prompt: bool,
    compact_tool_schemas: bool,
    dynamic_tool_subset: bool,
    clause_chunked_tts: bool,
    eos_refiner_model: str | None,
    transcript_oracle: bool,
    enable_l2: bool,
    concurrent: int,
    accelerated_sim: bool,
    specflow_bin: Path | None,
    l1_weights: Path | None,
    out_json: Path | None,
    out_md: Path | None,
) -> None:
    """Run the full unattended comparative voice-agent benchmark suite."""
    out_json = (default_paths().root / out_json).resolve() if out_json and not out_json.is_absolute() else out_json
    out_md = (default_paths().root / out_md).resolve() if out_md and not out_md.is_absolute() else out_md
    cfg = BenchConfig(
        variants=_parse_variants(variants),
        split=split,  # type: ignore[arg-type]
        repeats=repeats,
        seed=seed,
        latency_profile=latency_profile,
        fixed_latency_ms=fixed_latency_ms,
        separate_cold_warm=cold_warm,
        randomize_variant_order=randomize_order,
        max_scenarios=max_scenarios,
        accelerated_sim=accelerated_sim,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_model_preset=llm_preset,
        llm_device=device,  # type: ignore[arg-type]
        llm_spec_type=spec_type,
        llm_draft_model_path=draft_model,
        llm_flash_attn=flash_attn,
        cache_prompt=cache_prompt,
        compact_tool_schemas=compact_tool_schemas,
        dynamic_tool_subset=dynamic_tool_subset,
        clause_chunked_tts=clause_chunked_tts,
        eos_refiner_model=eos_refiner_model,
        transcript_oracle=transcript_oracle,
        enable_l2_eval=enable_l2,
        specflow_bin=specflow_bin,
        l1_weights_path=l1_weights,
    )
    runner = ComparativeSuiteRunner(cfg)

    async def _run() -> dict[str, Any]:
        res = await runner.run_comparative_suite(out_json=out_json, out_md=out_md)
        if concurrent > 0:
            conc_var = "F" if "F" in cfg.variants else cfg.variants[-1]
            gateway = await runner.run_concurrent_throughput(
                concurrency=concurrent, variant=conc_var
            )
            voice_agent = await runner.run_concurrent_voice_agent_throughput(
                concurrency=concurrent, variant=conc_var
            )
            run_data = json.loads(Path(res["raw_path"]).read_text(encoding="utf-8"))
            run_data["concurrent_throughput"] = [gateway, voice_agent]
            Path(res["raw_path"]).write_text(
                json.dumps(run_data, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            res["report"] = write_comparative_report(
                run_data,
                out_json=out_json or (Path(res["run_dir"]) / "report.json"),
                out_md=out_md or (Path(res["run_dir"]) / "report.md"),
            )
        return res

    result = asyncio.run(_run())
    click.echo(json.dumps({"run_dir": result["run_dir"], "counts": result["report"]["counts"]}, indent=2))


@main.command("run-conversations")
@click.option("--variants", default="A,F,G", show_default=True)
@click.option("--specs-json", default=None, type=click.Path(path_type=Path), help="Optional JSON list of BranchingScenarioSpec.")
@click.option("--latency-profile", default="fast", show_default=True)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--llm-url", default=None)
@click.option("--llm-model", default=None)
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True)
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
def cmd_run_conversations(
    variants: str,
    specs_json: Path | None,
    latency_profile: str,
    seed: int,
    llm_url: str | None,
    llm_model: str | None,
    device: str,
    specflow_bin: Path | None,
    out_json: Path | None,
    out_md: Path | None,
) -> None:
    """Run deterministic branching multi-turn voice conversations."""
    if specs_json is not None:
        raw = json.loads(specs_json.read_text(encoding="utf-8"))
        specs = [BranchingScenarioSpec.model_validate(item) for item in raw]
    else:
        specs, extra_clips = _default_branching_specs()
        ensure_user_sim_clips(extra_clips=extra_clips, seed=seed)

    cfg = BenchConfig(
        variants=_parse_variants(variants),
        seed=seed,
        latency_profile=latency_profile,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_device=device,  # type: ignore[arg-type]
        specflow_bin=specflow_bin,
    )
    runner = ComparativeSuiteRunner(cfg)
    result = asyncio.run(runner.run_branching_conversations(specs, out_json=out_json, out_md=out_md))
    click.echo(json.dumps({"run_dir": result["run_dir"], "counts": result["report"]["counts"]}, indent=2))


@main.command("run-faults")
@click.option(
    "--faults",
    default=",".join(FAULT_SCENARIO_NAMES),
    show_default=True,
    help="Comma-separated fault/chaos scenarios.",
)
@click.option("--variant", default="F", show_default=True, type=click.Choice(list(ALL_VARIANTS)))
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
def cmd_run_faults(
    faults: str,
    variant: str,
    seed: int,
    specflow_bin: Path | None,
    out_json: Path | None,
    out_md: Path | None,
) -> None:
    """Run targeted fault and chaos engineering suites against mock-server + fault proxy."""
    selected = [f.strip() for f in faults.split(",") if f.strip()]
    invalid = [f for f in selected if f not in FAULT_SCENARIO_NAMES]
    if invalid:
        raise click.BadParameter(f"unknown fault(s): {invalid}; valid: {list(FAULT_SCENARIO_NAMES)}")

    cfg = BenchConfig(variants=[variant], seed=seed, specflow_bin=specflow_bin)
    runner = ComparativeSuiteRunner(cfg)
    result = asyncio.run(
        runner.run_fault_suites(faults=selected, variant=variant, out_json=out_json, out_md=out_md)
    )
    click.echo(json.dumps(result["fault_suites"], indent=2))


@main.command("replay-one")
@click.option("--wav", default=None, type=click.Path(exists=True, path_type=Path), help="Path to 16 kHz WAV file.")
@click.option("--scenario-id", default=None, help="Scenario ID from --split cache.")
@click.option("--split", type=click.Choice(["smoke", "synthetic_eval", "real_human_eval"]), default="smoke", show_default=True)
@click.option("--variant", default="F", show_default=True, type=click.Choice(list(ALL_VARIANTS)))
@click.option("--latency-profile", default="fast", show_default=True)
@click.option("--seed", default=42, show_default=True, type=int)
@click.option("--llm-url", default=None)
@click.option("--llm-model", default=None)
@click.option("--device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto", show_default=True)
@click.option("--accelerated-sim/--realtime", default=False, show_default=True)
@click.option("--specflow-bin", default=None, type=click.Path(path_type=Path))
def cmd_replay_one(
    wav: Path | None,
    scenario_id: str | None,
    split: str,
    variant: str,
    latency_profile: str,
    seed: int,
    llm_url: str | None,
    llm_model: str | None,
    device: str,
    accelerated_sim: bool,
    specflow_bin: Path | None,
) -> None:
    """Replay one WAV or cached scenario through the live Pipecat + SpecFlow stack and evaluate offline."""
    if wav is None and scenario_id is None:
        raise click.UsageError("pass either --wav <PATH> or --scenario-id <ID>")

    cfg = BenchConfig(
        variants=[variant],
        split=split,  # type: ignore[arg-type]
        seed=seed,
        latency_profile=latency_profile,
        accelerated_sim=accelerated_sim,
        llm_url=llm_url,
        llm_model=llm_model,
        llm_device=device,  # type: ignore[arg-type]
        specflow_bin=specflow_bin,
    )
    runner = ComparativeSuiteRunner(cfg)

    async def _run() -> dict[str, Any]:
        from specflow_lab.replay import RealtimeAudioReplayHarness

        binary = resolve_specflow_bin(specflow_bin)
        stt, tts = runner._ensure_speech_engines()

        pub: PublicScenarioInput
        gt: Any
        audio_source = "synthetic"
        if scenario_id is not None:
            items = load_scenarios_for_split(split, paths=runner.paths)  # type: ignore[arg-type]
            match = next((x for x in items if x[0].scenario_id == scenario_id), None)
            if match is None:
                raise click.BadParameter(f"scenario_id '{scenario_id}' not found in split '{split}'")
            pub, gt, audio_source = match
        else:
            assert wav is not None
            pub = PublicScenarioInput(
                scenario_id=wav.stem,
                split="adhoc",
                audio_path=str(wav.resolve()),
                session_id=f"sess-adhoc-{wav.stem}",
                tenant="tenant-lab",
                principal="user-lab",
                scopes=list(ALL_SCOPES),
            )
            gt = {"scenario_id": wav.stem, "source_text": "", "expected_tools": [], "required_facts": []}

        llm_mgr = LlamaServerManager(
            llm_url=llm_url,
            external_model_id=llm_model,
            device=device,  # type: ignore[arg-type]
            seed=seed,
            paths=runner.paths,
        )
        mock_srv = MockServerProcess(
            specflow_bin=binary,
            seed=seed,
            latency_profile=latency_profile,
            log_dir=runner.logs_dir,
        )
        serve_proc: SpecflowServeProcess | None = None
        endpoint = llm_mgr.start()
        try:
            mock_srv.start()
            evaluator = runner._ensure_evaluator(endpoint)
            if variant != "A":
                serve_proc = SpecflowServeProcess(
                    specflow_bin=binary,
                    variant=variant,
                    upstream_http_url=mock_srv.mcp_url,
                    log_dir=runner.logs_dir,
                )
                await serve_proc.start()
            agent = runner._build_agent(
                variant=variant,
                llm_endpoint=endpoint,
                mcp_url=serve_proc.mcp_url if serve_proc is not None else mock_srv.mcp_url,
                mcp_auth_token=serve_proc.mcp_auth_token if serve_proc is not None else None,
                serve_proc=serve_proc,
                stt=stt,
                tts=tts,
            )
            harness = RealtimeAudioReplayHarness()
            async with MockAdminClient(mock_srv.admin_base_url) as mock_admin:
                return await runner._execute_single_scenario(
                    harness=harness,
                    agent=agent,
                    variant=variant,
                    pub=pub,
                    gt=gt,
                    audio_source=audio_source,
                    trial_index=0,
                    cache_state="cold",
                    mock_admin=mock_admin,
                    serve_proc=serve_proc,
                    evaluator=evaluator,
                )
        finally:
            if serve_proc is not None:
                serve_proc.stop()
            mock_srv.stop()
            llm_mgr.stop()

    rec = asyncio.run(_run())
    click.echo(json.dumps(rec, indent=2, default=str))


@main.command("report")
@click.option("--input", "input_path", default=None, type=click.Path(exists=True, path_type=Path), help="Path to raw_trials.json.")
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
@click.option("--calibrate-only", is_flag=True, default=False, help="Run and print L1 ONNX calibration stats only.")
def cmd_report(
    input_path: Path | None,
    out_json: Path | None,
    out_md: Path | None,
    calibrate_only: bool,
) -> None:
    """Render JSON + Markdown comparative report from raw trial output (or calibrate L1 evaluator)."""
    if calibrate_only:
        cal = calibrate_l1_evaluator()
        click.echo(json.dumps(cal.to_dict(), indent=2))
        return

    if input_path is None:
        raise click.UsageError("pass --input <raw_trials.json> or --calibrate-only")

    raw_data = json.loads(input_path.read_text(encoding="utf-8"))
    target_json = out_json or input_path.with_name("report.json")
    target_md = out_md or input_path.with_name("report.md")
    rep = write_comparative_report(raw_data, out_json=target_json, out_md=target_md)
    click.echo(
        json.dumps(
            {
                "out_json": str(target_json),
                "out_md": str(target_md),
                "counts": rep["counts"],
            },
            indent=2,
        )
    )


@main.command("voice", context_settings={"ignore_unknown_options": True, "allow_extra_args": True})
@click.pass_context
def cmd_voice(ctx: click.Context) -> None:
    """Launch the interactive local voice assistant."""
    import sys as _sys
    from specflow_lab.voice_assistant import main as voice_main

    _sys.argv = ["specflow-lab voice", *ctx.args]
    voice_main()


@main.command("voice-summarize")
@click.argument("sessions_dir", required=False, type=click.Path(path_type=Path))
def cmd_voice_summarize(sessions_dir: Path | None) -> None:
    """Summarize recorded interactive voice sessions."""
    from specflow_lab.voice_assistant import SESSIONS_ROOT, summarize_sessions

    rep = summarize_sessions(sessions_dir or SESSIONS_ROOT)
    click.echo(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
