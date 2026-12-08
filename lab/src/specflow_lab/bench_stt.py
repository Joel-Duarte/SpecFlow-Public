from __future__ import annotations

import json
import os
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from specflow_lab.bench_runner import load_scenarios_for_split
from specflow_lab.config import default_paths
from specflow_lab.datasets import load_cached_real_human_datasets, normalize_text
from specflow_lab.speech import (
    DEFAULT_STT_MODEL,
    MoonshineV2Recognizer,
    StreamingSttEngine,
    read_wav,
)

STT_BENCH_MODELS = (
    DEFAULT_STT_MODEL,
    "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
    "sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
)


def _edit_distance(left: list[str], right: list[str]) -> int:
    previous = list(range(len(right) + 1))
    for row, token in enumerate(left, start=1):
        current = [row]
        for col, expected in enumerate(right, start=1):
            current.append(min(
                current[-1] + 1,
                previous[col] + 1,
                previous[col - 1] + (token != expected),
            ))
        previous = current
    return previous[-1]


def _wer(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = normalize_text(reference).split()
    hyp = normalize_text(hypothesis).split()
    return _edit_distance(ref, hyp), len(ref)


def _clips() -> list[dict[str, Any]]:
    paths = default_paths()
    synthetic = load_scenarios_for_split("dev", max_scenarios=16, paths=paths)
    if len(synthetic) != 16:
        raise RuntimeError(f"expected 16 synthetic dev clips, found {len(synthetic)}")
    real_records = load_cached_real_human_datasets(paths=paths)
    slurp = [r for r in real_records if r.provenance.dataset_name == "slurp"]
    if len(slurp) < 12:
        raise RuntimeError(f"expected at least 12 cached SLURP clips, found {len(slurp)}")
    clips: list[dict[str, Any]] = []
    for public, truth, _source in synthetic:
        clips.append({
            "id": public.scenario_id,
            "dataset": "dev",
            "path": public.audio_path,
            "reference": truth.source_text,
        })
    for record in slurp[:12]:
        clips.append({
            "id": record.scenario_id,
            "dataset": "slurp",
            "path": record.public_input.audio_path,
            "reference": record.ground_truth.source_text,
        })
    missing = [c["id"] for c in clips if not c["path"] or not Path(c["path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"missing benchmark audio for {missing}")
    return clips


def _run_model(model_name: str, clips: list[dict[str, Any]], threads: int) -> dict[str, Any]:
    if model_name == DEFAULT_STT_MODEL:
        engine: Any = StreamingSttEngine(model_name=model_name, num_threads=threads)
        transcribe = lambda audio, sr: engine.transcribe_streaming(
            audio,
            sample_rate=sr,
            chunk_ms=20,
            lead_silence_ms=0,
            tail_silence_ms=250,
        )[0]
        backend = "streaming_zipformer"
    else:
        engine = MoonshineV2Recognizer(model_name=model_name, num_threads=threads)
        transcribe = lambda audio, sr: engine.transcribe(audio, sample_rate=sr)
        backend = "moonshine_v2_offline"

    process = psutil.Process()
    rss_before_mib = process.memory_info().rss / (1024 * 1024)
    warmup_samples, warmup_rate = read_wav(Path(clips[0]["path"]))
    transcribe(warmup_samples, warmup_rate)
    clip_records: list[dict[str, Any]] = []
    for clip in clips:
        samples, sample_rate = read_wav(Path(clip["path"]))
        start = time.perf_counter()
        value = transcribe(samples, sample_rate)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if isinstance(value, tuple):
            hypothesis = value[0]
            inference_ms = float(value[1])
        else:
            hypothesis = value
            inference_ms = elapsed_ms
        errors, words = _wer(clip["reference"], hypothesis)
        duration_s = len(samples) / sample_rate
        clip_records.append({
            "scenario_id": clip["id"],
            "dataset": clip["dataset"],
            "reference": clip["reference"],
            "hypothesis": hypothesis,
            "recognition_failed": not bool(hypothesis.strip()),
            "word_errors": errors,
            "reference_words": words,
            "wer": errors / words if words else (0.0 if not hypothesis else 1.0),
            "audio_duration_s": round(duration_s, 4),
            "inference_ms": round(inference_ms, 3),
            "rtf": round(inference_ms / max(1e-9, duration_s * 1000.0), 5),
            "rss_mib_after": round(process.memory_info().rss / (1024 * 1024), 2),
        })

    rss_values = [r["rss_mib_after"] for r in clip_records]
    by_dataset: dict[str, Any] = {}
    for dataset in ("dev", "slurp"):
        subset = [r for r in clip_records if r["dataset"] == dataset]
        error_words = sum(r["word_errors"] for r in subset)
        ref_words = sum(r["reference_words"] for r in subset)
        by_dataset[dataset] = {
            "clips": len(subset),
            "corpus_wer": error_words / ref_words if ref_words else None,
            "exact_match_rate": sum(r["word_errors"] == 0 for r in subset) / len(subset) if subset else None,
            "inference_ms_p50": statistics.median(r["inference_ms"] for r in subset) if subset else None,
            "inference_ms_p95": float(np.percentile([r["inference_ms"] for r in subset], 95)) if subset else None,
            "rtf_p50": statistics.median(r["rtf"] for r in subset) if subset else None,
        }
    word_errors = sum(r["word_errors"] for r in clip_records)
    ref_words = sum(r["reference_words"] for r in clip_records)
    return {
        "model": model_name,
        "backend": backend,
        "threads": threads,
        "clips": len(clip_records),
        "recognition_failures": sum(r["recognition_failed"] for r in clip_records),
        "corpus_wer": word_errors / ref_words if ref_words else None,
        "exact_match_rate": sum(r["word_errors"] == 0 for r in clip_records) / len(clip_records),
        "inference_ms_p50": statistics.median(r["inference_ms"] for r in clip_records),
        "inference_ms_p95": float(np.percentile([r["inference_ms"] for r in clip_records], 95)),
        "rtf_p50": statistics.median(r["rtf"] for r in clip_records),
        "rss_before_model_mib": round(rss_before_mib, 2),
        "rss_peak_observed_mib": max(rss_values, default=rss_before_mib),
        "by_dataset": by_dataset,
        "records": clip_records,
    }


def run_stt_benchmark(*, repeats: int = 5, threads: int = 2, seed: int = 42) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be at least one")
    clips = _clips()
    schedule = []
    rng = random.Random(seed)
    models = list(STT_BENCH_MODELS)
    for repeat in range(repeats):
        order = models[repeat % len(models):] + models[:repeat % len(models)]
        if repeat >= len(models):
            rng.shuffle(order)
        schedule.append(order)

    runs = []
    for repeat, model_order in enumerate(schedule):
        for model in model_order:
            print(f"STT benchmark repeat {repeat + 1}/{repeats}: {model}", flush=True)
            result = _run_model(model, clips, threads)
            result["repeat"] = repeat
            runs.append(result)

    summaries = []
    for model in STT_BENCH_MODELS:
        model_runs = [run for run in runs if run["model"] == model]
        summaries.append({
            "model": model,
            "runs": len(model_runs),
            "corpus_wer_median": statistics.median(r["corpus_wer"] for r in model_runs),
            "recognition_failures_total": sum(r["recognition_failures"] for r in model_runs),
            "inference_ms_p50_median": statistics.median(r["inference_ms_p50"] for r in model_runs),
            "inference_ms_p50_range": [min(r["inference_ms_p50"] for r in model_runs), max(r["inference_ms_p50"] for r in model_runs)],
            "rtf_p50_median": statistics.median(r["rtf_p50"] for r in model_runs),
            "rss_peak_observed_mib_median": statistics.median(r["rss_peak_observed_mib"] for r in model_runs),
        })

    paths = default_paths()
    commit_result = subprocess.run(
        ["git", "-C", str(paths.root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    status_result = subprocess.run(
        ["git", "-C", str(paths.root), "status", "--porcelain"],
        check=False,
        capture_output=True,
        text=True,
    )
    commit = commit_result.stdout.strip() if commit_result.returncode == 0 else None
    return {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "git_commit": commit,
            "git_dirty": bool(status_result.stdout.strip()),
            "hardware": platform.platform(),
            "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "threads_per_model": threads,
            "device": "CPU",
            "sample_rate_hz": 16000,
            "frame_ms": 20,
            "synthetic_split_mapping": "dev (16 deterministic train/validation examples)",
            "clips_per_dataset": {"dev": 16, "slurp": 12},
            "repeats": repeats,
            "seed": seed,
            "models": list(STT_BENCH_MODELS),
            "timed_region": "audio resampling plus model inference; model load and WAV read excluded",
            "warmup": "one unrecorded clip per model run; models are reloaded each run",
            "limiter_observation": "CPU inference; no GPU runtime is used",
        },
        "summary": summaries,
        "runs": runs,
    }


def write_stt_benchmark(report: dict[str, Any], out_json: Path) -> Path:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out_json
