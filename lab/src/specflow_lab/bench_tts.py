from __future__ import annotations

import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click
import numpy as np
import psutil

from specflow_lab.config import default_paths
from specflow_lab.speech import (
    DEFAULT_KOKORO_MODEL,
    DEFAULT_VITS_MODEL,
    StreamingSttEngine,
    TtsSynthesizer,
    ensure_tts_model,
    word_error_rate,
    write_wav,
)

REPRESENTATIVE_RESPONSES: list[str] = [
    "Sure, let me check that for you right away.",
    "It will be partly cloudy in Portland tomorrow with a high of seventeen degrees and a twenty five percent chance of rain.",
    "Your next calendar event is Architecture Review at three in the afternoon in Room four B.",
    "I found two contacts named Alex. Do you mean Alex Rivera in engineering or Alex Chen in product?",
    "You have three unread emails from Sarah, including the updated quarterly budget review sent this morning.",
    "The earliest nonstop flight from Seattle to Austin leaves at eight fifteen in the morning for three hundred twenty dollars.",
    "Fifteen percent of two hundred forty is thirty six.",
    "I drafted an email to Alex Rivera about moving tomorrow's meeting to four o'clock. Should I send it now?",
    "Okay, I cancelled the draft email and did not send anything.",
    "The project roadmap document lists the beta launch for June twelfth and assigns infrastructure review to Maya.",
]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _cpu_model_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def benchmark_single_model_in_process(
    model_name: str,
    *,
    num_threads: int = 4,
    repeats: int = 3,
    sid: int = 0,
    speed: float = 1.0,
    wav_out_dir: Path | None = None,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    ensure_tts_model(model_name)

    rss_before_mib = proc.memory_info().rss / (1024 * 1024)
    t_load_0 = time.perf_counter()
    tts = TtsSynthesizer(model_name=model_name, num_threads=num_threads)
    load_ms = (time.perf_counter() - t_load_0) * 1000.0

    _ = tts.synthesize("Warmup check.", sid=sid, speed=speed)

    ttfa_list: list[float] = []
    latency_list: list[float] = []
    rtf_list: list[float] = []
    duration_list: list[float] = []
    cpu_pct_list: list[float] = []
    per_utterance: list[dict[str, Any]] = []

    peak_rss_mib = proc.memory_info().rss / (1024 * 1024)

    for rep in range(repeats):
        for idx, text in enumerate(REPRESENTATIVE_RESPONSES):
            cpu_before = proc.cpu_times()
            wall_before = time.perf_counter()
            res = tts.synthesize(text, sid=sid, speed=speed)
            wall_elapsed = time.perf_counter() - wall_before
            cpu_after = proc.cpu_times()
            cpu_used = (cpu_after.user - cpu_before.user) + (
                cpu_after.system - cpu_before.system
            )
            cpu_pct = (cpu_used / wall_elapsed * 100.0) if wall_elapsed > 0 else 0.0
            curr_rss_mib = proc.memory_info().rss / (1024 * 1024)
            if curr_rss_mib > peak_rss_mib:
                peak_rss_mib = curr_rss_mib

            ttfa_list.append(res.ttfa_ms)
            latency_list.append(res.total_latency_ms)
            rtf_list.append(res.rtf)
            duration_list.append(res.duration_ms)
            cpu_pct_list.append(cpu_pct)

            if rep == 0:
                wav_path_str: str | None = None
                if wav_out_dir is not None:
                    wav_path = wav_out_dir / f"{model_name}_u{idx:02d}.wav"
                    write_wav(wav_path, res.samples, res.sample_rate)
                    wav_path_str = str(wav_path)
                per_utterance.append(
                    {
                        "index": idx,
                        "text": text,
                        "duration_ms": round(res.duration_ms, 2),
                        "ttfa_ms": round(res.ttfa_ms, 2),
                        "total_latency_ms": round(res.total_latency_ms, 2),
                        "rtf": round(res.rtf, 4),
                        "cpu_pct": round(cpu_pct, 1),
                        "wav_path": wav_path_str,
                    }
                )

    ru_maxrss_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    peak_rss_mib = max(peak_rss_mib, ru_maxrss_mib)

    return {
        "model_name": model_name,
        "backend": tts.model_spec.backend,
        "license": tts.model_spec.license,
        "revision": tts.model_spec.revision,
        "sample_rate": tts.sample_rate,
        "num_speakers": tts.num_speakers,
        "num_threads": num_threads,
        "repeats": repeats,
        "utterance_count": len(REPRESENTATIVE_RESPONSES),
        "total_trials": len(ttfa_list),
        "load_ms": round(load_ms, 2),
        "rss_before_mib": round(rss_before_mib, 2),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "ttfa_ms": {
            "mean": round(statistics.fmean(ttfa_list), 2),
            "p50": round(_percentile(ttfa_list, 50), 2),
            "p95": round(_percentile(ttfa_list, 95), 2),
            "min": round(min(ttfa_list), 2),
            "max": round(max(ttfa_list), 2),
        },
        "total_latency_ms": {
            "mean": round(statistics.fmean(latency_list), 2),
            "p50": round(_percentile(latency_list, 50), 2),
            "p95": round(_percentile(latency_list, 95), 2),
            "min": round(min(latency_list), 2),
            "max": round(max(latency_list), 2),
        },
        "rtf": {
            "mean": round(statistics.fmean(rtf_list), 4),
            "p50": round(_percentile(rtf_list, 50), 4),
            "p95": round(_percentile(rtf_list, 95), 4),
        },
        "audio_duration_ms_mean": round(statistics.fmean(duration_list), 2),
        "cpu_pct_mean": round(statistics.fmean(cpu_pct_list), 1),
        "cpu_pct_max": round(max(cpu_pct_list), 1),
        "per_utterance": per_utterance,
    }


def _evaluate_roundtrip_stt_wer(model_result: dict[str, Any], stt: StreamingSttEngine) -> None:
    import soundfile as sf

    wers: list[float] = []
    for utt in model_result["per_utterance"]:
        wav_path = utt.get("wav_path")
        if not wav_path or not Path(wav_path).is_file():
            continue
        samples, sr = sf.read(wav_path, dtype="float32", always_2d=False)
        hyp, updates = stt.transcribe_streaming(np.asarray(samples, dtype=np.float32), sr, chunk_ms=20)
        wer = word_error_rate(utt["text"], hyp)
        utt["stt_hypothesis"] = hyp
        utt["stt_wer"] = round(wer, 4)
        utt["stt_partial_count"] = sum(1 for u in updates if not u.is_final)
        wers.append(wer)

    model_result["roundtrip_stt_wer"] = {
        "mean": round(statistics.fmean(wers), 4) if wers else None,
        "p50": round(_percentile(wers, 50), 4) if wers else None,
        "max": round(max(wers), 4) if wers else None,
        "stt_model": stt.model_spec.name,
    }


def _run_isolated_worker(
    model_name: str,
    num_threads: int,
    repeats: int,
    wav_dir: Path,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        "-m",
        "specflow_lab.bench_tts",
        "--worker-model",
        model_name,
        "--threads",
        str(num_threads),
        "--repeats",
        str(repeats),
        "--wav-dir",
        str(wav_dir),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    for line in reversed(proc.stdout.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    raise RuntimeError(f"worker produced no JSON output: stdout={proc.stdout!r}, stderr={proc.stderr!r}")


def render_markdown_report(report: dict[str, Any]) -> str:
    hw = report["hardware"]
    lines = [
        "# CPU TTS Benchmark: Lightweight VITS vs Kokoro-82M (Sherpa-ONNX)",
        "",
        f"- **Date (UTC):** `{report['timestamp_utc']}`",
        f"- **CPU:** `{hw['cpu_model']}` ({hw['physical_cores']} physical / {hw['logical_cores']} logical threads)",
        f"- **RAM:** `{hw['ram_gib']:.1f} GiB`",
        f"- **Threads per TTS engine:** `{report['num_threads']}` (CPU-only ONNX Runtime, zero GPU allocation)",
        f"- **Workload:** `{report['utterance_count']}` representative English voice-assistant responses x `{report['repeats']}` timed passes (`{report['utterance_count'] * report['repeats']}` trials/model after 1 warmup)",
        f"- **Round-trip STT:** `{report['stt_model']}` (streaming 20 ms chunks)",
        "",
        "## Summary Comparison",
        "",
        "| Model | Backend | License | SR (Hz) | Speakers | Load (ms) | TTFA p50 / p95 (ms) | Total p50 / p95 (ms) | RTF mean / p95 | CPU% mean | Peak RSS (MiB) | Round-Trip STT WER mean |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in report["models"]:
        wer_mean = m["roundtrip_stt_wer"]["mean"]
        wer_str = f"{wer_mean:.3f}" if wer_mean is not None else "N/A"
        lines.append(
            f"| `{m['model_name']}` | {m['backend']} | {m['license']} | {m['sample_rate']} | {m['num_speakers']} "
            f"| {m['load_ms']:.1f} "
            f"| {m['ttfa_ms']['p50']:.1f} / {m['ttfa_ms']['p95']:.1f} "
            f"| {m['total_latency_ms']['p50']:.1f} / {m['total_latency_ms']['p95']:.1f} "
            f"| {m['rtf']['mean']:.4f} / {m['rtf']['p95']:.4f} "
            f"| {m['cpu_pct_mean']:.1f}% "
            f"| {m['peak_rss_mib']:.1f} "
            f"| {wer_str} |"
        )

    rec = report["recommendation"]
    lines.extend(
        [
            "",
            "## Live Agent TTS Recommendation",
            "",
            f"- **Fastest live CPU TTS model:** `{rec['fastest_live_tts_model']}` "
            f"(TTFA p50 `{rec['fastest_ttfa_p50_ms']:.1f} ms`, total p50 `{rec['fastest_total_p50_ms']:.1f} ms`, "
            f"RTF mean `{rec['fastest_rtf_mean']:.4f}`, peak RSS `{rec['fastest_peak_rss_mib']:.1f} MiB`).",
            f"- **Speedup vs Kokoro-82M:** `{rec['speedup_vs_kokoro_ttfa']:.2f}x` faster TTFA p50, "
            f"`{rec['speedup_vs_kokoro_total']:.2f}x` faster full-utterance p50.",
            f"- **Decision:** {rec['summary']}",
            "",
            "## Per-Utterance Round-Trip Intelligibility (Pass 1)",
            "",
            "| # | Reference Text | " + " | ".join(f"`{m['model_name']}` WER / Latency" for m in report["models"]) + " |",
            "| ---: | --- | " + " | ".join("---:" for _ in report["models"]) + " |",
        ]
    )
    for idx, text in enumerate(REPRESENTATIVE_RESPONSES):
        cells = []
        for m in report["models"]:
            u = m["per_utterance"][idx]
            wer_v = u.get("stt_wer")
            wer_s = f"{wer_v:.2f}" if wer_v is not None else "N/A"
            cells.append(f"{wer_s} / {u['total_latency_ms']:.0f} ms")
        short = text if len(text) <= 68 else text[:65] + "..."
        lines.append(f"| {idx + 1} | {short} | " + " | ".join(cells) + " |")

    lines.append("")
    return "\n".join(lines)


def run_benchmark(
    models: list[str],
    *,
    num_threads: int = 4,
    repeats: int = 3,
    out_json: Path | None = None,
    out_md: Path | None = None,
) -> dict[str, Any]:
    paths = default_paths()
    paths.ensure_dirs()
    wav_dir = paths.cache_dir / "bench_tts_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    for m in models:
        ensure_tts_model(m, paths=paths)

    results: list[dict[str, Any]] = []
    for m in models:
        results.append(
            _run_isolated_worker(
                model_name=m,
                num_threads=num_threads,
                repeats=repeats,
                wav_dir=wav_dir,
            )
        )

    stt = StreamingSttEngine(num_threads=2, paths=paths)
    for res in results:
        _evaluate_roundtrip_stt_wer(res, stt)

    fastest = min(results, key=lambda r: r["ttfa_ms"]["p50"])
    kokoro = next((r for r in results if r["backend"] == "kokoro"), results[-1])
    speedup_ttfa = (
        kokoro["ttfa_ms"]["p50"] / fastest["ttfa_ms"]["p50"]
        if fastest["ttfa_ms"]["p50"] > 0
        else 1.0
    )
    speedup_total = (
        kokoro["total_latency_ms"]["p50"] / fastest["total_latency_ms"]["p50"]
        if fastest["total_latency_ms"]["p50"] > 0
        else 1.0
    )

    summary = (
        f"Use `{fastest['model_name']}` for live agent CPU TTS (TTFA p50 {fastest['ttfa_ms']['p50']:.1f} ms, "
        f"RTF {fastest['rtf']['mean']:.4f}, {speedup_ttfa:.2f}x faster TTFA than `{kokoro['model_name']}`). "
        f"Use `{kokoro['model_name']}` ({kokoro['num_speakers']} English voices, Apache-2.0) for offline multi-speaker corpus synthesis."
    )

    report = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": {
            "cpu_model": _cpu_model_name(),
            "physical_cores": psutil.cpu_count(logical=False) or 0,
            "logical_cores": psutil.cpu_count(logical=True) or 0,
            "ram_gib": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "num_threads": num_threads,
        "repeats": repeats,
        "utterance_count": len(REPRESENTATIVE_RESPONSES),
        "stt_model": stt.model_spec.name,
        "models": results,
        "recommendation": {
            "fastest_live_tts_model": fastest["model_name"],
            "fastest_ttfa_p50_ms": fastest["ttfa_ms"]["p50"],
            "fastest_total_p50_ms": fastest["total_latency_ms"]["p50"],
            "fastest_rtf_mean": fastest["rtf"]["mean"],
            "fastest_peak_rss_mib": fastest["peak_rss_mib"],
            "speedup_vs_kokoro_ttfa": round(speedup_ttfa, 2),
            "speedup_vs_kokoro_total": round(speedup_total, 2),
            "summary": summary,
        },
    }

    json_path = out_json or (paths.reports_dir / "tts-cpu-bench.json")
    md_path = out_md or (paths.reports_dir / "tts-cpu-bench.md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


@click.command()
@click.option(
    "--models",
    default=f"{DEFAULT_VITS_MODEL},vits-piper-en_US-lessac-medium,{DEFAULT_KOKORO_MODEL}",
    help="Comma-separated TTS model names to benchmark.",
)
@click.option("--threads", default=4, show_default=True, type=int)
@click.option("--repeats", default=3, show_default=True, type=int)
@click.option("--out-json", default=None, type=click.Path(path_type=Path))
@click.option("--out-md", default=None, type=click.Path(path_type=Path))
@click.option("--worker-model", default=None, hidden=True)
@click.option("--wav-dir", default=None, type=click.Path(path_type=Path), hidden=True)
def main(
    models: str,
    threads: int,
    repeats: int,
    out_json: Path | None,
    out_md: Path | None,
    worker_model: str | None,
    wav_dir: Path | None,
) -> None:
    if worker_model is not None:
        res = benchmark_single_model_in_process(
            worker_model,
            num_threads=threads,
            repeats=repeats,
            wav_out_dir=wav_dir,
        )
        click.echo(json.dumps(res))
        return

    model_list = [m.strip() for m in models.split(",") if m.strip()]
    report = run_benchmark(
        model_list,
        num_threads=threads,
        repeats=repeats,
        out_json=out_json,
        out_md=out_md,
    )
    click.echo(report["recommendation"]["summary"])


if __name__ == "__main__":
    main()
