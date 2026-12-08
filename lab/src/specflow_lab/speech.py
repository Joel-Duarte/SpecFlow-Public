from __future__ import annotations

import hashlib
import math
import os
import re
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import httpx
import numpy as np
import sherpa_onnx
import soundfile as sf

from specflow_lab.config import LabPaths, ModelManifestEntry, default_paths, record_manifest_entry


@dataclass(frozen=True)
class ModelSpec:
    name: str
    kind: str
    backend: str
    url: str
    revision: str
    license: str
    archive_dir: str
    speaker_names: tuple[str, ...] = ()


STT_MODELS: dict[str, ModelSpec] = {
    "sherpa-onnx-streaming-zipformer-en-2023-06-26": ModelSpec(
        name="sherpa-onnx-streaming-zipformer-en-2023-06-26",
        kind="stt",
        backend="sherpa-onnx-transducer",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2",
        revision="asr-models/2023-06-26",
        license="Apache-2.0",
        archive_dir="sherpa-onnx-streaming-zipformer-en-2023-06-26",
    ),
    "sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8": ModelSpec(
        name="sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        kind="stt",
        backend="sherpa-onnx-transducer",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8.tar.bz2",
        revision="asr-models/nemo-fc-en-80ms-int8",
        license="CC-BY-4.0",
        archive_dir="sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
    ),
    "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27": ModelSpec(
        name="sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
        kind="stt",
        backend="sherpa-onnx-moonshine-v2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27.tar.bz2",
        revision="asr-models/moonshine-v2-tiny-2026-02-27",
        license="MIT",
        archive_dir="sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
    ),
    "sherpa-onnx-moonshine-base-en-quantized-2026-02-27": ModelSpec(
        name="sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
        kind="stt",
        backend="sherpa-onnx-moonshine-v2",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-moonshine-base-en-quantized-2026-02-27.tar.bz2",
        revision="asr-models/moonshine-v2-base-2026-02-27",
        license="MIT",
        archive_dir="sherpa-onnx-moonshine-base-en-quantized-2026-02-27",
    ),
}

DEFAULT_STT_MODEL = "sherpa-onnx-streaming-zipformer-en-2023-06-26"

KOKORO_EN_SPEAKERS: tuple[str, ...] = (
    "af",
    "af_bella",
    "af_nicole",
    "af_sarah",
    "af_sky",
    "am_adam",
    "am_michael",
    "bf_emma",
    "bf_isabella",
    "bm_george",
    "bm_lewis",
)

TTS_MODELS: dict[str, ModelSpec] = {
    "vits-piper-en_US-amy-low": ModelSpec(
        name="vits-piper-en_US-amy-low",
        kind="tts",
        backend="vits",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-amy-low.tar.bz2",
        revision="tts-models/vits-piper-en_US-amy-low",
        license="MIT",
        archive_dir="vits-piper-en_US-amy-low",
        speaker_names=("en_US-amy-low",),
    ),
    "vits-piper-en_US-lessac-medium": ModelSpec(
        name="vits-piper-en_US-lessac-medium",
        kind="tts",
        backend="vits",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_US-lessac-medium.tar.bz2",
        revision="tts-models/vits-piper-en_US-lessac-medium",
        license="MIT",
        archive_dir="vits-piper-en_US-lessac-medium",
        speaker_names=("en_US-lessac-medium",),
    ),
    "vits-vctk": ModelSpec(
        name="vits-vctk",
        kind="tts",
        backend="vits",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-vctk.tar.bz2",
        revision="tts-models/vits-vctk",
        license="CC-BY-4.0",
        archive_dir="vits-vctk",
    ),
    "kokoro-en-v0_19": ModelSpec(
        name="kokoro-en-v0_19",
        kind="tts",
        backend="kokoro",
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-en-v0_19.tar.bz2",
        revision="tts-models/kokoro-en-v0_19",
        license="Apache-2.0",
        archive_dir="kokoro-en-v0_19",
        speaker_names=KOKORO_EN_SPEAKERS,
    ),
}

DEFAULT_VITS_MODEL = "vits-piper-en_US-amy-low"
DEFAULT_KOKORO_MODEL = "kokoro-en-v0_19"


def _safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            target = (dest_resolved / member.name).resolve()
            if not str(target).startswith(str(dest_resolved) + os.sep) and target != dest_resolved:
                raise ValueError(f"unsafe tar member path: {member.name}")
        tf.extractall(dest_resolved, filter="data")


def _download_with_sha256(url: str, dest: Path, timeout_s: float = 300.0) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    hasher = hashlib.sha256()
    with httpx.Client(follow_redirects=True, timeout=timeout_s) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        hasher.update(chunk)
                        fh.write(chunk)
    tmp.replace(dest)
    return hasher.hexdigest()


def _ensure_tar_model(spec: ModelSpec, base_dir: Path, paths: LabPaths) -> Path:
    paths.ensure_dirs()
    model_dir = base_dir / spec.archive_dir
    marker = model_dir / ".ready"
    if marker.is_file():
        return model_dir

    archive_path = base_dir / f"{spec.archive_dir}.tar.bz2"
    sha256: str | None = None
    if archive_path.is_file():
        h = hashlib.sha256()
        with archive_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 256), b""):
                h.update(chunk)
        sha256 = h.hexdigest()
    else:
        sha256 = _download_with_sha256(spec.url, archive_path)

    _safe_extract_tar(archive_path, base_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"expected extracted model directory at {model_dir}")
    marker.write_text(f"{spec.revision}\n", encoding="utf-8")
    try:
        archive_path.unlink()
    except OSError:
        pass

    record_manifest_entry(
        ModelManifestEntry(
            name=spec.name,
            kind=spec.kind,
            url=spec.url,
            revision=spec.revision,
            license=spec.license,
            local_path=str(model_dir),
            sha256=sha256,
            extra={"backend": spec.backend},
        ),
        manifest_path=paths.manifest_path,
    )
    return model_dir


def ensure_stt_model(
    model_name: str = DEFAULT_STT_MODEL,
    paths: LabPaths | None = None,
) -> tuple[ModelSpec, Path]:
    if model_name not in STT_MODELS:
        raise ValueError(f"unknown STT model '{model_name}'; available: {sorted(STT_MODELS)}")
    lab_paths = paths or default_paths()
    spec = STT_MODELS[model_name]
    model_dir = _ensure_tar_model(spec, lab_paths.stt_models_dir, lab_paths)
    return spec, model_dir


def ensure_tts_model(
    model_name: str = DEFAULT_KOKORO_MODEL,
    paths: LabPaths | None = None,
) -> tuple[ModelSpec, Path]:
    if model_name not in TTS_MODELS:
        raise ValueError(f"unknown TTS model '{model_name}'; available: {sorted(TTS_MODELS)}")
    lab_paths = paths or default_paths()
    spec = TTS_MODELS[model_name]
    model_dir = _ensure_tar_model(spec, lab_paths.tts_models_dir, lab_paths)
    return spec, model_dir


def resample_audio(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if src_sr == dst_sr or arr.size == 0:
        return arr.astype(np.float32, copy=False)
    dst_len = max(1, int(round(arr.size * (dst_sr / src_sr))))
    x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=dst_len, endpoint=False)
    return np.interp(x_new, x_old, arr).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    arr = np.clip(arr, -1.0, 1.0)
    sf.write(str(path), arr, sample_rate, subtype="PCM_16")
    return path


def read_wav(path: Path, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]:
    samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if target_sample_rate is not None and sr != target_sample_rate:
        samples = resample_audio(samples, sr, target_sample_rate)
        sr = target_sample_rate
    return np.asarray(samples, dtype=np.float32), int(sr)


@dataclass
class SttUpdate:
    text: str
    is_final: bool
    is_endpoint: bool
    audio_end_sample: int
    audio_time_ms: float
    wall_ms: float


def _pick_onnx(model_dir: Path, prefix: str, prefer_int8: bool) -> Path:
    candidates = sorted(model_dir.glob(f"{prefix}*.onnx")) + sorted(model_dir.glob(f"{prefix}*.ort"))
    if not candidates:
        raise FileNotFoundError(f"missing '{prefix}*.onnx|.ort' in {model_dir}")
    int8 = [p for p in candidates if ".int8." in p.name]
    fp32 = [p for p in candidates if ".int8." not in p.name]
    if prefer_int8 and int8:
        return int8[0]
    if fp32:
        return fp32[0]
    return candidates[0]


class StreamingSttSession:
    def __init__(self, recognizer: sherpa_onnx.OnlineRecognizer, sample_rate: int = 16000) -> None:
        self._recognizer = recognizer
        self._stream = recognizer.create_stream()
        self.sample_rate = sample_rate
        self.samples_fed = 0
        self._last_text = ""
        self._t0 = time.perf_counter()

    def feed_chunk(self, samples_f32: np.ndarray) -> SttUpdate | None:
        chunk = np.asarray(samples_f32, dtype=np.float32)
        if chunk.ndim > 1:
            chunk = chunk.mean(axis=1)
        if chunk.size == 0:
            return None

        self._stream.accept_waveform(self.sample_rate, chunk)
        self.samples_fed += int(chunk.size)

        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

        text = self._recognizer.get_result(self._stream).strip()
        is_endpoint = bool(self._recognizer.is_endpoint(self._stream))
        wall_ms = (time.perf_counter() - self._t0) * 1000.0
        audio_time_ms = (self.samples_fed / self.sample_rate) * 1000.0

        if is_endpoint:
            self._recognizer.reset(self._stream)
            self._last_text = ""
            return SttUpdate(
                text=text,
                is_final=True,
                is_endpoint=True,
                audio_end_sample=self.samples_fed,
                audio_time_ms=audio_time_ms,
                wall_ms=wall_ms,
            )

        if text != self._last_text:
            self._last_text = text
            return SttUpdate(
                text=text,
                is_final=False,
                is_endpoint=False,
                audio_end_sample=self.samples_fed,
                audio_time_ms=audio_time_ms,
                wall_ms=wall_ms,
            )
        return None

    def finalize(self, tail_silence_ms: int = 600) -> SttUpdate:
        if tail_silence_ms > 0:
            tail_samples = int(self.sample_rate * tail_silence_ms / 1000)
            self._stream.accept_waveform(
                self.sample_rate, np.zeros(tail_samples, dtype=np.float32)
            )
            self.samples_fed += tail_samples
        self._stream.input_finished()
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._recognizer.get_result(self._stream).strip()
        wall_ms = (time.perf_counter() - self._t0) * 1000.0
        audio_time_ms = (self.samples_fed / self.sample_rate) * 1000.0
        return SttUpdate(
            text=text,
            is_final=True,
            is_endpoint=True,
            audio_end_sample=self.samples_fed,
            audio_time_ms=audio_time_ms,
            wall_ms=wall_ms,
        )


DEFAULT_CONTEXT_HOTWORDS: tuple[str, ...] = (
    "KYOTO",
    "EDINBURGH",
    "REYKJAVIK",
    "LISBON",
    "PORTO",
    "SEATTLE",
    "PORTLAND",
    "SPRINGFIELD",
    "CHICAGO",
    "BOSTON",
    "AUSTIN",
    "LONDON",
    "MADRID",
    "BERLIN",
    "ALEX",
    "JORDAN",
    "SARAH",
    "MARCUS",
    "WEATHER",
    "FORECAST",
    "UNREAD",
    "EMAIL",
    "CALENDAR",
    "MEETING",
    "FLIGHT",
    "FAILOVER",
    "ARCHITECTURE",
)


class MoonshineV2Recognizer:
    """Fast CPU Moonshine v2 recognizer for high-accuracy utterance transcription / EOS refinement."""

    def __init__(
        self,
        model_name: str = "sherpa-onnx-moonshine-tiny-en-quantized-2026-02-27",
        num_threads: int = 4,
        paths: LabPaths | None = None,
    ) -> None:
        self.model_spec, self.model_dir = ensure_stt_model(model_name, paths=paths)
        self.sample_rate = 16000
        encoder = _pick_onnx(self.model_dir, "encoder", prefer_int8=True)
        merged_decoder = _pick_onnx(self.model_dir, "decoder", prefer_int8=True)
        tokens = self.model_dir / "tokens.txt"
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_moonshine_v2(
            encoder=str(encoder),
            decoder=str(merged_decoder),
            tokens=str(tokens),
            num_threads=num_threads,
            provider="cpu",
        )

    def _transcribe_segment(self, audio: np.ndarray) -> str:
        stream = self.recognizer.create_stream()
        stream.accept_waveform(self.sample_rate, audio)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()

    @staticmethod
    def _merge_segments(left: str, right: str) -> str:
        left_tokens = left.split()
        right_tokens = right.split()
        normalize = lambda token: re.sub(r"[^a-z0-9']", "", token.lower())
        max_overlap = min(len(left_tokens), len(right_tokens), 24)
        overlap = 0
        for size in range(max_overlap, 0, -1):
            if [normalize(t) for t in left_tokens[-size:]] == [
                normalize(t) for t in right_tokens[:size]
            ]:
                overlap = size
                break
        return " ".join(left_tokens + right_tokens[overlap:]).strip()

    def transcribe(self, samples_f32: np.ndarray, sample_rate: int = 16000) -> tuple[str, float]:
        audio = resample_audio(samples_f32, sample_rate, self.sample_rate)
        t0 = time.perf_counter()
        max_samples = self.sample_rate * 8
        overlap_samples = self.sample_rate // 2
        if audio.size <= max_samples:
            text = self._transcribe_segment(audio)
        else:
            text = ""
            start = 0
            while start < audio.size:
                end = min(start + max_samples, audio.size)
                segment_text = self._transcribe_segment(audio[start:end])
                text = self._merge_segments(text, segment_text)
                if end == audio.size:
                    break
                start = end - overlap_samples
        return text, (time.perf_counter() - t0) * 1000.0


class StreamingSttEngine:
    def __init__(
        self,
        model_name: str = DEFAULT_STT_MODEL,
        num_threads: int = 2,
        prefer_int8: bool = True,
        rule1_min_trailing_silence: float = 1.0,
        rule2_min_trailing_silence: float = 1.0,
        rule3_min_utterance_length: float = 20.0,
        hotwords: list[str] | None = None,
        hotwords_score: float = 2.0,
        paths: LabPaths | None = None,
    ) -> None:
        self.model_spec, self.model_dir = ensure_stt_model(model_name, paths=paths)
        self.sample_rate = 16000
        encoder = _pick_onnx(self.model_dir, "encoder", prefer_int8=prefer_int8)
        decoder = _pick_onnx(self.model_dir, "decoder", prefer_int8=False)
        joiner = _pick_onnx(self.model_dir, "joiner", prefer_int8=prefer_int8)
        tokens = self.model_dir / "tokens.txt"
        if not tokens.is_file():
            raise FileNotFoundError(f"missing tokens.txt in {self.model_dir}")

        decoding_method = "greedy_search"
        hotwords_file = ""
        if hotwords:
            hw_path = self.model_dir / ".specflow_hotwords.txt"
            hw_path.write_text("\n".join(h.strip() for h in hotwords if h.strip()) + "\n", encoding="utf-8")
            decoding_method = "modified_beam_search"
            hotwords_file = str(hw_path)

        kwargs: dict[str, object] = {
            "tokens": str(tokens),
            "encoder": str(encoder),
            "decoder": str(decoder),
            "joiner": str(joiner),
            "num_threads": num_threads,
            "sample_rate": self.sample_rate,
            "feature_dim": 80,
            "enable_endpoint_detection": True,
            "rule1_min_trailing_silence": rule1_min_trailing_silence,
            "rule2_min_trailing_silence": rule2_min_trailing_silence,
            "rule3_min_utterance_length": rule3_min_utterance_length,
            "decoding_method": decoding_method,
            "provider": "cpu",
        }
        if hotwords_file:
            kwargs["hotwords_file"] = hotwords_file
            kwargs["hotwords_score"] = hotwords_score
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)

    def new_session(self) -> StreamingSttSession:
        return StreamingSttSession(self.recognizer, sample_rate=self.sample_rate)

    def transcribe_streaming(
        self,
        samples: np.ndarray,
        sample_rate: int = 16000,
        chunk_ms: int = 20,
        lead_silence_ms: int = 120,
        tail_silence_ms: int = 900,
    ) -> tuple[str, list[SttUpdate]]:
        audio = resample_audio(samples, sample_rate, self.sample_rate)
        if lead_silence_ms > 0:
            lead = np.zeros(int(self.sample_rate * lead_silence_ms / 1000), dtype=np.float32)
            audio = np.concatenate([lead, audio])
        chunk_samples = max(1, int(self.sample_rate * chunk_ms / 1000))
        session = self.new_session()
        updates: list[SttUpdate] = []
        segments: list[str] = []

        for offset in range(0, audio.size, chunk_samples):
            chunk = audio[offset : offset + chunk_samples]
            upd = session.feed_chunk(chunk)
            if upd is not None:
                updates.append(upd)
                if upd.is_endpoint and upd.text:
                    segments.append(upd.text)

        final_upd = session.finalize(tail_silence_ms=tail_silence_ms)
        if final_upd.text:
            updates.append(final_upd)
            segments.append(final_upd.text)
        elif not updates:
            updates.append(final_upd)

        full_text = " ".join(s for s in segments if s).strip()
        return full_text, updates


@dataclass
class TtsResult:
    samples: np.ndarray
    sample_rate: int
    duration_ms: float
    ttfa_ms: float
    total_latency_ms: float
    rtf: float
    model_name: str
    model_revision: str
    license: str
    sid: int
    speaker: str
    speed: float


def _build_tts_config(spec: ModelSpec, model_dir: Path, num_threads: int) -> sherpa_onnx.OfflineTtsConfig:
    if spec.backend == "vits":
        onnx_files = sorted(model_dir.glob("*.onnx"))
        if not onnx_files:
            raise FileNotFoundError(f"no .onnx model found in {model_dir}")
        tokens = model_dir / "tokens.txt"
        lexicon = model_dir / "lexicon.txt"
        espeak_dir = model_dir / "espeak-ng-data"
        vits_cfg = sherpa_onnx.OfflineTtsVitsModelConfig(
            model=str(onnx_files[0]),
            lexicon=str(lexicon) if lexicon.is_file() else "",
            tokens=str(tokens),
            data_dir=str(espeak_dir) if espeak_dir.is_dir() else "",
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            vits=vits_cfg,
            num_threads=num_threads,
            provider="cpu",
        )
    elif spec.backend == "kokoro":
        model_onnx = model_dir / "model.onnx"
        voices = model_dir / "voices.bin"
        tokens = model_dir / "tokens.txt"
        espeak_dir = model_dir / "espeak-ng-data"
        kokoro_cfg = sherpa_onnx.OfflineTtsKokoroModelConfig(
            model=str(model_onnx),
            voices=str(voices),
            tokens=str(tokens),
            data_dir=str(espeak_dir) if espeak_dir.is_dir() else "",
        )
        model_cfg = sherpa_onnx.OfflineTtsModelConfig(
            kokoro=kokoro_cfg,
            num_threads=num_threads,
            provider="cpu",
        )
    else:
        raise ValueError(f"unsupported TTS backend: {spec.backend}")

    return sherpa_onnx.OfflineTtsConfig(
        model=model_cfg,
        max_num_sentences=1,
    )


class TtsSynthesizer:
    def __init__(
        self,
        model_name: str = DEFAULT_KOKORO_MODEL,
        num_threads: int = 4,
        paths: LabPaths | None = None,
    ) -> None:
        self.model_spec, self.model_dir = ensure_tts_model(model_name, paths=paths)
        self.num_threads = num_threads
        cfg = _build_tts_config(self.model_spec, self.model_dir, num_threads=num_threads)
        self._tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self._tts.sample_rate)
        self.num_speakers = max(1, int(self._tts.num_speakers))

    def speaker_name(self, sid: int) -> str:
        if 0 <= sid < len(self.model_spec.speaker_names):
            return self.model_spec.speaker_names[sid]
        return f"{self.model_spec.name}:spk_{sid}"

    def synthesize(
        self,
        text: str,
        sid: int = 0,
        speed: float = 1.0,
        on_chunk: Callable[[np.ndarray, float], int] | None = None,
    ) -> TtsResult:
        if not text.strip():
            raise ValueError("TTS input text must be non-empty")
        safe_sid = sid % self.num_speakers
        t0 = time.perf_counter()
        first_chunk_t: float | None = None

        def _cb(samples: np.ndarray, progress: float) -> int:
            nonlocal first_chunk_t
            if first_chunk_t is None and len(samples) > 0:
                first_chunk_t = time.perf_counter()
            if on_chunk is not None:
                return int(on_chunk(np.asarray(samples, dtype=np.float32), float(progress)))
            return 1

        generated = self._tts.generate(text, sid=safe_sid, speed=speed, callback=_cb)
        t_end = time.perf_counter()

        audio = np.asarray(generated.samples, dtype=np.float32)
        sr = int(generated.sample_rate)
        duration_s = audio.size / sr if sr > 0 else 0.0
        total_s = t_end - t0
        ttfa_s = (first_chunk_t - t0) if first_chunk_t is not None else total_s
        rtf = (total_s / duration_s) if duration_s > 0 else math.inf

        return TtsResult(
            samples=audio,
            sample_rate=sr,
            duration_ms=duration_s * 1000.0,
            ttfa_ms=ttfa_s * 1000.0,
            total_latency_ms=total_s * 1000.0,
            rtf=rtf,
            model_name=self.model_spec.name,
            model_revision=self.model_spec.revision,
            license=self.model_spec.license,
            sid=safe_sid,
            speaker=self.speaker_name(safe_sid),
            speed=speed,
        )

    def synthesize_to_wav(
        self,
        text: str,
        out_path: Path,
        sid: int = 0,
        speed: float = 1.0,
        target_sample_rate: int | None = 16000,
    ) -> TtsResult:
        result = self.synthesize(text, sid=sid, speed=speed)
        samples = result.samples
        sr = result.sample_rate
        if target_sample_rate is not None and sr != target_sample_rate:
            samples = resample_audio(samples, sr, target_sample_rate)
            sr = target_sample_rate
        write_wav(out_path, samples, sr)
        return TtsResult(
            samples=samples,
            sample_rate=sr,
            duration_ms=(samples.size / sr) * 1000.0 if sr > 0 else 0.0,
            ttfa_ms=result.ttfa_ms,
            total_latency_ms=result.total_latency_ms,
            rtf=result.rtf,
            model_name=result.model_name,
            model_revision=result.model_revision,
            license=result.license,
            sid=result.sid,
            speaker=result.speaker,
            speed=result.speed,
        )


_WORD_RE = re.compile(r"[a-z0-9']+")


def normalize_transcript(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_transcript(reference)
    hyp = normalize_transcript(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    n = len(ref)
    m = len(hyp)
    prev = list(range(m + 1))
    curr = [0] * (m + 1)
    for i in range(1, n + 1):
        curr[0] = i
        r_word = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_word == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[m] / n
