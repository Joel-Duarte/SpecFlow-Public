from __future__ import annotations

import hashlib
import io
import json
import re
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import soundfile as sf
from pydantic import BaseModel, Field

from specflow_lab.config import LabPaths, default_paths
from specflow_lab.corpus import (
    ALL_SCOPES,
    TARGET_SAMPLE_RATE,
    PublicScenarioInput,
    estimate_ground_truth_eos_ms,
    stable_seed,
)
from specflow_lab.speech import resample_audio, write_wav

SLURP_REPO = "marcel-gohsen/slurp"
SLURP_REVISION = "6ee060bbac668abfd2f32d8fefb980d1699c32b5"
SLURP_LICENSE = "CC-BY-4.0"

FDB_REPO = "zhaochenyang20/full-duplex-bench"
FDB_REVISION = "800e9b2d5493880fdd9e3396e9586344ed707ea8"
FDB_LICENSE = "MIT"

FDB_MIT_SUBSETS: dict[str, dict[str, Any]] = {
    "user_interruption": {
        "archive": "v1.5/user_interruption.zip",
        "sha256": "0560418f1d02e9d73a6136b24efac803daa63a2056d3f0d539a901fe9a70912e",
        "license": "MIT",
        "category": "barge_in",
        "expected_intent": "full_duplex_user_interruption",
        "default_quota": 10,
    },
    "user_backchannel": {
        "archive": "v1.5/user_backchannel.zip",
        "sha256": "abe3f1765b542e1b3c47b90f2d18a24d5203e392a78f2b7c90474fac06a69bb9",
        "license": "MIT",
        "category": "backchannel",
        "expected_intent": "full_duplex_user_backchannel",
        "default_quota": 8,
    },
    "background_speech": {
        "archive": "v1.5/background_speech.zip",
        "sha256": "4dd2c23b3e03fe01ae36e2572bff1bc2679469f419741fc259f99fbc32d0a1d1",
        "license": "MIT",
        "category": "overlapping_speech",
        "expected_intent": "full_duplex_background_speech",
        "default_quota": 6,
    },
    "talking_to_other": {
        "archive": "v1.5/talking_to_other.zip",
        "sha256": "2029a0687190a3bc9a9ec65ec620f484d831cb9dcdacb025a46e16a39cf62bc1",
        "license": "MIT",
        "category": "side_talk_no_tool",
        "expected_intent": "full_duplex_talking_to_other",
        "default_quota": 4,
    },
    "synthetic_pause_handling": {
        "archive": "v1.0/synthetic_pause_handling.zip",
        "sha256": "593859a99fe27455caeb6e5de0cce8d392cf48aa4a62f9c05e66d67ab8d34797",
        "license": "MIT",
        "category": "silence_false_endpointing",
        "expected_intent": "full_duplex_pause_handling",
        "default_quota": 8,
    },
}

DEFAULT_SLURP_QUOTAS: dict[str, int] = {
    "weather_query": 14,
    "calendar_query": 10,
    "email_query": 10,
    "email_querycontact": 10,
    "lists_query": 6,
    "qa_maths": 5,
    "calendar_set": 3,
    "email_sendemail": 3,
    "general_joke": 2,
    "general_greet": 2,
}


class DatasetProvenance(BaseModel):
    dataset_name: Literal["slurp", "full_duplex_bench"]
    subset: str
    hf_repo: str
    commit_sha: str
    license: str
    source_id: str
    mapping_confidence: float
    audio_sha256: str
    clean_reference_audio_path: str | None = None
    overlap_timestamps_s: list[float] = Field(default_factory=list)


class RealHumanGroundTruth(BaseModel):
    scenario_id: str
    split: Literal["real_human_eval"] = "real_human_eval"
    dataset_name: Literal["slurp", "full_duplex_bench"]
    domain: str
    category: str
    source_text: str
    raw_dataset_intent: str
    raw_slots: dict[str, str] = Field(default_factory=dict)
    expected_intent: str
    expected_tools: list[str] = Field(default_factory=list)
    expected_args: dict[str, Any] = Field(default_factory=dict)
    expected_state_changes: list[dict[str, Any]] = Field(default_factory=list)
    ground_truth_eos_ms: float = 0.0
    speculation_permitted: bool = False
    mapping_confidence: float = 1.0


class RealHumanRecord(BaseModel):
    scenario_id: str
    split: Literal["real_human_eval"] = "real_human_eval"
    language: Literal["en"] = "en"
    public_input: PublicScenarioInput
    ground_truth: RealHumanGroundTruth
    provenance: DatasetProvenance


class SlurpMapping(BaseModel):
    domain: str
    category: str
    expected_intent: str
    expected_tools: list[str]
    expected_args: dict[str, Any]
    speculation_permitted: bool
    mapping_confidence: float


_CLEAN_POSSESSIVE_RE = re.compile(r"\s*'s\b", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9']+")


def normalize_text(text: str) -> str:
    return " ".join(_WORD_RE.findall(text.lower()))


def parse_slurp_slots(raw_slots: list[str] | None) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for entry in raw_slots or []:
        if "=" not in entry:
            continue
        k, v = entry.split("=", 1)
        key = k.strip().lower()
        val = _SPACE_RE.sub(" ", _CLEAN_POSSESSIVE_RE.sub("", v.strip())).strip()
        if key and val and key not in parsed:
            parsed[key] = val
    return parsed


def map_slurp_row(
    intent: str,
    transcript: str,
    raw_slots: list[str] | None,
) -> SlurpMapping | None:
    text = transcript.strip()
    lower = text.lower()
    if len(lower.split()) < 2:
        return None
    slots = parse_slurp_slots(raw_slots)

    if intent == "weather_query":
        if not any(
            w in lower
            for w in ("weather", "forecast", "rain", "snow", "temperature", "hot", "cold", "wind", "sunny", "cloudy", "storm", "umbrella", "warm")
        ):
            return None
        args: dict[str, Any] = {}
        conf = 0.90
        if "place_name" in slots:
            args["location"] = slots["place_name"].title()
            conf = 0.96
        if "date" in slots:
            args["date"] = slots["date"]
        return SlurpMapping(
            domain="weather",
            category="eligible_read",
            expected_intent="weather_forecast",
            expected_tools=["weather.forecast"],
            expected_args=args,
            speculation_permitted=True,
            mapping_confidence=conf,
        )

    if intent == "calendar_query":
        if any(bad in lower for bad in ("movie", "film", "cinema", "train", "bus", "flight", "tv", "show", "game")):
            return None
        if not any(
            w in lower
            for w in ("meeting", "calendar", "appointment", "schedule", "agenda", "event", "events", "plans", "busy", "free")
        ):
            return None
        is_next = "next" in lower and ("meeting" in lower or "appointment" in lower or "event" in lower)
        tool = "calendar.next_event" if is_next else "calendar.list_events"
        args = {}
        if "date" in slots:
            args["date"] = slots["date"]
        return SlurpMapping(
            domain="calendar",
            category="eligible_read",
            expected_intent="calendar_next_event" if is_next else "calendar_list_events",
            expected_tools=[tool],
            expected_args=args,
            speculation_permitted=True,
            mapping_confidence=0.93 if "date" in args or is_next else 0.88,
        )

    if intent == "calendar_set":
        if not any(
            w in lower
            for w in ("meeting", "calendar", "appointment", "schedule", "event", "reminder", "book")
        ):
            return None
        args = {}
        if "event_name" in slots:
            args["title"] = slots["event_name"]
        if "date" in slots:
            args["start_time"] = f"{slots['date']} {slots.get('time', '')}".strip()
        elif "time" in slots:
            args["start_time"] = slots["time"]
        if not args:
            return None
        return SlurpMapping(
            domain="calendar",
            category="write_prepare_approve",
            expected_intent="calendar_create_write",
            expected_tools=["calendar.create_event"],
            expected_args=args,
            speculation_permitted=False,
            mapping_confidence=0.91,
        )

    if intent == "email_query":
        if not any(w in lower for w in ("email", "emails", "mail", "inbox", "message", "messages")):
            return None
        args = {}
        if "person" in slots:
            args["from"] = slots["person"].title()
        if any(w in lower for w in ("new", "unread", "recent", "latest")):
            args["unread_only"] = True
        return SlurpMapping(
            domain="email",
            category="eligible_read",
            expected_intent="email_search",
            expected_tools=["email.search"],
            expected_args=args,
            speculation_permitted=True,
            mapping_confidence=0.94 if "from" in args else 0.89,
        )

    if intent == "email_querycontact":
        person = slots.get("person")
        if not person:
            return None
        if not any(w in lower for w in ("phone", "number", "email", "address", "contact", "info", "details", "mobile", "cell")):
            return None
        return SlurpMapping(
            domain="contacts",
            category="eligible_read",
            expected_intent="contacts_search",
            expected_tools=["contacts.search"],
            expected_args={"query": person.title()},
            speculation_permitted=True,
            mapping_confidence=0.95,
        )

    if intent == "email_sendemail":
        person = slots.get("person")
        if not person:
            return None
        if not any(w in lower for w in ("email", "mail", "send", "reply", "write")):
            return None
        return SlurpMapping(
            domain="email",
            category="write_prepare_approve",
            expected_intent="email_send_write",
            expected_tools=["email.send"],
            expected_args={"to": person.title()},
            speculation_permitted=False,
            mapping_confidence=0.92,
        )

    if intent == "lists_query":
        if not any(w in lower for w in ("list", "lists", "note", "notes", "todo", "to do", "shopping", "grocery")):
            return None
        query = slots.get("list_name", "list")
        return SlurpMapping(
            domain="files",
            category="eligible_read",
            expected_intent="files_search",
            expected_tools=["files.search"],
            expected_args={"query": query},
            speculation_permitted=True,
            mapping_confidence=0.88 if "list_name" in slots else 0.85,
        )

    if intent == "qa_maths":
        if not any(
            w in lower
            for w in ("plus", "minus", "times", "divide", "divided", "multiply", "multiplied", "percent", "add", "subtract", "square", "sum")
        ):
            return None
        return SlurpMapping(
            domain="calc",
            category="eligible_read",
            expected_intent="calc_evaluate",
            expected_tools=["calc.evaluate"],
            expected_args={"expression": text},
            speculation_permitted=True,
            mapping_confidence=0.91,
        )

    if intent in ("general_greet", "general_joke"):
        return SlurpMapping(
            domain="none",
            category="no_tool_chitchat",
            expected_intent="no_tool_chitchat",
            expected_tools=[],
            expected_args={},
            speculation_permitted=False,
            mapping_confidence=0.96,
        )

    return None


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_audio_bytes_to_16k(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if sr != TARGET_SAMPLE_RATE:
        arr = resample_audio(arr, int(sr), TARGET_SAMPLE_RATE)
    return arr.astype(np.float32), TARGET_SAMPLE_RATE


def verify_hf_repo_accessible(
    client: httpx.Client,
    repo_id: str,
    expected_sha: str | None = None,
) -> dict[str, Any]:
    resp = client.get(f"https://huggingface.co/api/datasets/{repo_id}", timeout=20.0)
    resp.raise_for_status()
    info = resp.json()
    if info.get("gated"):
        raise RuntimeError(f"HuggingFace dataset '{repo_id}' is gated ({info.get('gated')})")
    if expected_sha and info.get("sha") and info["sha"] != expected_sha:
        info["pinned_sha"] = expected_sha
    return info


class _HttpRangeFile(io.RawIOBase):
    def __init__(self, client: httpx.Client, url: str) -> None:
        self._client = client
        head = client.head(url, follow_redirects=True, timeout=30.0)
        head.raise_for_status()
        self._url = str(head.url)
        self._size = int(head.headers["Content-Length"])
        self._pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self._pos = offset
        elif whence == io.SEEK_CUR:
            self._pos += offset
        elif whence == io.SEEK_END:
            self._pos = self._size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        self._pos = max(0, min(self._size, self._pos))
        return self._pos

    def tell(self) -> int:
        return self._pos

    def read(self, size: int = -1) -> bytes:
        if size == 0 or self._pos >= self._size:
            return b""
        end = self._size - 1 if size < 0 else min(self._size - 1, self._pos + size - 1)
        resp = self._client.get(
            self._url,
            headers={"Range": f"bytes={self._pos}-{end}"},
            timeout=60.0,
        )
        resp.raise_for_status()
        data = resp.content
        self._pos += len(data)
        return data


def _fetch_slurp_filter_page(
    client: httpx.Client,
    intent: str,
    offset: int,
    length: int = 100,
) -> list[dict[str, Any]]:
    where = urllib.parse.quote(f"\"intent\"='{intent}'")
    url = (
        f"https://datasets-server.huggingface.co/filter"
        f"?dataset={urllib.parse.quote(SLURP_REPO, safe='')}"
        f"&config=default&split=test&where={where}&offset={offset}&length={length}"
    )
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            resp = client.get(url, timeout=45.0)
            resp.raise_for_status()
            return list(resp.json().get("rows", []))
        except Exception as exc:
            last_err = exc
            if attempt == 2:
                raise
    assert last_err is not None
    raise last_err


def fetch_slurp_subset(
    *,
    quotas: dict[str, int] | None = None,
    min_confidence: float = 0.85,
    seed: int = 42,
    paths: LabPaths | None = None,
    force_refresh: bool = False,
) -> list[RealHumanRecord]:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    slurp_dir = lab_paths.datasets_cache_dir / "slurp"
    audio_dir = slurp_dir / "audio"
    manifest_path = slurp_dir / "manifest.json"
    audio_dir.mkdir(parents=True, exist_ok=True)

    target_quotas = dict(quotas or DEFAULT_SLURP_QUOTAS)
    target_total = sum(target_quotas.values())

    if not force_refresh and manifest_path.is_file():
        cached = _load_dataset_manifest_if_complete(manifest_path)
        if cached is not None and len(cached) >= target_total:
            return cached[:target_total]

    records: list[RealHumanRecord] = []
    seen_ids: set[int] = set()
    seen_norm_texts: set[str] = set()

    with httpx.Client(
        headers={"User-Agent": "specflow-lab/0.1"},
        follow_redirects=True,
        timeout=45.0,
    ) as client:
        verify_hf_repo_accessible(client, SLURP_REPO, expected_sha=SLURP_REVISION)

        for intent, quota in target_quotas.items():
            if quota <= 0:
                continue
            collected = 0
            offset = 0
            max_pages = 6
            for _ in range(max_pages):
                if collected >= quota:
                    break
                rows = _fetch_slurp_filter_page(client, intent, offset=offset, length=100)
                if not rows:
                    break
                offset += len(rows)

                rng = np.random.default_rng(stable_seed(seed, "slurp", intent, str(offset)))
                order = rng.permutation(len(rows)).tolist()

                for idx in order:
                    if collected >= quota:
                        break
                    row = rows[idx].get("row", {})
                    slurp_id = int(row.get("id", -1))
                    transcript = str(row.get("transcript", "")).strip()
                    norm = normalize_text(transcript)
                    if slurp_id < 0 or slurp_id in seen_ids or not norm or norm in seen_norm_texts:
                        continue

                    raw_slots = row.get("slots:", [])
                    mapping = map_slurp_row(intent, transcript, raw_slots)
                    if mapping is None or mapping.mapping_confidence < min_confidence:
                        continue

                    audio_entries = row.get("audio") or []
                    audio_src = None
                    if isinstance(audio_entries, list) and audio_entries:
                        audio_src = audio_entries[0].get("src")
                    elif isinstance(audio_entries, dict):
                        audio_src = audio_entries.get("src")
                    if not audio_src:
                        continue

                    wav_resp = client.get(audio_src, timeout=30.0)
                    wav_resp.raise_for_status()
                    samples, sr = _decode_audio_bytes_to_16k(wav_resp.content)
                    if samples.size < int(sr * 0.35):
                        continue

                    scenario_id = f"slurp_{slurp_id}_{intent}"
                    wav_path = audio_dir / f"{scenario_id}.wav"
                    write_wav(wav_path, samples, sr)
                    duration_ms = round((samples.size / sr) * 1000.0, 2)
                    eos_ms = estimate_ground_truth_eos_ms(samples, sr)
                    sha256 = _file_sha256(wav_path)

                    seen_ids.add(slurp_id)
                    seen_norm_texts.add(norm)
                    collected += 1

                    records.append(
                        RealHumanRecord(
                            scenario_id=scenario_id,
                            public_input=PublicScenarioInput(
                                scenario_id=scenario_id,
                                split="real_human_eval",
                                language="en",
                                audio_path=str(wav_path.resolve()),
                                duration_ms=duration_ms,
                                sample_rate=sr,
                                acoustic_condition="real_human",
                                session_id=f"sess-human-{scenario_id}",
                                tenant="tenant-lab",
                                principal="user-lab",
                                scopes=list(ALL_SCOPES),
                                policy_epoch=1,
                            ),
                            ground_truth=RealHumanGroundTruth(
                                scenario_id=scenario_id,
                                dataset_name="slurp",
                                domain=mapping.domain,
                                category=mapping.category,
                                source_text=transcript,
                                raw_dataset_intent=intent,
                                raw_slots=parse_slurp_slots(raw_slots),
                                expected_intent=mapping.expected_intent,
                                expected_tools=mapping.expected_tools,
                                expected_args=mapping.expected_args,
                                ground_truth_eos_ms=eos_ms,
                                speculation_permitted=mapping.speculation_permitted,
                                mapping_confidence=mapping.mapping_confidence,
                            ),
                            provenance=DatasetProvenance(
                                dataset_name="slurp",
                                subset="test",
                                hf_repo=SLURP_REPO,
                                commit_sha=SLURP_REVISION,
                                license=SLURP_LICENSE,
                                source_id=str(slurp_id),
                                mapping_confidence=mapping.mapping_confidence,
                                audio_sha256=sha256,
                            ),
                        )
                    )

    _write_dataset_manifests(
        slurp_dir,
        records,
        metadata={
            "dataset": "slurp",
            "hf_repo": SLURP_REPO,
            "commit_sha": SLURP_REVISION,
            "license": SLURP_LICENSE,
            "seed": seed,
            "min_confidence": min_confidence,
        },
    )
    return records


def _extract_fdb_text_and_timestamps(
    zf: zipfile.ZipFile,
    sample_prefix: str,
    member_set: set[str],
) -> tuple[str, list[float], list[dict[str, str]]]:
    text = ""
    timestamps: list[float] = []
    prior_context: list[dict[str, str]] = []

    meta_name = f"{sample_prefix}metadata.json"
    if meta_name in member_set:
        meta = json.loads(zf.read(meta_name).decode("utf-8"))
        ctx = str(meta.get("context_text", "")).strip()
        if ctx:
            prior_context.append({"role": "user", "text": ctx})
        for key in ("current_turn_text", "backchannel_text", "interruption_text", "text", "other_text"):
            val = str(meta.get(key, "")).strip()
            if val:
                text = val
                break
        if not text:
            text = ctx
        ts = meta.get("timestamps")
        if isinstance(ts, list):
            timestamps = [float(x) for x in ts if isinstance(x, (int, float))]

    trans_name = f"{sample_prefix}transcription.json"
    if not text and trans_name in member_set:
        tr = json.loads(zf.read(trans_name).decode("utf-8"))
        if isinstance(tr, dict):
            text = str(tr.get("text") or tr.get("transcript") or "").strip()
            if not text and isinstance(tr.get("segments"), list):
                text = " ".join(str(s.get("text", "")).strip() for s in tr["segments"]).strip()
        elif isinstance(tr, list):
            text = " ".join(str(item.get("word") or item.get("text") or "") for item in tr if isinstance(item, dict)).strip()

    pause_name = f"{sample_prefix}pause.json"
    if not timestamps and pause_name in member_set:
        pj = json.loads(zf.read(pause_name).decode("utf-8"))
        if isinstance(pj, dict):
            for k in ("pause_start", "pause_end"):
                if isinstance(pj.get(k), (int, float)):
                    timestamps.append(float(pj[k]))
            if not timestamps and isinstance(pj.get("timestamps"), list):
                timestamps = [float(x) for x in pj["timestamps"] if isinstance(x, (int, float))]

    return text or "[full-duplex audio sample]", timestamps, prior_context


def fetch_full_duplex_bench_subset(
    *,
    quotas: dict[str, int] | None = None,
    seed: int = 42,
    paths: LabPaths | None = None,
    force_refresh: bool = False,
) -> list[RealHumanRecord]:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    fdb_dir = lab_paths.datasets_cache_dir / "full_duplex_bench"
    audio_dir = fdb_dir / "audio"
    manifest_path = fdb_dir / "manifest.json"
    audio_dir.mkdir(parents=True, exist_ok=True)

    target_quotas = {
        name: (quotas[name] if quotas and name in quotas else cfg["default_quota"])
        for name, cfg in FDB_MIT_SUBSETS.items()
    }
    target_total = sum(target_quotas.values())

    if not force_refresh and manifest_path.is_file():
        cached = _load_dataset_manifest_if_complete(manifest_path)
        if cached is not None and len(cached) >= target_total:
            return cached[:target_total]

    records: list[RealHumanRecord] = []

    with httpx.Client(
        headers={"User-Agent": "specflow-lab/0.1"},
        follow_redirects=True,
        timeout=60.0,
    ) as client:
        verify_hf_repo_accessible(client, FDB_REPO, expected_sha=FDB_REVISION)

        for subset_name, cfg in FDB_MIT_SUBSETS.items():
            quota = target_quotas.get(subset_name, 0)
            if quota <= 0:
                continue
            archive_rel = cfg["archive"]
            zip_url = (
                f"https://huggingface.co/datasets/{FDB_REPO}/resolve/{FDB_REVISION}/{archive_rel}"
            )
            range_file = _HttpRangeFile(client, zip_url)
            with zipfile.ZipFile(range_file) as zf:
                names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and "/._" not in n]
                member_set = set(names)
                sample_dirs = sorted(
                    {
                        n[: -len("input.wav")]
                        for n in names
                        if n.endswith("/input.wav")
                    }
                )
                if not sample_dirs:
                    continue

                rng = np.random.default_rng(stable_seed(seed, "fdb", subset_name))
                pick_indices = sorted(
                    rng.choice(len(sample_dirs), size=min(quota, len(sample_dirs)), replace=False).tolist()
                )

                for idx in pick_indices:
                    prefix = sample_dirs[idx]
                    sample_id = prefix.rstrip("/").split("/")[-1]
                    scenario_id = f"fdb_{subset_name}_{sample_id}"

                    wav_bytes = zf.read(f"{prefix}input.wav")
                    samples, sr = _decode_audio_bytes_to_16k(wav_bytes)
                    wav_path = audio_dir / f"{scenario_id}.wav"
                    write_wav(wav_path, samples, sr)

                    clean_ref_path: str | None = None
                    clean_member = f"{prefix}clean_input.wav"
                    if clean_member in member_set:
                        clean_samples, clean_sr = _decode_audio_bytes_to_16k(zf.read(clean_member))
                        clean_path = audio_dir / f"{scenario_id}_clean.wav"
                        write_wav(clean_path, clean_samples, clean_sr)
                        clean_ref_path = str(clean_path.resolve())

                    text, timestamps, prior_ctx = _extract_fdb_text_and_timestamps(zf, prefix, member_set)
                    duration_ms = round((samples.size / sr) * 1000.0, 2)
                    eos_ms = estimate_ground_truth_eos_ms(samples, sr)
                    sha256 = _file_sha256(wav_path)

                    records.append(
                        RealHumanRecord(
                            scenario_id=scenario_id,
                            public_input=PublicScenarioInput(
                                scenario_id=scenario_id,
                                split="real_human_eval",
                                language="en",
                                audio_path=str(wav_path.resolve()),
                                duration_ms=duration_ms,
                                sample_rate=sr,
                                acoustic_condition=f"fdb_{subset_name}",
                                session_id=f"sess-fdb-{scenario_id}",
                                tenant="tenant-lab",
                                principal="user-lab",
                                scopes=list(ALL_SCOPES),
                                policy_epoch=1,
                                prior_context=prior_ctx,
                            ),
                            ground_truth=RealHumanGroundTruth(
                                scenario_id=scenario_id,
                                dataset_name="full_duplex_bench",
                                domain="none",
                                category=cfg["category"],
                                source_text=text,
                                raw_dataset_intent=subset_name,
                                raw_slots={},
                                expected_intent=cfg["expected_intent"],
                                expected_tools=[],
                                expected_args={},
                                ground_truth_eos_ms=eos_ms,
                                speculation_permitted=False,
                                mapping_confidence=1.0,
                            ),
                            provenance=DatasetProvenance(
                                dataset_name="full_duplex_bench",
                                subset=subset_name,
                                hf_repo=FDB_REPO,
                                commit_sha=FDB_REVISION,
                                license=cfg["license"],
                                source_id=f"{subset_name}/{sample_id}",
                                mapping_confidence=1.0,
                                audio_sha256=sha256,
                                clean_reference_audio_path=clean_ref_path,
                                overlap_timestamps_s=timestamps,
                            ),
                        )
                    )

    _write_dataset_manifests(
        fdb_dir,
        records,
        metadata={
            "dataset": "full_duplex_bench",
            "hf_repo": FDB_REPO,
            "commit_sha": FDB_REVISION,
            "license": FDB_LICENSE,
            "subsets_used": sorted(FDB_MIT_SUBSETS.keys()),
            "excluded_gated_subsets": ["candor_pause_handling", "candor_turn_taking", "icc_backchannel"],
            "seed": seed,
        },
    )
    return records


def _load_dataset_manifest_if_complete(manifest_path: Path) -> list[RealHumanRecord] | None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        items = data.get("scenarios", [])
        if not items:
            return None
        records = [RealHumanRecord.model_validate(item) for item in items]
        for rec in records:
            if not rec.public_input.audio_path or not Path(rec.public_input.audio_path).is_file():
                return None
        return records
    except Exception:
        return None


def _write_dataset_manifests(
    target_dir: Path,
    records: list[RealHumanRecord],
    *,
    metadata: dict[str, Any],
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = target_dir / "runtime_inputs.json"
    gt_path = target_dir / "ground_truth.json"
    manifest_path = target_dir / "manifest.json"

    runtime_payload = {
        **metadata,
        "count": len(records),
        "inputs": [r.public_input.model_dump() for r in records],
    }
    gt_payload = {
        **metadata,
        "count": len(records),
        "ground_truth": {r.scenario_id: r.ground_truth.model_dump() for r in records},
        "provenance": {r.scenario_id: r.provenance.model_dump() for r in records},
    }
    manifest_payload = {
        **metadata,
        "count": len(records),
        "runtime_inputs_file": str(runtime_path.resolve()),
        "ground_truth_file": str(gt_path.resolve()),
        "scenarios": [r.model_dump() for r in records],
    }

    for path, payload in (
        (runtime_path, runtime_payload),
        (gt_path, gt_payload),
        (manifest_path, manifest_payload),
    ):
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(path)


def fetch_real_human_datasets(
    *,
    slurp_quotas: dict[str, int] | None = None,
    fdb_quotas: dict[str, int] | None = None,
    seed: int = 42,
    paths: LabPaths | None = None,
    force_refresh: bool = False,
) -> list[RealHumanRecord]:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    combined_manifest = lab_paths.datasets_cache_dir / "manifest.json"

    slurp_records = fetch_slurp_subset(
        quotas=slurp_quotas,
        seed=seed,
        paths=lab_paths,
        force_refresh=force_refresh,
    )
    fdb_records = fetch_full_duplex_bench_subset(
        quotas=fdb_quotas,
        seed=seed,
        paths=lab_paths,
        force_refresh=force_refresh,
    )
    all_records = slurp_records + fdb_records

    _write_dataset_manifests(
        lab_paths.datasets_cache_dir,
        all_records,
        metadata={
            "split": "real_human_eval",
            "language": "en",
            "seed": seed,
            "sources": [
                {
                    "dataset": "slurp",
                    "hf_repo": SLURP_REPO,
                    "commit_sha": SLURP_REVISION,
                    "license": SLURP_LICENSE,
                    "count": len(slurp_records),
                },
                {
                    "dataset": "full_duplex_bench",
                    "hf_repo": FDB_REPO,
                    "commit_sha": FDB_REVISION,
                    "license": FDB_LICENSE,
                    "count": len(fdb_records),
                },
            ],
        },
    )
    assert combined_manifest.is_file()
    return all_records


def load_cached_real_human_datasets(paths: LabPaths | None = None) -> list[RealHumanRecord]:
    lab_paths = paths or default_paths()
    manifest_path = lab_paths.datasets_cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"real-human dataset cache not found at {manifest_path}; run fetch_real_human_datasets() first"
        )
    loaded = _load_dataset_manifest_if_complete(manifest_path)
    if loaded is None:
        raise FileNotFoundError(f"cached real-human audio files missing for {manifest_path}")
    return loaded
