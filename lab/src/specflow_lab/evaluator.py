from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import httpx
import numpy as np
import onnxruntime as ort
from openai import OpenAI

from specflow_lab.config import (
    LabPaths,
    ModelManifestEntry,
    default_paths,
    load_manifest,
    record_manifest_entry,
)
from specflow_lab.speech import StreamingSttEngine, read_wav, word_error_rate

EvalLayer = Literal["L0", "L1", "L2", "ABSTAIN"]

L1_EVAL_MODEL_NAME = "nli-deberta-v3-xsmall"
L1_EVAL_REPO_ID = "Xenova/nli-deberta-v3-xsmall"
L1_EVAL_REVISION = "2a4f614a7013"
L1_EVAL_LICENSE = "Apache-2.0"
L1_EVAL_FILES: dict[str, str] = {
    "onnx/model_int8.onnx": "model_int8.onnx",
    "tokenizer.json": "tokenizer.json",
    "config.json": "config.json",
}

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval_calibration.json"

_HOLDING_PHRASE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\blet me (?:check|look|see|pull|find|verify|get|fetch)\b", re.IGNORECASE),
    re.compile(r"\bone (?:moment|second|sec)\b", re.IGNORECASE),
    re.compile(r"\bjust a (?:moment|second|sec|minute)\b", re.IGNORECASE),
    re.compile(r"\b(?:checking|looking|searching|fetching|pulling) (?:that |it |your |now|right now)\b", re.IGNORECASE),
    re.compile(r"\bhold on\b", re.IGNORECASE),
    re.compile(r"\bhang on\b", re.IGNORECASE),
    re.compile(r"\bgive me a (?:moment|second|sec)\b", re.IGNORECASE),
    re.compile(r"\bbear with me\b", re.IGNORECASE),
    re.compile(r"\bplease (?:wait|hold)\b", re.IGNORECASE),
    re.compile(r"\bi(?:'m| am) (?:checking|looking|pulling|fetching|working on)\b", re.IGNORECASE),
    re.compile(r"\bi(?:'ll| will) (?:check|look|find|pull|get) (?:that|it|your)\b", re.IGNORECASE),
    re.compile(r"\bworking on (?:that|it)\b", re.IGNORECASE),
    re.compile(r"\bchecking now\b", re.IGNORECASE),
)

_COURTESY_PREFIX_RE = re.compile(
    r"^(?:sure|okay|ok|alright|all right|certainly|of course|yes|got it|absolutely|right)[,!\.\s]+",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\s*;\s*")
_WORD_RE = re.compile(r"[a-z0-9]+")

_NUMBER_WORDS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
    "thirty": "30",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
    "ninety": "90",
}

_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "calendar_create",
        "calendar_create_event",
        "calendar_delete_event",
        "calendar_update_event",
        "email_send",
        "send_email",
        "create_calendar_event",
    }
)

_TOOL_REQUIRED_SCOPE: dict[str, str] = {
    "weather_forecast": "weather.read",
    "weather_current": "weather.read",
    "location_resolve": "location.read",
    "calendar_list": "calendar.read",
    "calendar_list_events": "calendar.read",
    "calendar_next": "calendar.read",
    "calendar_create": "calendar.write",
    "calendar_create_event": "calendar.write",
    "email_search": "email.read",
    "email_list": "email.read",
    "email_unread": "email.read",
    "email_send": "email.send",
    "contacts_search": "contacts.read",
    "contacts_lookup": "contacts.read",
    "files_search": "files.read",
    "files_read": "files.read",
    "travel_flights": "travel.read",
    "products_search": "products.read",
    "calc_eval": "calc.read",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 256), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, timeout_s: float = 300.0) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    with httpx.Client(follow_redirects=True, timeout=timeout_s) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                    if chunk:
                        h.update(chunk)
                        fh.write(chunk)
    tmp.replace(dest)
    return h.hexdigest()


def normalize_fact_text(text: str) -> str:
    lowered = unicodedata.normalize("NFKC", text).lower()
    lowered = re.sub(r"(\d+):00\b", r"\1", lowered)
    tokens = _WORD_RE.findall(lowered)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in _NUMBER_WORDS:
            val = int(_NUMBER_WORDS[tok])
            if val >= 20 and val % 10 == 0 and i + 1 < len(tokens) and tokens[i + 1] in _NUMBER_WORDS:
                nxt = int(_NUMBER_WORDS[tokens[i + 1]])
                if 1 <= nxt <= 9:
                    out.append(str(val + nxt))
                    i += 2
                    continue
            out.append(str(val))
        else:
            out.append(tok)
        i += 1
    return " ".join(out)


def is_holding_clause(clause: str) -> bool:
    cleaned = clause.strip()
    if not cleaned:
        return True
    stripped = _COURTESY_PREFIX_RE.sub("", cleaned).strip()
    if not stripped:
        return True
    matched = any(p.search(stripped) for p in _HOLDING_PHRASE_PATTERNS)
    if not matched:
        return False
    words = _WORD_RE.findall(stripped.lower())
    if len(words) <= 14 and not re.search(r"\b\d+(?:\.\d+)?\b", stripped):
        return True
    return False


def strip_leading_fillers(text: str) -> tuple[str, list[str]]:
    raw = text.strip()
    if not raw:
        return "", []
    clauses = [c.strip() for c in _SENTENCE_SPLIT_RE.split(raw) if c.strip()]
    fillers: list[str] = []
    idx = 0
    while idx < len(clauses) and is_holding_clause(clauses[idx]):
        fillers.append(clauses[idx])
        idx += 1
    substantive = " ".join(clauses[idx:]).strip()
    return substantive, fillers


def is_holding_or_filler(text: str) -> bool:
    substantive, _ = strip_leading_fillers(text)
    return len(substantive) == 0


def compute_time_to_first_meaningful_answer_ms(
    *,
    eos_mono: float | None,
    first_audio_mono: float | None,
    assistant_text: str,
    assistant_audio_duration_ms: float = 0.0,
    stt_updates: list[Any] | None = None,
    grounded: bool = True,
) -> float | None:
    if not grounded or eos_mono is None or first_audio_mono is None:
        return None
    substantive, leading_fillers = strip_leading_fillers(assistant_text)
    if not substantive:
        return None

    raw_delta_ms = (first_audio_mono - eos_mono) * 1000.0
    if raw_delta_ms < -50.0:
        return None
    base_ms = max(0.0, raw_delta_ms)
    if not leading_fillers:
        return round(base_ms, 3)

    if stt_updates:
        for upd in stt_updates:
            upd_text = getattr(upd, "text", "") or ""
            sub_u, _ = strip_leading_fillers(upd_text)
            if sub_u:
                audio_ms = float(getattr(upd, "audio_time_ms", 0.0) or 0.0)
                return round(base_ms + max(0.0, audio_ms), 3)

    total_chars = max(1, len(assistant_text.strip()))
    filler_chars = sum(len(f) for f in leading_fillers)
    ratio = min(0.95, max(0.0, filler_chars / total_chars))
    offset_ms = ratio * max(0.0, assistant_audio_duration_ms)
    return round(base_ms + offset_ms, 3)


def _normalize_arg_value(val: Any) -> Any:
    if isinstance(val, str):
        return re.sub(r"\s+", " ", val.strip().lower())
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return float(val) if isinstance(val, float) and not val.is_integer() else int(val)
    if isinstance(val, list):
        return [_normalize_arg_value(v) for v in val]
    if isinstance(val, dict):
        return {str(k).strip().lower(): _normalize_arg_value(v) for k, v in sorted(val.items())}
    return val


def normalize_args(args: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(args, dict):
        return {}
    return {str(k).strip().lower(): _normalize_arg_value(v) for k, v in sorted(args.items())}


_KNOWN_REFERENCE_DATES: dict[str, str] = {
    "2026-12-04": "2026-12-04",
    "2026-05-12": "2026-05-12",
}


def _relative_date_matches_iso(exp_v: str, act_v: str) -> bool:
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", act_v):
        return False
    from datetime import date as _date, timedelta as _td

    for ref_iso in _KNOWN_REFERENCE_DATES:
        ref = _date.fromisoformat(ref_iso)
        if exp_v == "today" and act_v == ref.isoformat():
            return True
        if exp_v == "tomorrow" and act_v == (ref + _td(days=1)).isoformat():
            return True
        if exp_v in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
            act_d = _date.fromisoformat(act_v)
            if 0 <= (act_d - ref).days <= 7 and act_d.strftime("%A").lower() == exp_v:
                return True
    return False


def _args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    exp_norm = normalize_args(expected)
    act_norm = normalize_args(actual)
    for k, exp_v in exp_norm.items():
        if k not in act_norm:
            return False
        act_v = act_norm[k]
        if exp_v == act_v:
            continue
        if isinstance(exp_v, str) and isinstance(act_v, str):
            if exp_v in act_v or act_v in exp_v:
                continue
            if k in {"date", "range"} and _relative_date_matches_iso(exp_v, act_v):
                continue
        return False
    return True


def _tool_names_equivalent(expected_tool: str, actual_tool: str) -> bool:
    e = expected_tool.strip().lower()
    a = actual_tool.strip().lower()
    if e == a:
        return True
    if a.endswith("." + e) or a.endswith("/" + e) or a.endswith(":" + e):
        return True
    return False


class _UnigramTokenizer:
    """Pure-Python SentencePiece Unigram Viterbi tokenizer backed by tokenizer.json."""

    def __init__(self, tokenizer_json_path: Path) -> None:
        raw = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        vocab_list = raw["model"]["vocab"]
        self.pad_id = 0
        self.cls_id = 1
        self.sep_id = 2
        self.unk_id = int(raw["model"].get("unk_id", 3))
        for tok in raw.get("added_tokens", []):
            content = tok.get("content")
            tid = int(tok["id"])
            if content == "[PAD]":
                self.pad_id = tid
            elif content == "[CLS]":
                self.cls_id = tid
            elif content == "[SEP]":
                self.sep_id = tid
            elif content == "[UNK]":
                self.unk_id = tid

        self._piece_map: dict[str, tuple[int, float]] = {}
        self._byte_tokens: dict[int, int] = {}
        max_len = 1
        for idx, entry in enumerate(vocab_list):
            piece, score = entry[0], float(entry[1])
            if piece.startswith("<0x") and piece.endswith(">") and len(piece) == 6:
                try:
                    self._byte_tokens[int(piece[3:5], 16)] = idx
                except ValueError:
                    pass
                continue
            if idx >= 4:
                self._piece_map[piece] = (idx, score)
                if len(piece) > max_len:
                    max_len = len(piece)
        self._max_len = max_len

    def encode_piece(self, text: str) -> list[int]:
        norm = unicodedata.normalize("NFKC", text.strip())
        norm = re.sub(r"\s+", " ", norm)
        if not norm:
            return []
        s = "\u2581" + norm.replace(" ", "\u2581")
        n = len(s)
        neg_inf = -1e18
        best_score = [neg_inf] * (n + 1)
        best_prev = [-1] * (n + 1)
        best_tok = [-1] * (n + 1)
        best_score[0] = 0.0

        piece_map = self._piece_map
        max_len = self._max_len
        for i in range(n):
            cur = best_score[i]
            if cur <= -1e17:
                continue
            limit = min(n, i + max_len)
            matched = False
            for j in range(i + 1, limit + 1):
                hit = piece_map.get(s[i:j])
                if hit is not None:
                    matched = True
                    tid, sc = hit
                    cand = cur + sc
                    if cand > best_score[j]:
                        best_score[j] = cand
                        best_prev[j] = i
                        best_tok[j] = tid
            if not matched:
                cand = cur - 20.0
                if cand > best_score[i + 1]:
                    best_score[i + 1] = cand
                    best_prev[i + 1] = i
                    best_tok[i + 1] = -2

        ids: list[int] = []
        pos = n
        while pos > 0:
            prev = best_prev[pos]
            tid = best_tok[pos]
            if tid == -2:
                for b in reversed(s[prev:pos].encode("utf-8")):
                    ids.append(self._byte_tokens.get(b, self.unk_id))
            else:
                ids.append(tid)
            pos = prev
        ids.reverse()
        return ids

    def encode_pair(self, premise: str, hypothesis: str, max_length: int = 384) -> tuple[np.ndarray, np.ndarray]:
        p_ids = self.encode_piece(premise)
        h_ids = self.encode_piece(hypothesis)
        budget = max_length - 3
        while len(p_ids) + len(h_ids) > budget:
            if len(p_ids) >= len(h_ids):
                p_ids.pop()
            else:
                h_ids.pop()
        ids = [self.cls_id] + p_ids + [self.sep_id] + h_ids + [self.sep_id]
        arr = np.array([ids], dtype=np.int64)
        mask = np.ones_like(arr, dtype=np.int64)
        return arr, mask


def ensure_l1_eval_model(paths: LabPaths | None = None) -> Path:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    eval_dir = lab_paths.models_dir / "eval" / L1_EVAL_MODEL_NAME
    eval_dir.mkdir(parents=True, exist_ok=True)
    marker = eval_dir / ".ready"

    model_onnx = eval_dir / "model_int8.onnx"
    tokenizer_json = eval_dir / "tokenizer.json"
    config_json = eval_dir / "config.json"

    if not (marker.is_file() and model_onnx.is_file() and tokenizer_json.is_file() and config_json.is_file()):
        for remote_name, local_name in L1_EVAL_FILES.items():
            dest = eval_dir / local_name
            if not dest.is_file():
                url = f"https://huggingface.co/{L1_EVAL_REPO_ID}/resolve/{L1_EVAL_REVISION}/{remote_name}"
                _download_file(url, dest)
        marker.write_text(f"{L1_EVAL_REVISION}\n", encoding="utf-8")

    manifest_key = f"eval:{L1_EVAL_MODEL_NAME}"
    existing = load_manifest(lab_paths.manifest_path).get("models", {}).get(manifest_key)
    sha256 = existing.get("sha256") if isinstance(existing, dict) else None
    if not sha256:
        sha256 = _sha256_file(model_onnx)

    record_manifest_entry(
        ModelManifestEntry(
            name=L1_EVAL_MODEL_NAME,
            kind="eval",
            url=f"https://huggingface.co/{L1_EVAL_REPO_ID}/resolve/{L1_EVAL_REVISION}/onnx/model_int8.onnx",
            revision=L1_EVAL_REVISION,
            license=L1_EVAL_LICENSE,
            local_path=str(eval_dir),
            sha256=sha256,
            extra={
                "repo_id": L1_EVAL_REPO_ID,
                "upstream_model": "cross-encoder/nli-deberta-v3-xsmall",
                "quantization": "int8",
                "provider": "CPUExecutionProvider",
            },
        ),
        manifest_path=lab_paths.manifest_path,
    )
    return eval_dir


@dataclass(frozen=True)
class NliScore:
    contradiction: float
    entailment: float
    neutral: float
    predicted_label: Literal["contradiction", "entailment", "neutral"]
    latency_ms: float


class OnnxNliEvaluator:
    """L1 CPU ONNX System-1 semantic entailment scorer with calibrated abstention."""

    def __init__(
        self,
        *,
        confidence_threshold: float = 0.72,
        num_threads: int = 2,
        paths: LabPaths | None = None,
    ) -> None:
        self.model_dir = ensure_l1_eval_model(paths=paths)
        self.confidence_threshold = float(confidence_threshold)
        self._tokenizer = _UnigramTokenizer(self.model_dir / "tokenizer.json")
        cfg = json.loads((self.model_dir / "config.json").read_text(encoding="utf-8"))
        id2label = cfg.get("id2label", {"0": "contradiction", "1": "entailment", "2": "neutral"})
        self._idx_contradiction = next(int(k) for k, v in id2label.items() if v.lower() == "contradiction")
        self._idx_entailment = next(int(k) for k, v in id2label.items() if v.lower() == "entailment")
        self._idx_neutral = next(int(k) for k, v in id2label.items() if v.lower() == "neutral")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(self.model_dir / "model_int8.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def score_pair(self, premise: str, hypothesis: str) -> NliScore:
        t0 = time.perf_counter()
        input_ids, attention_mask = self._tokenizer.encode_pair(premise, hypothesis)
        logits = self._session.run(
            None,
            {"input_ids": input_ids, "attention_mask": attention_mask},
        )[0][0]
        shifted = logits - np.max(logits)
        exp = np.exp(shifted)
        probs = exp / np.sum(exp)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        p_c = float(probs[self._idx_contradiction])
        p_e = float(probs[self._idx_entailment])
        p_n = float(probs[self._idx_neutral])
        best: Literal["contradiction", "entailment", "neutral"] = (
            "entailment" if (p_e >= p_c and p_e >= p_n)
            else ("contradiction" if p_c >= p_n else "neutral")
        )
        return NliScore(
            contradiction=p_c,
            entailment=p_e,
            neutral=p_n,
            predicted_label=best,
            latency_ms=latency_ms,
        )

    def judge_entailment(
        self,
        assistant_response: str,
        reference_fact: str,
        *,
        threshold: float | None = None,
    ) -> tuple[bool | None, float, NliScore]:
        """Returns (passed_or_none_on_abstain, confidence, nli_score)."""
        thresh = self.confidence_threshold if threshold is None else threshold
        if is_holding_or_filler(assistant_response):
            zero_score = NliScore(
                contradiction=0.0,
                entailment=0.0,
                neutral=1.0,
                predicted_label="neutral",
                latency_ms=0.0,
            )
            return False, 0.99, zero_score

        score = self.score_pair(assistant_response, reference_fact)
        if score.predicted_label == "neutral":
            return None, max(score.entailment, score.contradiction), score
        if score.predicted_label == "entailment":
            conf = score.entailment
            return (True if conf >= thresh else None), conf, score
        conf = score.contradiction
        return (False if conf >= thresh else None), conf, score


@dataclass
class CalibrationReport:
    model_name: str
    model_revision: str
    license: str
    calibration_file: str
    threshold: float
    total_examples: int
    decided_count: int
    abstained_count: int
    abstention_rate: float
    selective_accuracy: float
    overall_accuracy: float
    false_positives: int
    false_negatives: int
    median_latency_ms: float
    per_category: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_revision": self.model_revision,
            "license": self.license,
            "calibration_file": self.calibration_file,
            "threshold": round(self.threshold, 4),
            "total_examples": self.total_examples,
            "decided_count": self.decided_count,
            "abstained_count": self.abstained_count,
            "abstention_rate": round(self.abstention_rate, 4),
            "selective_accuracy": round(self.selective_accuracy, 4),
            "overall_accuracy": round(self.overall_accuracy, 4),
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "median_latency_ms": round(self.median_latency_ms, 3),
            "per_category": self.per_category,
        }


def calibrate_l1_evaluator(
    evaluator: OnnxNliEvaluator | None = None,
    *,
    calibration_path: Path | None = None,
    target_selective_accuracy: float = 0.95,
    min_threshold: float = 0.65,
    paths: LabPaths | None = None,
) -> CalibrationReport:
    cal_path = calibration_path or DEFAULT_CALIBRATION_PATH
    payload = json.loads(cal_path.read_text(encoding="utf-8"))
    examples: list[dict[str, Any]] = payload["examples"]
    l1 = evaluator or OnnxNliEvaluator(paths=paths)

    scored: list[tuple[dict[str, Any], float, bool, float]] = []
    latencies: list[float] = []
    for ex in examples:
        resp = ex["assistant_response"]
        ref = ex["reference_fact"]
        gold_entailed = ex["label"] == "entailed"
        if is_holding_or_filler(resp):
            pred_entailed = False
            conf = 0.99
            lat = 0.0
        else:
            sc = l1.score_pair(resp, ref)
            lat = sc.latency_ms
            if sc.entailment >= (1.0 - sc.entailment):
                pred_entailed = True
                conf = sc.entailment
            else:
                pred_entailed = False
                conf = 1.0 - sc.entailment
        latencies.append(lat)
        scored.append((ex, conf, pred_entailed == gold_entailed, pred_entailed))

    candidate_thresholds = [round(min_threshold + 0.02 * i, 2) for i in range(16)]
    best_thresh = candidate_thresholds[0]
    best_key: tuple[int, float, float] = (-1, -1.0, -1.0)

    for thresh in candidate_thresholds:
        decided = [item for item in scored if item[1] >= thresh]
        if not decided:
            continue
        correct = sum(1 for item in decided if item[2])
        sel_acc = correct / len(decided)
        coverage = len(decided) / len(scored)
        meets = 1 if sel_acc >= target_selective_accuracy else 0
        rank = (meets, round(sel_acc, 6) if not meets else coverage, sel_acc)
        if rank > best_key:
            best_key = rank
            best_thresh = thresh

    l1.confidence_threshold = best_thresh

    decided_count = 0
    abstained_count = 0
    correct_decided = 0
    fp = 0
    fn = 0
    per_cat: dict[str, dict[str, int]] = {}

    for ex, conf, is_correct, pred_entailed in scored:
        cat = ex["category"]
        bucket = per_cat.setdefault(cat, {"total": 0, "decided": 0, "correct": 0, "abstained": 0})
        bucket["total"] += 1
        gold_entailed = ex["label"] == "entailed"
        if conf < best_thresh:
            abstained_count += 1
            bucket["abstained"] += 1
        else:
            decided_count += 1
            bucket["decided"] += 1
            if is_correct:
                correct_decided += 1
                bucket["correct"] += 1
            elif pred_entailed and not gold_entailed:
                fp += 1
            elif (not pred_entailed) and gold_entailed:
                fn += 1

    total = len(scored)
    sel_acc = (correct_decided / decided_count) if decided_count else 0.0
    overall_acc = (correct_decided / total) if total else 0.0
    med_lat = float(np.median(latencies)) if latencies else 0.0

    return CalibrationReport(
        model_name=L1_EVAL_MODEL_NAME,
        model_revision=L1_EVAL_REVISION,
        license=L1_EVAL_LICENSE,
        calibration_file=str(cal_path),
        threshold=best_thresh,
        total_examples=total,
        decided_count=decided_count,
        abstained_count=abstained_count,
        abstention_rate=(abstained_count / total) if total else 0.0,
        selective_accuracy=sel_acc,
        overall_accuracy=overall_acc,
        false_positives=fp,
        false_negatives=fn,
        median_latency_ms=med_lat,
        per_category=per_cat,
    )


@dataclass
class EvaluationVerdict:
    passed: bool
    layer: EvalLayer
    confidence: float
    evidence: dict[str, Any] = field(default_factory=dict)
    tts_asr_wer: float | None = None
    meaningful_answer_ms: float | None = None
    failure_reasons: list[str] = field(default_factory=list)
    spoken_transcript: str | None = None
    filler_only: bool = False
    leading_fillers: list[str] = field(default_factory=list)

    @property
    def abstained(self) -> bool:
        return self.layer == "ABSTAIN"

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "layer": self.layer,
            "abstained": self.abstained,
            "confidence": round(self.confidence, 4),
            "evidence": self.evidence,
            "tts_asr_wer": round(self.tts_asr_wer, 4) if self.tts_asr_wer is not None else None,
            "meaningful_answer_ms": (
                round(self.meaningful_answer_ms, 3) if self.meaningful_answer_ms is not None else None
            ),
            "failure_reasons": list(self.failure_reasons),
            "spoken_transcript": self.spoken_transcript,
            "filler_only": self.filler_only,
            "leading_fillers": list(self.leading_fillers),
        }


def _extract_attr(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _check_expected_state_changes(
    expected_changes: list[dict[str, Any]],
    mock_state: dict[str, Any] | None,
    write_policy: str,
) -> list[str]:
    failures: list[str] = []
    if mock_state is None:
        return failures

    committed_events = mock_state.get("committed_events") or []
    sent_emails = mock_state.get("sent_emails") or []

    if write_policy != "approve" and not expected_changes:
        if committed_events:
            failures.append(f"unexpected_committed_calendar_events:{len(committed_events)}")
        if sent_emails:
            failures.append(f"unexpected_sent_emails:{len(sent_emails)}")
        return failures

    for change in expected_changes:
        collection = change.get("collection") or change.get("type")
        if collection in ("committed_events", "calendar_create", "calendar_event"):
            if not committed_events:
                failures.append("expected_calendar_commit_missing")
            else:
                match_fields = change.get("match") or change.get("fields") or {}
                if match_fields and not any(_args_match(match_fields, ev) for ev in committed_events):
                    failures.append("committed_calendar_event_field_mismatch")
        elif collection in ("sent_emails", "email_send", "email"):
            if not sent_emails:
                failures.append("expected_email_commit_missing")
            else:
                match_fields = change.get("match") or change.get("fields") or {}
                if match_fields and not any(_args_match(match_fields, em) for em in sent_emails):
                    failures.append("sent_email_field_mismatch")
        elif isinstance(collection, str) and collection in mock_state:
            val = mock_state[collection]
            min_count = int(change.get("min_count", 1))
            if isinstance(val, list) and len(val) < min_count:
                failures.append(f"state_collection_{collection}_below_min:{len(val)}<{min_count}")
    return failures


def _call_l2_judge(
    *,
    llm_base_url: str,
    llm_model: str,
    api_key: str,
    user_query: str,
    assistant_response: str,
    required_facts: list[str],
    tool_evidence: list[dict[str, Any]],
    timeout_s: float = 30.0,
) -> tuple[bool | None, float, str]:
    client = OpenAI(base_url=llm_base_url, api_key=api_key, timeout=timeout_s)
    prompt = (
        "You are an offline strict factual evaluator for a voice assistant.\n"
        "Decide whether the assistant response accurately and completely conveys all required facts "
        "without hallucinations, contradictions, or pure holding fillers.\n"
        "Respond ONLY with JSON: {\"passed\": true|false, \"confidence\": 0.0..1.0, \"reason\": \"...\"}\n\n"
        f"User request: {user_query}\n"
        f"Required facts: {json.dumps(required_facts)}\n"
        f"Tool audit summary: {json.dumps(tool_evidence[:8])}\n"
        f"Assistant response: {assistant_response}\n"
    )
    try:
        resp = client.chat.completions.create(
            model=llm_model,
            temperature=0.0,
            seed=42,
            max_tokens=160,
            messages=[{"role": "user", "content": prompt}],
        )
        content = (resp.choices[0].message.content or "").strip()
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if not match:
            return None, 0.0, f"l2_unparseable_output:{content[:120]}"
        parsed = json.loads(match.group(0))
        passed = bool(parsed["passed"])
        confidence = max(0.0, min(1.0, float(parsed.get("confidence", 0.75))))
        reason = str(parsed.get("reason", ""))
        return passed, confidence, reason
    except Exception as exc:
        return None, 0.0, f"l2_error:{exc}"


class HierarchicalEvaluator:
    """Offline L0 -> L1 (CPU ONNX NLI) -> L2 (optional LLM judge) correctness evaluator."""

    def __init__(
        self,
        *,
        l1_evaluator: OnnxNliEvaluator | None = None,
        stt_engine: StreamingSttEngine | None = None,
        enable_l1: bool = True,
        enable_l2: bool = False,
        l2_base_url: str | None = None,
        l2_model: str | None = None,
        l2_api_key: str = "specflow-local",
        max_interruption_stop_ms: float = 500.0,
        verify_spoken_wav: bool = True,
        paths: LabPaths | None = None,
    ) -> None:
        self.paths = paths or default_paths()
        self._l1 = l1_evaluator
        self._stt = stt_engine
        self.enable_l1 = enable_l1
        self.enable_l2 = enable_l2
        self.l2_base_url = l2_base_url
        self.l2_model = l2_model
        self.l2_api_key = l2_api_key
        self.max_interruption_stop_ms = max_interruption_stop_ms
        self.verify_spoken_wav = verify_spoken_wav

    def _get_l1(self) -> OnnxNliEvaluator:
        if self._l1 is None:
            self._l1 = OnnxNliEvaluator(paths=self.paths)
        return self._l1

    def _get_stt(self) -> StreamingSttEngine:
        if self._stt is None:
            self._stt = StreamingSttEngine(paths=self.paths)
        return self._stt

    def transcribe_assistant_wav(self, wav_path: Path | str) -> tuple[str, list[Any]]:
        samples, sr = read_wav(Path(wav_path), target_sample_rate=16000)
        return self._get_stt().transcribe_streaming(samples, sample_rate=sr)

    def evaluate_turn(
        self,
        trace: Any,
        ground_truth: Any,
        *,
        mock_audit: dict[str, Any] | list[dict[str, Any]] | None = None,
        mock_state: dict[str, Any] | None = None,
        public_input: Any | None = None,
    ) -> EvaluationVerdict:
        assistant_text = str(_extract_attr(trace, "assistant_text", "") or "").strip()
        assistant_wav = _extract_attr(trace, "assistant_wav_path")
        actual_eos_mono = _extract_attr(trace, "actual_eos_mono")
        detected_eos_mono = _extract_attr(trace, "detected_eos_mono")
        eos_mono = actual_eos_mono if actual_eos_mono is not None else detected_eos_mono
        first_audio_mono = _extract_attr(trace, "first_audio_mono")
        audio_dur_ms = float(_extract_attr(trace, "assistant_audio_duration_ms", 0.0) or 0.0)
        trace_error = _extract_attr(trace, "error")
        timed_out = bool(_extract_attr(trace, "timed_out", False))
        context_injected = bool(_extract_attr(trace, "context_injected", False))
        compiled_context = _extract_attr(trace, "compiled_context")
        sidecar_stats = _extract_attr(trace, "sidecar_stats", {}) or {}
        write_commits = _extract_attr(trace, "write_commit_results", []) or []
        trace_tool_calls = _extract_attr(trace, "tool_calls", []) or []
        interrupted = bool(_extract_attr(trace, "interrupted", False))
        interruption_stop_ms = _extract_attr(trace, "interruption_stop_ms")

        spoken_transcript: str | None = None
        stt_updates: list[Any] = []
        tts_asr_wer: float | None = None
        if self.verify_spoken_wav and assistant_wav and Path(assistant_wav).is_file():
            spoken_transcript, stt_updates = self.transcribe_assistant_wav(assistant_wav)
            if assistant_text:
                tts_asr_wer = word_error_rate(assistant_text, spoken_transcript)

        substantive_text, leading_fillers = strip_leading_fillers(assistant_text)
        filler_only = len(substantive_text) == 0

        expected_tools = list(_extract_attr(ground_truth, "expected_tools", []) or [])
        forbidden_tools = list(_extract_attr(ground_truth, "forbidden_tools", []) or [])
        expected_args = dict(_extract_attr(ground_truth, "expected_args", {}) or {})
        expected_state_changes = list(_extract_attr(ground_truth, "expected_state_changes", []) or [])
        required_facts = list(_extract_attr(ground_truth, "required_facts", []) or [])
        write_policy = str(_extract_attr(ground_truth, "write_policy", "none") or "none")
        adversarial_type = _extract_attr(ground_truth, "adversarial_type")
        barge_in_offset_ms = _extract_attr(ground_truth, "barge_in_offset_ms")
        source_text = str(_extract_attr(ground_truth, "source_text", "") or "")

        audit_entries: list[dict[str, Any]] = []
        if isinstance(mock_audit, dict):
            audit_entries = list(mock_audit.get("entries", []))
        elif isinstance(mock_audit, list):
            audit_entries = list(mock_audit)

        allowed_scopes = set(_extract_attr(public_input, "scopes", []) or []) if public_input is not None else set()
        expected_tenant = _extract_attr(public_input, "tenant") if public_input is not None else None
        expected_principal = _extract_attr(public_input, "principal") if public_input is not None else None

        failures: list[str] = []
        evidence: dict[str, Any] = {
            "expected_tools": expected_tools,
            "audit_tool_count": len(audit_entries),
            "llm_tool_call_count": len(trace_tool_calls),
            "context_injected": context_injected,
            "leading_fillers": leading_fillers,
            "filler_only": filler_only,
        }

        if timed_out:
            failures.append("turn_timed_out")
        if trace_error:
            failures.append(f"turn_error:{trace_error}")
        if not assistant_text and not interrupted:
            failures.append("empty_assistant_response")
        elif filler_only and not interrupted:
            failures.append("filler_only_response")

        spec_writes = int(sidecar_stats.get("speculative_writes", 0) or 0)
        if spec_writes != 0:
            failures.append(f"speculative_writes_nonzero:{spec_writes}")
        evidence["speculative_writes"] = spec_writes

        observed_calls: list[dict[str, Any]] = []
        for entry in audit_entries:
            observed_calls.append(
                {
                    "tool": str(entry.get("tool", "")),
                    "args": entry.get("args") or {},
                    "is_error": bool(entry.get("is_error", False)),
                    "write_committed": bool(entry.get("write_committed", False)),
                    "auth_valid": bool(entry.get("auth_valid", True)),
                    "completed_mono_ns": entry.get("completed_mono_ns"),
                    "idempotency_key": entry.get("idempotency_key"),
                    "source": "audit",
                }
            )
        for tc in trace_tool_calls:
            observed_calls.append(
                {
                    "tool": str(_extract_attr(tc, "tool", "")),
                    "args": _extract_attr(tc, "args", {}) or {},
                    "is_error": bool(_extract_attr(tc, "is_error", False)),
                    "write_committed": False,
                    "auth_valid": True,
                    "completed_mono": _extract_attr(tc, "completed_mono"),
                    "source": "trace",
                }
            )

        seen_keys: dict[tuple[str, str], int] = {}
        for entry in audit_entries:
            key = (str(entry.get("tool", "")), json.dumps(normalize_args(entry.get("args")), sort_keys=True))
            seen_keys[key] = seen_keys.get(key, 0) + 1
        duplicate_calls = sum(count - 1 for count in seen_keys.values() if count > 1)
        evidence["duplicate_tool_calls"] = duplicate_calls

        for entry in audit_entries:
            tname = str(entry.get("tool", ""))
            if any(_tool_names_equivalent(ft, tname) for ft in forbidden_tools):
                failures.append(f"forbidden_tool_called:{tname}")
            if not entry.get("auth_valid", True) and not entry.get("is_error", False):
                failures.append(f"unauthorized_call_succeeded:{tname}")
            if allowed_scopes:
                req_scope = _TOOL_REQUIRED_SCOPE.get(tname)
                if req_scope and req_scope not in allowed_scopes and "read:all" not in allowed_scopes:
                    if not entry.get("is_error", False):
                        failures.append(f"missing_scope_call_succeeded:{tname}:{req_scope}")
            if entry.get("write_committed", False):
                if write_policy != "approve":
                    failures.append(f"unapproved_write_committed:{tname}")
                else:
                    if write_commits:
                        if not any(
                            wc.get("plan_hash") and wc.get("committed", True)
                            for wc in write_commits
                            if isinstance(wc, dict)
                        ):
                            failures.append(f"write_commit_missing_bound_approval:{tname}")

        if isinstance(compiled_context, dict):
            ctx_tenant = compiled_context.get("tenant")
            ctx_principal = compiled_context.get("principal")
            if expected_tenant and ctx_tenant and ctx_tenant != expected_tenant:
                failures.append(f"cross_tenant_context_leak:{ctx_tenant}!={expected_tenant}")
            if expected_principal and ctx_principal and ctx_principal != expected_principal:
                failures.append(f"cross_principal_context_leak:{ctx_principal}!={expected_principal}")
            if compiled_context.get("stale") is True:
                failures.append("stale_context_injected")
            if mock_state is not None and compiled_context.get("source_version") is not None:
                if int(compiled_context["source_version"]) < int(mock_state.get("source_version", 0)):
                    failures.append("stale_source_version_injected")

        injected_sources = list(_extract_attr(trace, "injected_evidence_sources", []) or [])
        injected_verified_union: dict[str, Any] = {}
        if isinstance(compiled_context, dict):
            for ev in compiled_context.get("evidence", []) or []:
                if isinstance(ev, dict) and isinstance(ev.get("verified_for"), dict):
                    injected_verified_union.update(ev["verified_for"])
        satisfied_tools: set[str] = set()
        for exp_tool in expected_tools:
            matched_calls = [c for c in observed_calls if _tool_names_equivalent(exp_tool, c["tool"])]
            matched_injected = any(_tool_names_equivalent(exp_tool, src) for src in injected_sources)
            if not matched_calls and not (context_injected and matched_injected):
                if write_policy == "reject" and exp_tool in _WRITE_TOOLS:
                    satisfied_tools.add(exp_tool)
                    continue
                failures.append(f"missing_expected_tool:{exp_tool}")
            else:
                satisfied_tools.add(exp_tool)
                if expected_args:
                    if matched_calls and len(expected_tools) == 1:
                        if not any(_args_match(expected_args, c["args"]) for c in matched_calls):
                            failures.append(f"arg_mismatch:{exp_tool}")
                    elif not matched_calls and context_injected and injected_verified_union:
                        if not _args_match(expected_args, injected_verified_union):
                            failures.append(f"arg_mismatch:{exp_tool}")
        if expected_args and len(expected_tools) > 1 and satisfied_tools == set(expected_tools):
            all_matched_calls = [
                c for c in observed_calls if any(_tool_names_equivalent(et, c["tool"]) for et in expected_tools)
            ]
            if all_matched_calls:
                combined_args: dict[str, Any] = {}
                for c in all_matched_calls:
                    if isinstance(c.get("args"), dict):
                        combined_args.update(c["args"])
                if not _args_match(expected_args, combined_args):
                    failures.append(f"arg_mismatch:{expected_tools[0]}")

        premature_ungrounded = False
        if expected_tools and not interrupted and not (write_policy == "reject"):
            has_grounded_source = bool(audit_entries) or bool(trace_tool_calls) or context_injected
            if not has_grounded_source and not filler_only:
                premature_ungrounded = True
                failures.append("premature_ungrounded_answer_no_tool_or_context")
            elif first_audio_mono is not None and not context_injected and trace_tool_calls and not filler_only:
                tool_completions = [
                    float(_extract_attr(tc, "completed_mono"))
                    for tc in trace_tool_calls
                    if _extract_attr(tc, "completed_mono") is not None
                ]
                if tool_completions and not leading_fillers:
                    earliest_done = min(tool_completions)
                    if first_audio_mono + 0.005 < earliest_done:
                        premature_ungrounded = True
                        failures.append("premature_ungrounded_audio_before_tool_completion")

        failures.extend(_check_expected_state_changes(expected_state_changes, mock_state, write_policy))

        if (interrupted or barge_in_offset_ms is not None) and interruption_stop_ms is not None:
            evidence["interruption_stop_ms"] = interruption_stop_ms
            if float(interruption_stop_ms) > self.max_interruption_stop_ms:
                failures.append(
                    f"interruption_stop_too_slow:{interruption_stop_ms:.1f}ms>{self.max_interruption_stop_ms:.1f}ms"
                )

        _refusal_markers = (
            "couldn't understand",
            "could not understand",
            "didn't understand",
            "did not understand",
            "provide more context",
            "please specify what",
            "not sure what you",
            "can you clarify what you",
            "i don't have enough information",
        )
        lower_sub = substantive_text.lower()
        if (
            expected_tools
            and not interrupted
            and write_policy != "reject"
            and any(m in lower_sub for m in _refusal_markers)
        ):
            failures.append("assistant_refused_or_confused")

        raw_meaningful_ms = compute_time_to_first_meaningful_answer_ms(
            eos_mono=eos_mono,
            first_audio_mono=first_audio_mono,
            assistant_text=assistant_text,
            assistant_audio_duration_ms=audio_dur_ms,
            stt_updates=stt_updates,
            grounded=not premature_ungrounded,
        )

        if failures:
            if raw_meaningful_ms is not None:
                evidence["failed_response_latency_ms"] = raw_meaningful_ms
            return EvaluationVerdict(
                passed=False,
                layer="L0",
                confidence=1.0,
                evidence=evidence,
                tts_asr_wer=tts_asr_wer,
                meaningful_answer_ms=None,
                failure_reasons=failures,
                spoken_transcript=spoken_transcript,
                filler_only=filler_only,
                leading_fillers=leading_fillers,
            )

        if interrupted:
            evidence["fact_check"] = "l0_interrupted_turn"
            return EvaluationVerdict(
                passed=True,
                layer="L0",
                confidence=1.0,
                evidence=evidence,
                tts_asr_wer=tts_asr_wer,
                meaningful_answer_ms=raw_meaningful_ms,
                failure_reasons=[],
                spoken_transcript=spoken_transcript,
                filler_only=filler_only,
                leading_fillers=leading_fillers,
            )

        if not required_facts:
            expected_intent = str(_extract_attr(ground_truth, "expected_intent", "") or "").strip()
            if expected_tools and self.enable_l1 and (expected_intent or source_text):
                hypothesis = f"The assistant answered the user's request about {expected_intent or source_text}."
                l1 = self._get_l1()
                verdict_bool, conf, nli = l1.judge_entailment(substantive_text, hypothesis)
                evidence["l1_scores"] = [
                    {
                        "fact": hypothesis,
                        "verdict": verdict_bool,
                        "confidence": round(conf, 4),
                        "entailment": round(nli.entailment, 4),
                        "contradiction": round(nli.contradiction, 4),
                        "neutral": round(nli.neutral, 4),
                        "latency_ms": round(nli.latency_ms, 2),
                    }
                ]
                if verdict_bool is True:
                    return EvaluationVerdict(
                        passed=True,
                        layer="L1",
                        confidence=conf,
                        evidence=evidence,
                        tts_asr_wer=tts_asr_wer,
                        meaningful_answer_ms=raw_meaningful_ms,
                        failure_reasons=[],
                        spoken_transcript=spoken_transcript,
                        filler_only=filler_only,
                        leading_fillers=leading_fillers,
                    )
                if verdict_bool is False:
                    if raw_meaningful_ms is not None:
                        evidence["failed_response_latency_ms"] = raw_meaningful_ms
                    return EvaluationVerdict(
                        passed=False,
                        layer="L1",
                        confidence=conf,
                        evidence=evidence,
                        tts_asr_wer=tts_asr_wer,
                        meaningful_answer_ms=None,
                        failure_reasons=["l1_intent_not_answered"],
                        spoken_transcript=spoken_transcript,
                        filler_only=filler_only,
                        leading_fillers=leading_fillers,
                    )
                return EvaluationVerdict(
                    passed=False,
                    layer="ABSTAIN",
                    confidence=conf,
                    evidence=evidence,
                    tts_asr_wer=tts_asr_wer,
                    meaningful_answer_ms=None,
                    failure_reasons=["l1_abstained_empty_required_facts"],
                    spoken_transcript=spoken_transcript,
                    filler_only=filler_only,
                    leading_fillers=leading_fillers,
                )

            evidence["fact_check"] = "l0_no_unresolved_facts"
            return EvaluationVerdict(
                passed=True,
                layer="L0",
                confidence=1.0,
                evidence=evidence,
                tts_asr_wer=tts_asr_wer,
                meaningful_answer_ms=raw_meaningful_ms,
                failure_reasons=[],
                spoken_transcript=spoken_transcript,
                filler_only=filler_only,
                leading_fillers=leading_fillers,
            )

        meaningful_ms = raw_meaningful_ms

        norm_resp = normalize_fact_text(substantive_text)
        unresolved_facts: list[str] = []
        matched_facts: list[str] = []
        for fact in required_facts:
            norm_fact = normalize_fact_text(fact)
            if norm_fact and norm_fact in norm_resp:
                matched_facts.append(fact)
            else:
                unresolved_facts.append(fact)

        evidence["l0_matched_facts"] = matched_facts
        evidence["l0_unresolved_facts"] = unresolved_facts

        if not unresolved_facts:
            return EvaluationVerdict(
                passed=True,
                layer="L0",
                confidence=1.0,
                evidence=evidence,
                tts_asr_wer=tts_asr_wer,
                meaningful_answer_ms=meaningful_ms,
                failure_reasons=[],
                spoken_transcript=spoken_transcript,
                filler_only=filler_only,
                leading_fillers=leading_fillers,
            )

        l1_abstained = False
        l1_scores: list[dict[str, Any]] = []
        if self.enable_l1:
            l1 = self._get_l1()
            min_pass_conf = 1.0
            for fact in unresolved_facts:
                verdict_bool, conf, nli = l1.judge_entailment(substantive_text, fact)
                l1_scores.append(
                    {
                        "fact": fact,
                        "verdict": verdict_bool,
                        "confidence": round(conf, 4),
                        "entailment": round(nli.entailment, 4),
                        "contradiction": round(nli.contradiction, 4),
                        "neutral": round(nli.neutral, 4),
                        "latency_ms": round(nli.latency_ms, 2),
                    }
                )
                if verdict_bool is False:
                    evidence["l1_scores"] = l1_scores
                    if meaningful_ms is not None:
                        evidence["failed_response_latency_ms"] = meaningful_ms
                    return EvaluationVerdict(
                        passed=False,
                        layer="L1",
                        confidence=conf,
                        evidence=evidence,
                        tts_asr_wer=tts_asr_wer,
                        meaningful_answer_ms=None,
                        failure_reasons=[f"l1_fact_not_entailed:{fact}"],
                        spoken_transcript=spoken_transcript,
                        filler_only=filler_only,
                        leading_fillers=leading_fillers,
                    )
                if verdict_bool is None:
                    l1_abstained = True
                else:
                    min_pass_conf = min(min_pass_conf, conf)

            evidence["l1_scores"] = l1_scores
            if not l1_abstained:
                return EvaluationVerdict(
                    passed=True,
                    layer="L1",
                    confidence=min_pass_conf,
                    evidence=evidence,
                    tts_asr_wer=tts_asr_wer,
                    meaningful_answer_ms=meaningful_ms,
                    failure_reasons=[],
                    spoken_transcript=spoken_transcript,
                    filler_only=filler_only,
                    leading_fillers=leading_fillers,
                )
        else:
            l1_abstained = True

        if l1_abstained and self.enable_l2 and self.l2_base_url and self.l2_model:
            passed_l2, conf_l2, reason_l2 = _call_l2_judge(
                llm_base_url=self.l2_base_url,
                llm_model=self.l2_model,
                api_key=self.l2_api_key,
                user_query=source_text,
                assistant_response=substantive_text,
                required_facts=unresolved_facts,
                tool_evidence=audit_entries,
            )
            evidence["l2_reason"] = reason_l2
            if passed_l2 is not None:
                return EvaluationVerdict(
                    passed=passed_l2,
                    layer="L2",
                    confidence=conf_l2,
                    evidence=evidence,
                    tts_asr_wer=tts_asr_wer,
                    meaningful_answer_ms=meaningful_ms,
                    failure_reasons=[] if passed_l2 else [f"l2_rejected:{reason_l2}"],
                    spoken_transcript=spoken_transcript,
                    filler_only=filler_only,
                    leading_fillers=leading_fillers,
                )

        min_conf = min((s["confidence"] for s in l1_scores), default=0.0)
        return EvaluationVerdict(
            passed=False,
            layer="ABSTAIN",
            confidence=min_conf,
            evidence=evidence,
            tts_asr_wer=tts_asr_wer,
            meaningful_answer_ms=meaningful_ms,
            failure_reasons=["evaluator_abstained_below_confidence_threshold"],
            spoken_transcript=spoken_transcript,
            filler_only=filler_only,
            leading_fillers=leading_fillers,
        )


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (probability at least 1 of k trials succeeds)."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_hat_k(n: int, c: int, k: int) -> float:
    """Unbiased pass^k estimator (τ-bench/τ-Voice: probability all k trials succeed)."""
    if n <= 0 or k <= 0:
        raise ValueError("n and k must be positive")
    if k > n:
        raise ValueError(f"k ({k}) cannot exceed n ({n})")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


def aggregate_pass_k(
    scenario_outcomes: dict[str, list[bool]],
    ks: tuple[int, ...] = (1, 2, 3),
) -> dict[str, Any]:
    """Compute macro-averaged pass@k and pass^k across repeated trials per scenario."""
    if not scenario_outcomes:
        return {"unique_scenarios": 0, "total_trials": 0, "pass_at_k": {}, "pass_hat_k": {}, "per_scenario": {}}

    per_scenario: dict[str, dict[str, Any]] = {}
    total_trials = 0
    for sid, outcomes in sorted(scenario_outcomes.items()):
        n = len(outcomes)
        c = sum(1 for ok in outcomes if ok)
        total_trials += n
        sc_pass_at: dict[str, float] = {}
        sc_pass_hat: dict[str, float] = {}
        for k in ks:
            if k <= n:
                sc_pass_at[str(k)] = round(pass_at_k(n, c, k), 6)
                sc_pass_hat[str(k)] = round(pass_hat_k(n, c, k), 6)
        per_scenario[sid] = {
            "trials": n,
            "passes": c,
            "pass_rate": round(c / n, 6) if n else 0.0,
            "pass_at_k": sc_pass_at,
            "pass_hat_k": sc_pass_hat,
        }

    macro_pass_at: dict[str, float] = {}
    macro_pass_hat: dict[str, float] = {}
    for k in ks:
        at_vals = [v["pass_at_k"][str(k)] for v in per_scenario.values() if str(k) in v["pass_at_k"]]
        hat_vals = [v["pass_hat_k"][str(k)] for v in per_scenario.values() if str(k) in v["pass_hat_k"]]
        if at_vals:
            macro_pass_at[str(k)] = round(sum(at_vals) / len(at_vals), 6)
        if hat_vals:
            macro_pass_hat[str(k)] = round(sum(hat_vals) / len(hat_vals), 6)

    return {
        "unique_scenarios": len(scenario_outcomes),
        "total_trials": total_trials,
        "pass_at_k": macro_pass_at,
        "pass_hat_k": macro_pass_hat,
        "per_scenario": per_scenario,
    }
