from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import stat
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import httpx

CLEF_MODELS: dict[str, str] = {
    "clef-flash": "@cf/cloudflare/clef-flash",
    "clef": "@cf/cloudflare/clef",
    "clef-omni": "@cf/cloudflare/clef-omni",
}

DEFAULT_CF_ENV_PATH = Path.home() / ".config" / "specflow" / "cloudflare.env"
DEFAULT_USAGE_PATH = Path(__file__).resolve().parents[2] / ".cache" / "m14_cf_usage.json"

# Conservative hard ceiling well under Cloudflare's 10,000 Neurons/day free tier.
DEFAULT_DAILY_NEURON_CAP = 2500.0
DEFAULT_RUN_REQUEST_CAP = 150


@dataclass(frozen=True)
class CloudflareCredentials:
    account_id: str
    api_token: str
    source: str


def _pick_cf_pair(mapping: dict[str, str]) -> tuple[str, str]:
    acc = (mapping.get("CLOUDFLARE_ACCOUNT_ID") or mapping.get("CF_ACCOUNT_ID") or "").strip()
    tok = (mapping.get("CLOUDFLARE_API_TOKEN") or mapping.get("CF_API_TOKEN") or "").strip()
    return acc, tok


def load_cloudflare_credentials(env_path: Path = DEFAULT_CF_ENV_PATH) -> CloudflareCredentials | None:
    acc, tok = _pick_cf_pair(os.environ)  # type: ignore[arg-type]
    if acc and tok:
        return CloudflareCredentials(account_id=acc, api_token=tok, source="env")

    repo_root = Path(__file__).resolve().parents[3]
    candidates = [
        repo_root / ".env",
        env_path,
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        if candidate == env_path:
            mode = stat.S_IMODE(candidate.stat().st_mode)
            if mode & 0o077:
                raise PermissionError(
                    f"Cloudflare credentials file {candidate} has overly permissive mode {oct(mode)}; run `chmod 600 {candidate}`"
                )
        parsed: dict[str, str] = {}
        for line in candidate.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            parsed[k.strip()] = v.strip().strip('"').strip("'")
        acc, tok = _pick_cf_pair(parsed)
        if acc and tok:
            return CloudflareCredentials(account_id=acc, api_token=tok, source=candidate.name)
    return None


@dataclass
class CloudflareBudgetTracker:
    usage_path: Path = DEFAULT_USAGE_PATH
    daily_neuron_cap: float = DEFAULT_DAILY_NEURON_CAP
    run_request_cap: int = DEFAULT_RUN_REQUEST_CAP
    run_requests: int = 0
    run_neurons: float = 0.0

    def _load_daily(self) -> dict[str, Any]:
        today = date.today().isoformat()
        if self.usage_path.exists():
            try:
                data = json.loads(self.usage_path.read_text(encoding="utf-8"))
                if data.get("date") == today:
                    return data
            except Exception:
                pass
        return {"date": today, "neurons": 0.0, "requests": 0}

    def _save_daily(self, data: dict[str, Any]) -> None:
        self.usage_path.parent.mkdir(parents=True, exist_ok=True)
        self.usage_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def check_can_spend(self, estimated_neurons: float = 15.0) -> tuple[bool, str | None]:
        if self.run_requests >= self.run_request_cap:
            return False, f"run request cap reached ({self.run_request_cap})"
        daily = self._load_daily()
        if float(daily.get("neurons", 0.0)) + estimated_neurons > self.daily_neuron_cap:
            return False, f"daily neuron cap reached ({self.daily_neuron_cap})"
        return True, None

    def record(self, neurons_used: float) -> None:
        self.run_requests += 1
        self.run_neurons += neurons_used
        daily = self._load_daily()
        daily["requests"] = int(daily.get("requests", 0)) + 1
        daily["neurons"] = round(float(daily.get("neurons", 0.0)) + neurons_used, 4)
        self._save_daily(daily)


def build_clef_decision_payload(
    *,
    model_key: str,
    transcript: str,
    candidates: list[dict[str, Any]],
    prior_turn: str = "",
    evidence_preview: str = "",
    audio_wav_bytes: bytes | None = None,
) -> dict[str, Any]:
    if model_key not in CLEF_MODELS:
        raise ValueError(f"unsupported Clef model key: {model_key}")

    criteria: dict[str, str] = {
        "no_tool": "No external tool call is needed; conversational or general knowledge.",
        "abstain": "Insufficient or unclear information to safely choose a tool yet.",
        "clarify": "Ambiguous request; ask the user a clarifying question.",
        "ordinary_fallback": "Multiple tools or complex free-form arguments; let main model handle normally.",
        "multiple": "Multiple prepared read-only candidates apply together.",
    }
    for cand in candidates[:12]:
        cid = str(cand["id"])
        tool = str(cand.get("tool", ""))
        args = json.dumps(cand.get("args", {}), separators=(",", ":"))
        criteria[cid] = f"Read-only tool {tool} with args {args}"

    state_obj = {
        "transcript": transcript,
        "prior_turn": prior_turn,
        "evidence_preview": evidence_preview[:400] if evidence_preview else "",
        "prepared_candidates": [
            {"id": c["id"], "tool": c.get("tool"), "args": c.get("args", {})}
            for c in candidates[:12]
        ],
    }

    payload: dict[str, Any] = {
        "model": model_key,
        "state": json.dumps(state_obj, ensure_ascii=False),
        "questions": {
            "selection": {
                "type": "choice",
                "instructions": "Select the best prepared read-only candidate ID, 'multiple', 'no_tool', 'clarify', 'abstain', or 'ordinary_fallback'.",
                "criteria": criteria,
            },
            "needs_tool": {
                "type": "noul",
                "instructions": "Does this request require calling an external tool?",
            },
            "is_ambiguous": {
                "type": "noul",
                "instructions": "Is the user's intent or target entity ambiguous?",
            },
            "is_correction": {
                "type": "noul",
                "instructions": "Is the user correcting or changing a previous request?",
            },
            "intent_stable": {
                "type": "noul",
                "instructions": "Is the user's spoken intent already complete and stable enough to prefetch?",
            },
            "evidence_sufficient": {
                "type": "noul",
                "instructions": "Is the existing evidence_preview already sufficient to answer accurately?",
            },
        },
    }
    if audio_wav_bytes is not None:
        if model_key != "clef-omni":
            raise ValueError("audio input is only supported by clef-omni")
        b64 = base64.b64encode(audio_wav_bytes).decode("ascii")
        payload["audio"] = [f"data:audio/wav;base64,{b64}"]
    return payload


def parse_clef_response(raw: dict[str, Any]) -> dict[str, Any]:
    result = raw.get("result") if "result" in raw and isinstance(raw.get("result"), dict) else raw
    answers = result.get("answers") or result.get("questions") or result

    def _extract_choice(q: Any) -> tuple[str, float, dict[str, float]]:
        if not isinstance(q, dict):
            return "ordinary_fallback", 0.0, {}
        probs = q.get("probabilities") or q.get("scores") or q.get("distribution") or {}
        if isinstance(probs, dict) and probs:
            clean = {str(k): float(v) for k, v in probs.items()}
            best_k = max(clean, key=clean.get)
            return best_k, clean[best_k], clean
        ans = str(q.get("answer") or q.get("choice") or "ordinary_fallback")
        conf = float(q.get("confidence", q.get("probability", 0.0)) or 0.0)
        return ans, conf, {ans: conf} if conf else {}

    def _extract_noul(q: Any) -> float:
        if isinstance(q, (int, float)):
            return float(q)
        if not isinstance(q, dict):
            return 0.5
        if "noul" in q:
            return float(q["noul"])
        if "probability" in q:
            return float(q["probability"])
        probs = q.get("probabilities") or {}
        if isinstance(probs, dict) and "yes" in probs:
            return float(probs["yes"])
        if isinstance(probs, dict) and "true" in probs:
            return float(probs["true"])
        return 0.5

    sel_choice, sel_conf, sel_probs = _extract_choice(answers.get("selection"))
    usage = result.get("usage") or raw.get("usage") or {}
    neurons = float(usage.get("neurons", usage.get("total_neurons", 0.0)) or 0.0)
    return {
        "selection": sel_choice,
        "confidence": round(sel_conf, 4),
        "probabilities": sel_probs,
        "needs_tool": round(_extract_noul(answers.get("needs_tool")), 4),
        "is_ambiguous": round(_extract_noul(answers.get("is_ambiguous")), 4),
        "is_correction": round(_extract_noul(answers.get("is_correction")), 4),
        "intent_stable": round(_extract_noul(answers.get("intent_stable")), 4),
        "evidence_sufficient": round(_extract_noul(answers.get("evidence_sufficient")), 4),
        "neurons": neurons,
        "usage": usage,
    }


@dataclass
class CloudflareClefClient:
    credentials: CloudflareCredentials
    budget: CloudflareBudgetTracker = field(default_factory=CloudflareBudgetTracker)
    timeout_s: float = 2.5

    def __post_init__(self) -> None:
        self._client = httpx.AsyncClient(
            timeout=self.timeout_s,
            headers={
                "Authorization": f"Bearer {self.credentials.api_token}",
                "Content-Type": "application/json",
            },
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def decide(
        self,
        *,
        model_key: str,
        transcript: str,
        candidates: list[dict[str, Any]],
        prior_turn: str = "",
        evidence_preview: str = "",
        audio_wav_bytes: bytes | None = None,
    ) -> dict[str, Any]:
        allowed, reason = self.budget.check_can_spend()
        if not allowed:
            return {
                "ok": False,
                "fallback": "ordinary_fallback",
                "error": reason,
                "timings_ms": {},
            }

        model_id = CLEF_MODELS[model_key]
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.credentials.account_id}/ai/run/{model_id}"

        t0 = time.perf_counter()
        payload = build_clef_decision_payload(
            model_key=model_key,
            transcript=transcript,
            candidates=candidates,
            prior_turn=prior_turn,
            evidence_preview=evidence_preview,
            audio_wav_bytes=audio_wav_bytes,
        )
        body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        t_ser = time.perf_counter()

        try:
            resp = await self._client.post(url, content=body_bytes)
            t_net = time.perf_counter()
            if resp.status_code >= 400:
                return {
                    "ok": False,
                    "fallback": "ordinary_fallback",
                    "status_code": resp.status_code,
                    "error": resp.text[:300],
                    "timings_ms": {
                        "serialize_ms": round((t_ser - t0) * 1000.0, 3),
                        "network_ms": round((t_net - t_ser) * 1000.0, 3),
                        "total_ms": round((t_net - t0) * 1000.0, 3),
                    },
                }
            raw = resp.json()
            parsed = parse_clef_response(raw)
            t_parse = time.perf_counter()
            neurons = parsed["neurons"] if parsed["neurons"] > 0 else max(1.0, len(body_bytes) / 1000.0)
            self.budget.record(neurons)
            return {
                "ok": True,
                "model": model_id,
                **parsed,
                "payload_bytes": len(body_bytes),
                "timings_ms": {
                    "serialize_ms": round((t_ser - t0) * 1000.0, 3),
                    "network_ms": round((t_net - t_ser) * 1000.0, 3),
                    "parse_ms": round((t_parse - t_net) * 1000.0, 3),
                    "total_ms": round((t_parse - t0) * 1000.0, 3),
                },
            }
        except Exception as exc:
            t_err = time.perf_counter()
            return {
                "ok": False,
                "fallback": "ordinary_fallback",
                "error": str(exc),
                "timings_ms": {
                    "serialize_ms": round((t_ser - t0) * 1000.0, 3),
                    "total_ms": round((t_err - t0) * 1000.0, 3),
                },
            }


async def run_concurrent_clef_decision(
    client: CloudflareClefClient | None,
    *,
    model_key: str,
    transcript: str,
    candidates: list[dict[str, Any]],
    sidecar: Any = None,
    session: str = "",
    turn: int = 1,
    revision: int = 1,
    timeout_s: float = 0.8,
) -> dict[str, Any]:
    """Run Clef asynchronously with strict timeout; bridge read-only choice to SpecFlow if confident."""
    if client is None or not candidates:
        return {"ok": False, "fallback": "ordinary_fallback", "reason": "disabled_or_no_candidates"}
    try:
        res = await asyncio.wait_for(
            client.decide(model_key=model_key, transcript=transcript, candidates=candidates),
            timeout=timeout_s,
        )
    except asyncio.TimeoutError:
        return {"ok": False, "fallback": "ordinary_fallback", "reason": "timeout"}

    if not res.get("ok"):
        return res

    sel = res.get("selection")
    conf = float(res.get("confidence", 0.0))
    cand_map = {str(c["id"]): c for c in candidates}
    if sidecar is not None and sel in cand_map and conf >= 0.55:
        chosen = cand_map[sel]
        try:
            await sidecar.external_candidate_hint(
                session=session,
                turn=turn,
                revision=revision,
                tool=str(chosen["tool"]),
                args=dict(chosen.get("args", {})),
                confidence=min(0.95, conf),
                source=f"cloudflare:{model_key}",
            )
            res["bridged_to_specflow"] = True
        except Exception as exc:
            res["bridged_to_specflow"] = False
            res["bridge_error"] = str(exc)
    return res


_READ_ONLY_WRITE_BLOCKLIST = frozenset({"tasks.create", "calendar.create_event"})


def build_clef_candidates_from_snapshot(
    snap_reads: list[dict[str, Any]],
    transcript: str,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for idx, r in enumerate(snap_reads[:8], start=1):
        tool = str(r.get("tool", ""))
        if not tool or tool in _READ_ONLY_WRITE_BLOCKLIST:
            continue
        args = dict(r.get("args") or {})
        key = (tool, json.dumps(args, sort_keys=True))
        if key not in seen:
            seen.add(key)
            candidates.append({"id": str(r.get("id") or f"p{idx}"), "tool": tool, "args": args})

    low = transcript.lower()
    proposals: list[tuple[str, dict[str, Any]]] = []
    m_weather = re.search(r"\bweather(?:\s+forecast)?\s+in\s+([a-z][a-z\s]{1,24}?)(?:\s+(?:today|tomorrow|instead|\?|$))", low)
    if m_weather:
        loc = m_weather.group(1).strip().title()
        dt = "tomorrow" if "tomorrow" in low else "today"
        proposals.append(("weather.forecast", {"location": loc, "date": dt}))
    m_gh = re.search(r"\b([a-z0-9_.-]+/[a-z0-9_.-]+)\b", transcript, re.IGNORECASE)
    if m_gh and "github" in low:
        owner, repo = m_gh.group(1).split("/", 1)
        proposals.append(("github.repo_info", {"owner": owner, "repo": repo}))
    if "calendar" in low or "events" in low or "schedule" in low:
        proposals.append(("calendar.list_events", {"date": "tomorrow" if "tomorrow" in low else "today"}))
    if "task" in low and not any(w in low for w in ("create", "add", "new")):
        proposals.append(("tasks.list", {"status": "open"}))
    if "git log" in low or "recent commits" in low:
        proposals.append(("git.log", {"max_count": 5}))
    if "hacker news" in low or "hn" in low:
        proposals.append(("hn.top_stories", {"limit": 5}))
    m_wiki = re.search(r"\bwikipedia\s+(?:for|about)\s+([a-z0-9][a-z0-9\s-]{1,32})", low)
    if m_wiki:
        proposals.append(("wiki.search", {"query": m_wiki.group(1).strip()}))
    m_contact = re.search(r"\b(?:find|look up|search)\s+([a-z][a-z\s]{1,24}?)\s+in\s+contacts\b", low)
    if m_contact:
        proposals.append(("db.search_contacts", {"query": m_contact.group(1).strip().title()}))
    m_file = re.search(r"\b(?:read|open)\s+(?:the\s+file\s+)?([a-z0-9_./-]+\.[a-z0-9]{1,6})\b", low)
    if m_file:
        proposals.append(("fs.read_file", {"path": m_file.group(1)}))
    if "projects" in low and ("database" in low or "active" in low or "list" in low):
        proposals.append(("db.query_projects", {"status": "active"}))

    for tool, args in proposals:
        key = (tool, json.dumps(args, sort_keys=True))
        if key not in seen and len(candidates) < 12:
            seen.add(key)
            candidates.append({"id": f"p{len(candidates) + 1}", "tool": tool, "args": args})
    return candidates


class ConcurrentClefCoordinator:
    def __init__(
        self,
        client: CloudflareClefClient | None,
        *,
        model_key: str,
        sidecar: Any,
        session: str,
        turn: int,
        allow_remote_audio: bool = False,
        max_calls_per_turn: int = 2,
        min_delta_chars: int = 12,
        timeout_s: float = 0.8,
    ) -> None:
        self.client = client
        self.model_key = model_key
        self.sidecar = sidecar
        self.session = session
        self.turn = turn
        self.allow_remote_audio = allow_remote_audio
        self.max_calls_per_turn = max_calls_per_turn
        self.min_delta_chars = min_delta_chars
        self.timeout_s = timeout_s
        self.current_revision = 0
        self.finalized = False
        self.in_flight: list[asyncio.Task[dict[str, Any]]] = []
        self.completed: list[dict[str, Any]] = []
        self.discarded_obsolete = 0
        self.bridged_count = 0
        self.late_cancelled = 0
        self.calls_launched = 0
        self._last_launched_len = 0

    async def on_partial(
        self,
        *,
        revision: int,
        text: str,
        candidates: list[dict[str, Any]],
        prior_turn: str = "",
        evidence_preview: str = "",
    ) -> None:
        self.current_revision = revision
        if self.client is None or self.finalized:
            return
        safe_candidates = [c for c in candidates if str(c.get("tool", "")) not in _READ_ONLY_WRITE_BLOCKLIST]
        if not safe_candidates or self.calls_launched >= self.max_calls_per_turn:
            return
        clean_len = len(text.strip())
        if self.calls_launched == 0:
            if clean_len < 12:
                return
        elif clean_len - self._last_launched_len < self.min_delta_chars:
            return

        self.calls_launched += 1
        self._last_launched_len = clean_len
        task = asyncio.create_task(
            self._run_fenced(
                launched_revision=revision,
                transcript=text,
                candidates=safe_candidates,
                prior_turn=prior_turn,
                evidence_preview=evidence_preview,
            )
        )
        self.in_flight.append(task)

    async def _run_fenced(
        self,
        *,
        launched_revision: int,
        transcript: str,
        candidates: list[dict[str, Any]],
        prior_turn: str,
        evidence_preview: str,
    ) -> dict[str, Any]:
        assert self.client is not None
        try:
            res = await asyncio.wait_for(
                self.client.decide(
                    model_key=self.model_key,
                    transcript=transcript,
                    candidates=candidates,
                    prior_turn=prior_turn,
                    evidence_preview=evidence_preview,
                    audio_wav_bytes=None,
                ),
                timeout=self.timeout_s,
            )
        except asyncio.TimeoutError:
            rec = {"revision": launched_revision, "ok": False, "reason": "timeout"}
            self.completed.append(rec)
            return rec
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            rec = {"revision": launched_revision, "ok": False, "error": str(exc)}
            self.completed.append(rec)
            return rec

        if self.finalized or self.current_revision != launched_revision:
            self.discarded_obsolete += 1
            rec = {
                "revision": launched_revision,
                "current_revision": self.current_revision,
                "discarded_obsolete": True,
                "selection": res.get("selection"),
                "neurons": res.get("neurons", 0.0),
                "timings_ms": res.get("timings_ms", {}),
            }
            self.completed.append(rec)
            return rec

        sel = res.get("selection")
        conf = float(res.get("confidence", 0.0))
        is_amb = float(res.get("is_ambiguous", 0.0))
        cand_map = {str(c["id"]): c for c in candidates}
        bridged = False
        if self.sidecar is not None and res.get("ok") and sel in cand_map and conf >= 0.55 and is_amb < 0.65:
            chosen = cand_map[sel]
            try:
                await self.sidecar.external_candidate_hint(
                    session=self.session,
                    turn=self.turn,
                    revision=launched_revision,
                    tool=str(chosen["tool"]),
                    args=dict(chosen.get("args", {})),
                    confidence=min(0.95, conf),
                    source=f"cloudflare:{self.model_key}",
                )
                bridged = True
                self.bridged_count += 1
            except Exception as exc:
                res["bridge_error"] = str(exc)

        rec = {
            "revision": launched_revision,
            "discarded_obsolete": False,
            "bridged_to_specflow": bridged,
            **res,
        }
        self.completed.append(rec)
        return rec

    def finalize_turn(self) -> dict[str, Any]:
        self.finalized = True
        for task in self.in_flight:
            if not task.done():
                task.cancel()
                self.late_cancelled += 1
        neurons_total = round(sum(float(r.get("neurons", 0.0) or 0.0) for r in self.completed), 4)
        latest = self.completed[-1] if self.completed else None
        return {
            "model_key": self.model_key,
            "calls_launched": self.calls_launched,
            "completed_pre_eos": len(self.completed),
            "bridged_count": self.bridged_count,
            "discarded_obsolete": self.discarded_obsolete,
            "late_cancelled": self.late_cancelled,
            "neurons_total": neurons_total,
            "latest_decision": latest,
        }
