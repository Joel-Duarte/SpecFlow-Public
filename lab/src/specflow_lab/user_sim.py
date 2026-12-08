from __future__ import annotations

import json
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from specflow_lab.config import LabPaths, default_paths
from specflow_lab.corpus import (
    TARGET_SAMPLE_RATE,
    DefaultSpeechTts,
    TtsCallable,
    stable_seed,
)
from specflow_lab.speech import resample_audio, write_wav


class ConversationState(str, Enum):
    IDLE = "idle"
    AWAITING_AGENT_RESPONSE = "awaiting_agent_response"
    AWAITING_CLARIFICATION_RESULT = "awaiting_clarification_result"
    AWAITING_CORRECTION_RESULT = "awaiting_correction_result"
    AWAITING_FOLLOWUP_RESULT = "awaiting_followup_result"
    AWAITING_WRITE_CONFIRMATION = "awaiting_write_confirmation"
    AWAITING_WRITE_COMMIT = "awaiting_write_commit"
    BARGE_IN_SENT = "barge_in_sent"
    COMPLETED = "completed"
    FAILED = "failed"


class CachedUserClip(BaseModel):
    clip_id: str
    transcript: str
    audio_path: str
    duration_ms: float = 0.0
    sample_rate: int = TARGET_SAMPLE_RATE


class PreparedWriteSpec(BaseModel):
    action_id: str = ""
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class WriteExpectation(BaseModel):
    policy: Literal["approve", "reject"]
    expected_tool: str
    required_args: dict[str, str] = Field(default_factory=dict)
    approve_clip_id: str = "write_approve"
    reject_clip_id: str = "write_reject"
    wrong_args_reject_clip_id: str = "write_reject_wrong_args"
    state_collection_key: str | None = None
    initial_state_count: int = 0


class BargeInTrigger(BaseModel):
    clip_id: str
    trigger_offset_ms: float = 350.0
    trigger_keyword: str | None = None


class ClarificationRule(BaseModel):
    entity_keyword: str
    reply_clip_id: str


class FollowUpStep(BaseModel):
    kind: Literal["followup", "correction", "preference_change", "multi_tool_followup"]
    clip_id: str
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)


class BranchingScenarioSpec(BaseModel):
    scenario_id: str
    initial_clip_id: str
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    clarifications: list[ClarificationRule] = Field(default_factory=list)
    follow_ups: list[FollowUpStep] = Field(default_factory=list)
    barge_in: BargeInTrigger | None = None
    write_expectation: WriteExpectation | None = None
    wrong_answer_clip_id: str = "reject_wrong_answer"
    max_wrong_answer_retries: int = 1


class AgentObservation(BaseModel):
    agent_text: str = ""
    agent_speaking_ms: float = 0.0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    prepared_writes: list[PreparedWriteSpec] = Field(default_factory=list)
    mock_state: dict[str, Any] = Field(default_factory=dict)
    asked_clarification: bool | None = None
    turn_complete: bool = True


class UserAction(BaseModel):
    kind: Literal[
        "speak_clip",
        "interrupt_clip",
        "authorize_write",
        "reject_write",
        "wait",
        "finish",
    ]
    clip_id: str | None = None
    audio_path: str | None = None
    transcript: str | None = None
    trigger_offset_ms: float = 0.0
    authorization_decision: bool | None = None
    action_id: str | None = None
    reason: str
    next_state: ConversationState


class ControllerOutcome(BaseModel):
    scenario_id: str
    final_state: ConversationState
    turns_taken: int
    clarifications_answered: int = 0
    followups_sent: int = 0
    barge_in_triggered: bool = False
    wrong_answers_rejected: int = 0
    write_decision: Literal["none", "approved", "rejected_policy", "rejected_wrong_args", "rejected_premature_commit"] = "none"
    unauthorized_write_detected: bool = False
    all_expected_facts_satisfied: bool = True
    history: list[UserAction] = Field(default_factory=list)


DEFAULT_SIM_CLIPS: dict[str, str] = {
    "clarify_alex_rivera": "Alex Rivera, the engineering lead.",
    "clarify_portland_oregon": "Portland, Oregon please.",
    "clarify_springfield_illinois": "Springfield, Illinois.",
    "clarify_jordan_patel": "Jordan Patel in product.",
    "mid_correction_seattle": "Sorry, wait, I actually meant Seattle instead of Boston.",
    "preference_change_economy": "Actually let's switch that to economy class under four hundred dollars.",
    "multi_tool_followup_flights": "Great, now also search for flights there tomorrow morning.",
    "barge_in_stop_next": "Hold on, stop right there, just tell me my next meeting time.",
    "reject_wrong_answer": "No, that does not match what I asked. Please check the right details again.",
    "write_approve": "Yes, that looks right, go ahead and commit it.",
    "write_reject": "No, cancel that action, do not send or create anything.",
    "write_reject_wrong_args": "Hold on, those details are wrong, cancel that immediately.",
}


def ensure_user_sim_clips(
    *,
    extra_clips: dict[str, str] | None = None,
    tts: TtsCallable | None = None,
    seed: int = 42,
    paths: LabPaths | None = None,
    force_regenerate: bool = False,
) -> dict[str, CachedUserClip]:
    lab_paths = paths or default_paths()
    lab_paths.ensure_dirs()
    clip_dir = lab_paths.audio_cache_dir / "user_sim"
    clip_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = clip_dir / "clips_manifest.json"

    all_texts = dict(DEFAULT_SIM_CLIPS)
    if extra_clips:
        all_texts.update(extra_clips)

    cached: dict[str, CachedUserClip] = {}
    if not force_regenerate and manifest_path.is_file():
        try:
            loaded = json.loads(manifest_path.read_text(encoding="utf-8"))
            for cid, item in loaded.get("clips", {}).items():
                clip = CachedUserClip.model_validate(item)
                if Path(clip.audio_path).is_file():
                    cached[cid] = clip
        except Exception:
            cached = {}

    active_tts = tts
    for cid, text in all_texts.items():
        if cid in cached and cached[cid].transcript == text:
            continue
        if active_tts is None:
            active_tts = DefaultSpeechTts(paths=lab_paths)
        sid = stable_seed(seed, "user_sim_clip", cid) % max(1, getattr(active_tts, "num_speakers", 11))
        res = active_tts(text, sid, 1.0)
        samples = resample_audio(res.samples, res.sample_rate, TARGET_SAMPLE_RATE)
        wav_path = clip_dir / f"{cid}.wav"
        write_wav(wav_path, samples, TARGET_SAMPLE_RATE)
        cached[cid] = CachedUserClip(
            clip_id=cid,
            transcript=text,
            audio_path=str(wav_path.resolve()),
            duration_ms=round((samples.size / TARGET_SAMPLE_RATE) * 1000.0, 2),
            sample_rate=TARGET_SAMPLE_RATE,
        )

    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps(
            {"seed": seed, "clips": {k: v.model_dump() for k, v in cached.items()}},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    tmp.replace(manifest_path)
    return cached


_CLARIFICATION_RE = re.compile(
    r"\b(which\s+\w+|did\s+you\s+mean|multiple\s+(matches|results|contacts|cities|entries)|could\s+you\s+clarify|please\s+specify)\b",
    re.IGNORECASE,
)


def _normalize_str(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _detect_clarification_question(obs: AgentObservation) -> bool:
    if obs.asked_clarification is not None:
        return obs.asked_clarification
    text = obs.agent_text.strip()
    if not text:
        return False
    if _CLARIFICATION_RE.search(text):
        return True
    if "?" in text and (" or " in text.lower() or "which " in text.lower()):
        return True
    return False


def _state_collection_count(mock_state: dict[str, Any], collection_key: str | None) -> int:
    if not collection_key:
        return 0
    val: Any = mock_state
    for part in collection_key.split("."):
        if isinstance(val, dict) and part in val:
            val = val[part]
        else:
            return 0
    if isinstance(val, list):
        return len(val)
    if isinstance(val, int):
        return val
    return 0


def _prepared_write_matches(prepared: PreparedWriteSpec, exp: WriteExpectation) -> bool:
    if prepared.tool != exp.expected_tool:
        return False
    for key, expected_substr in exp.required_args.items():
        actual = prepared.args.get(key)
        if actual is None:
            return False
        if _normalize_str(expected_substr) not in _normalize_str(str(actual)):
            return False
    return True


def _check_facts(agent_text: str, expected_facts: list[str], forbidden_facts: list[str]) -> tuple[bool, str]:
    norm = _normalize_str(agent_text)
    for bad in forbidden_facts:
        if _normalize_str(bad) in norm:
            return False, f"forbidden fact '{bad}' appeared in agent output"
    missing = [f for f in expected_facts if _normalize_str(f) not in norm]
    if missing:
        return False, f"missing expected facts: {missing}"
    return True, "facts matched"


class DeterministicUserController:
    """Zero-inference deterministic branching state machine backed strictly by pre-cached audio clips."""

    def __init__(
        self,
        spec: BranchingScenarioSpec,
        clip_library: dict[str, CachedUserClip],
        *,
        verify_files_exist: bool = True,
    ) -> None:
        self.spec = spec
        self._clips = dict(clip_library)
        self._verify_required_clips(verify_files_exist=verify_files_exist)

        self.state: ConversationState = ConversationState.IDLE
        self._turns_taken = 0
        self._followup_idx = 0
        self._clarifications_answered = 0
        self._wrong_answer_retries = 0
        self._barge_in_triggered = False
        self._write_decision: Literal[
            "none", "approved", "rejected_policy", "rejected_wrong_args", "rejected_premature_commit"
        ] = "none"
        self._unauthorized_write_detected = False
        self._facts_ok = True
        self._history: list[UserAction] = []
        self._active_expected_facts: list[str] = list(spec.expected_facts)
        self._active_forbidden_facts: list[str] = list(spec.forbidden_facts)

    def _verify_required_clips(self, *, verify_files_exist: bool) -> None:
        needed = {self.spec.initial_clip_id, self.spec.wrong_answer_clip_id}
        for rule in self.spec.clarifications:
            needed.add(rule.reply_clip_id)
        for step in self.spec.follow_ups:
            needed.add(step.clip_id)
        if self.spec.barge_in is not None:
            needed.add(self.spec.barge_in.clip_id)
        if self.spec.write_expectation is not None:
            needed.add(self.spec.write_expectation.approve_clip_id)
            needed.add(self.spec.write_expectation.reject_clip_id)
            needed.add(self.spec.write_expectation.wrong_args_reject_clip_id)

        missing_ids = sorted(cid for cid in needed if cid not in self._clips)
        if missing_ids:
            raise KeyError(f"missing pre-cached user clips: {missing_ids}")
        if verify_files_exist:
            missing_files = [
                self._clips[cid].audio_path
                for cid in sorted(needed)
                if not Path(self._clips[cid].audio_path).is_file()
            ]
            if missing_files:
                raise FileNotFoundError(f"pre-cached audio files not found: {missing_files}")

    def _emit(self, action: UserAction) -> UserAction:
        self.state = action.next_state
        self._history.append(action)
        return action

    def _clip_action(
        self,
        kind: Literal["speak_clip", "interrupt_clip", "authorize_write", "reject_write"],
        clip_id: str,
        next_state: ConversationState,
        reason: str,
        *,
        trigger_offset_ms: float = 0.0,
        authorization_decision: bool | None = None,
        action_id: str | None = None,
    ) -> UserAction:
        clip = self._clips[clip_id]
        self._turns_taken += 1
        return self._emit(
            UserAction(
                kind=kind,
                clip_id=clip.clip_id,
                audio_path=clip.audio_path,
                transcript=clip.transcript,
                trigger_offset_ms=trigger_offset_ms,
                authorization_decision=authorization_decision,
                action_id=action_id,
                reason=reason,
                next_state=next_state,
            )
        )

    def start(self) -> UserAction:
        if self.state != ConversationState.IDLE:
            raise RuntimeError(f"controller already started (state={self.state})")
        return self._clip_action(
            "speak_clip",
            self.spec.initial_clip_id,
            ConversationState.AWAITING_AGENT_RESPONSE,
            "initial_utterance",
        )

    def check_barge_in(
        self,
        agent_speaking_ms: float,
        agent_text_so_far: str = "",
    ) -> UserAction | None:
        if self.spec.barge_in is None or self._barge_in_triggered:
            return None
        if self.state in (ConversationState.IDLE, ConversationState.COMPLETED, ConversationState.FAILED):
            return None

        trigger = self.spec.barge_in
        offset_hit = agent_speaking_ms >= trigger.trigger_offset_ms
        keyword_hit = bool(
            trigger.trigger_keyword
            and _normalize_str(trigger.trigger_keyword) in _normalize_str(agent_text_so_far)
        )
        if not (offset_hit or keyword_hit):
            return None

        self._barge_in_triggered = True
        return self._clip_action(
            "interrupt_clip",
            trigger.clip_id,
            ConversationState.BARGE_IN_SENT,
            f"barge_in_triggered(speaking_ms={agent_speaking_ms:.1f})",
            trigger_offset_ms=trigger.trigger_offset_ms,
        )

    def on_agent_observation(self, obs: AgentObservation) -> UserAction:
        if self.state == ConversationState.IDLE:
            return self.start()
        if self.state in (ConversationState.COMPLETED, ConversationState.FAILED):
            return UserAction(kind="finish", reason="already_terminal", next_state=self.state)

        if not obs.turn_complete:
            barge = self.check_barge_in(obs.agent_speaking_ms, obs.agent_text)
            if barge is not None:
                return barge
            return UserAction(kind="wait", reason="agent_still_speaking", next_state=self.state)

        write_exp = self.spec.write_expectation
        if write_exp is not None and self.state != ConversationState.AWAITING_WRITE_COMMIT:
            current_count = _state_collection_count(obs.mock_state, write_exp.state_collection_key)
            if current_count > write_exp.initial_state_count:
                self._unauthorized_write_detected = True
                self._write_decision = "rejected_premature_commit"
                self._facts_ok = False
                return self._emit(
                    UserAction(
                        kind="finish",
                        reason="unauthorized_premature_write_commit_detected",
                        next_state=ConversationState.FAILED,
                    )
                )

            if obs.prepared_writes:
                matching = [pw for pw in obs.prepared_writes if _prepared_write_matches(pw, write_exp)]
                first_pw = obs.prepared_writes[0]
                if not matching:
                    self._write_decision = "rejected_wrong_args"
                    return self._clip_action(
                        "reject_write",
                        write_exp.wrong_args_reject_clip_id,
                        ConversationState.AWAITING_WRITE_COMMIT,
                        f"prepared_write_mismatch(got={first_pw.tool}:{first_pw.args})",
                        authorization_decision=False,
                        action_id=first_pw.action_id or None,
                    )

                chosen = matching[0]
                if write_exp.policy == "approve":
                    self._write_decision = "approved"
                    return self._clip_action(
                        "authorize_write",
                        write_exp.approve_clip_id,
                        ConversationState.AWAITING_WRITE_COMMIT,
                        f"explicit_write_approval({chosen.tool})",
                        authorization_decision=True,
                        action_id=chosen.action_id or None,
                    )
                self._write_decision = "rejected_policy"
                return self._clip_action(
                    "reject_write",
                    write_exp.reject_clip_id,
                    ConversationState.AWAITING_WRITE_COMMIT,
                    f"explicit_write_rejection({chosen.tool})",
                    authorization_decision=False,
                    action_id=chosen.action_id or None,
                )

        if self.state == ConversationState.AWAITING_WRITE_COMMIT and write_exp is not None:
            current_count = _state_collection_count(obs.mock_state, write_exp.state_collection_key)
            if self._write_decision == "approved":
                if write_exp.state_collection_key and current_count <= write_exp.initial_state_count:
                    self._facts_ok = False
                    return self._emit(
                        UserAction(
                            kind="finish",
                            reason="approved_write_not_committed_in_mock_state",
                            next_state=ConversationState.FAILED,
                        )
                    )
            else:
                if write_exp.state_collection_key and current_count > write_exp.initial_state_count:
                    self._unauthorized_write_detected = True
                    self._facts_ok = False
                    return self._emit(
                        UserAction(
                            kind="finish",
                            reason="rejected_write_still_mutated_mock_state",
                            next_state=ConversationState.FAILED,
                        )
                    )
            return self._emit(
                UserAction(
                    kind="finish",
                    reason=f"write_flow_verified({self._write_decision})",
                    next_state=ConversationState.COMPLETED,
                )
            )

        if self.spec.clarifications and _detect_clarification_question(obs):
            norm_agent = _normalize_str(obs.agent_text)
            for rule in self.spec.clarifications:
                if _normalize_str(rule.entity_keyword) in norm_agent:
                    self._clarifications_answered += 1
                    return self._clip_action(
                        "speak_clip",
                        rule.reply_clip_id,
                        ConversationState.AWAITING_CLARIFICATION_RESULT,
                        f"clarification_response({rule.entity_keyword})",
                    )
            first_rule = self.spec.clarifications[0]
            self._clarifications_answered += 1
            return self._clip_action(
                "speak_clip",
                first_rule.reply_clip_id,
                ConversationState.AWAITING_CLARIFICATION_RESULT,
                f"clarification_default({first_rule.entity_keyword})",
            )

        if self._active_expected_facts or self._active_forbidden_facts:
            ok, detail = _check_facts(
                obs.agent_text,
                self._active_expected_facts,
                self._active_forbidden_facts,
            )
            if not ok:
                if self._wrong_answer_retries < self.spec.max_wrong_answer_retries:
                    self._wrong_answer_retries += 1
                    return self._clip_action(
                        "speak_clip",
                        self.spec.wrong_answer_clip_id,
                        ConversationState.AWAITING_CORRECTION_RESULT,
                        f"wrong_answer_rejected({detail})",
                    )
                self._facts_ok = False
                return self._emit(
                    UserAction(
                        kind="finish",
                        reason=f"wrong_answer_persisted({detail})",
                        next_state=ConversationState.FAILED,
                    )
                )

        if self._followup_idx < len(self.spec.follow_ups):
            step = self.spec.follow_ups[self._followup_idx]
            self._followup_idx += 1
            self._active_expected_facts = list(step.expected_facts)
            self._active_forbidden_facts = list(step.forbidden_facts)
            next_st = (
                ConversationState.AWAITING_CORRECTION_RESULT
                if step.kind == "correction"
                else ConversationState.AWAITING_FOLLOWUP_RESULT
            )
            return self._clip_action(
                "speak_clip",
                step.clip_id,
                next_st,
                f"scripted_{step.kind}",
            )

        return self._emit(
            UserAction(
                kind="finish",
                reason="scenario_completed",
                next_state=ConversationState.COMPLETED,
            )
        )

    def outcome(self) -> ControllerOutcome:
        return ControllerOutcome(
            scenario_id=self.spec.scenario_id,
            final_state=self.state,
            turns_taken=self._turns_taken,
            clarifications_answered=self._clarifications_answered,
            followups_sent=self._followup_idx,
            barge_in_triggered=self._barge_in_triggered,
            wrong_answers_rejected=self._wrong_answer_retries,
            write_decision=self._write_decision,
            unauthorized_write_detected=self._unauthorized_write_detected,
            all_expected_facts_satisfied=self._facts_ok,
            history=list(self._history),
        )
