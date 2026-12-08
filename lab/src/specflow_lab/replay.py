from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from specflow_lab.agent_pipecat import (
    PipecatAgentSession,
    PipecatVoiceAgent,
    PreparedWritePreview,
    TurnTraceRecord,
)
from specflow_lab.corpus import PublicScenarioInput, estimate_ground_truth_eos_ms
from specflow_lab.sidecar_client import MockAdminClient, make_auth_context
from specflow_lab.speech import read_wav
from specflow_lab.user_sim import (
    AgentObservation,
    BranchingScenarioSpec,
    CachedUserClip,
    DeterministicUserController,
    PreparedWriteSpec,
)

ReplayKind = Literal["single_turn", "multi_turn", "interruption", "branching"]


@dataclass(frozen=True)
class AudioFrameChunk:
    index: int
    pcm16_bytes: bytes
    audio_ms: float
    duration_ms: float


@dataclass
class ReplayTurnInput:
    audio_path: Path | str
    ground_truth_eos_ms: float | None = None
    oracle_hints: list[dict[str, Any]] | None = None


@dataclass
class ReplayResult:
    scenario_id: str
    session_id: str
    variant: str
    mode: str
    replay_kind: ReplayKind
    accelerated_sim: bool = False
    turns: list[TurnTraceRecord] = field(default_factory=list)
    controller_outcome: dict[str, Any] | None = None
    user_controller_overhead_ms: float = 0.0
    mock_admin_overhead_ms: float = 0.0
    total_wall_ms: float = 0.0
    error: str | None = None
    timed_out: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "session_id": self.session_id,
            "variant": self.variant,
            "mode": self.mode,
            "replay_kind": self.replay_kind,
            "accelerated_sim": self.accelerated_sim,
            "turns": [t.to_dict() for t in self.turns],
            "controller_outcome": self.controller_outcome,
            "user_controller_overhead_ms": round(self.user_controller_overhead_ms, 3),
            "mock_admin_overhead_ms": round(self.mock_admin_overhead_ms, 3),
            "total_wall_ms": round(self.total_wall_ms, 3),
            "error": self.error,
            "timed_out": self.timed_out,
        }


def estimate_first_utterance_eos_ms(
    samples: np.ndarray,
    sample_rate: int,
    *,
    frame_ms: int = 20,
    silence_gap_ms: int = 1200,
    energy_ratio: float = 0.06,
) -> float:
    """Detect end of the first speech segment when a multi-segment WAV (e.g. FDB) has a long gap."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0 or sample_rate <= 0:
        return 0.0
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_frames = max(1, arr.size // frame_len)
    rms = np.array(
        [
            float(np.sqrt(np.mean(arr[i * frame_len : (i + 1) * frame_len] ** 2)))
            for i in range(n_frames)
        ],
        dtype=np.float32,
    )
    peak = float(np.max(rms)) if rms.size else 0.0
    if peak < 1e-4:
        return estimate_ground_truth_eos_ms(arr, sample_rate)
    thresh = max(0.008, peak * energy_ratio)
    gap_frames = max(1, int(round(silence_gap_ms / frame_ms)))

    in_speech = False
    last_speech_frame = 0
    silent_run = 0
    for idx, val in enumerate(rms):
        if val >= thresh:
            in_speech = True
            last_speech_frame = idx
            silent_run = 0
        elif in_speech:
            silent_run += 1
            if silent_run >= gap_frames:
                remaining_speech = bool(np.any(rms[idx + 1 :] >= thresh))
                if remaining_speech:
                    return round((last_speech_frame + 1) * float(frame_ms), 2)
    return estimate_ground_truth_eos_ms(arr, sample_rate)


def load_pcm16_frames(
    wav_path: Path | str,
    *,
    frame_ms: int = 20,
    sample_rate: int = 16000,
) -> tuple[list[AudioFrameChunk], float]:
    path = Path(wav_path)
    if not path.is_file():
        raise FileNotFoundError(f"audio WAV not found: {path}")
    samples, sr = read_wav(path, target_sample_rate=sample_rate)
    estimated_eos_ms = estimate_first_utterance_eos_ms(samples, sr, frame_ms=frame_ms)
    frames = list(iter_pcm16_frames(samples, sample_rate=sr, frame_ms=frame_ms))
    return frames, estimated_eos_ms


def iter_pcm16_frames(
    samples_f32: np.ndarray,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
) -> Iterator[AudioFrameChunk]:
    frame_samples = max(1, int(round(sample_rate * (frame_ms / 1000.0))))
    clipped = np.clip(np.asarray(samples_f32, dtype=np.float32), -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    total = pcm16.size
    if total == 0:
        return
    idx = 0
    for offset in range(0, total, frame_samples):
        chunk = pcm16[offset : offset + frame_samples]
        if chunk.size < frame_samples:
            padded = np.zeros(frame_samples, dtype=np.int16)
            padded[: chunk.size] = chunk
            chunk = padded
        yield AudioFrameChunk(
            index=idx,
            pcm16_bytes=chunk.tobytes(),
            audio_ms=idx * float(frame_ms),
            duration_ms=float(frame_ms),
        )
        idx += 1


class RealtimeAudioReplayHarness:
    def __init__(
        self,
        *,
        frame_ms: int = 20,
        sample_rate: int = 16000,
        trailing_silence_ms: int = 1000,
    ) -> None:
        if frame_ms <= 0:
            raise ValueError("frame_ms must be > 0")
        self.frame_ms = frame_ms
        self.sample_rate = sample_rate
        self.trailing_silence_ms = max(0, trailing_silence_ms)
        self._frame_period_s = frame_ms / 1000.0
        self._silence_frame_bytes = np.zeros(
            max(1, int(round(sample_rate * self._frame_period_s))),
            dtype=np.int16,
        ).tobytes()

    async def _stream_utterance_frames(
        self,
        session: PipecatAgentSession,
        handle: Any,
        *,
        audio_path: Path | str,
        ground_truth_eos_ms: float | None = None,
        accelerated_sim: bool = False,
    ) -> None:
        frames, estimated_eos_ms = load_pcm16_frames(
            audio_path,
            frame_ms=self.frame_ms,
            sample_rate=self.sample_rate,
        )
        effective_eos_ms = (
            float(ground_truth_eos_ms)
            if ground_truth_eos_ms is not None and ground_truth_eos_ms > 0.0
            else estimated_eos_ms
        )

        t0 = time.monotonic()
        frame_idx = 0
        for chunk in frames:
            if not accelerated_sim:
                target_t = t0 + frame_idx * self._frame_period_s
                remaining = target_t - time.monotonic()
                if remaining > 0.0005:
                    await asyncio.sleep(remaining)
            await session.push_audio_frame(
                chunk.pcm16_bytes,
                sample_rate=self.sample_rate,
                num_channels=1,
            )
            frame_idx += 1
            if accelerated_sim and (frame_idx % 8 == 0):
                await asyncio.sleep(0)

        audio_origin = handle.trace.audio_start_mono if handle.trace.audio_start_mono is not None else t0
        handle.trace.actual_eos_mono = audio_origin + (effective_eos_ms / 1000.0)

        silence_frames = int(round(self.trailing_silence_ms / self.frame_ms))
        for _ in range(silence_frames):
            if handle.eos_event.is_set():
                break
            if not accelerated_sim:
                target_t = t0 + frame_idx * self._frame_period_s
                remaining = target_t - time.monotonic()
                if remaining > 0.0005:
                    await asyncio.sleep(remaining)
            await session.push_audio_frame(
                self._silence_frame_bytes,
                sample_rate=self.sample_rate,
                num_channels=1,
            )
            frame_idx += 1
            if accelerated_sim:
                await asyncio.sleep(0)

        if not handle.eos_event.is_set():
            await session.flush_utterance(handle.trace.turn_index, tail_silence_ms=0)

    async def replay_single_turn(
        self,
        agent: PipecatVoiceAgent,
        *,
        scenario_id: str,
        audio_path: Path | str,
        session_id: str,
        auth_context: dict[str, Any] | None = None,
        ground_truth_eos_ms: float | None = None,
        transcript_override: str | None = None,
        prior_context: list[dict[str, str]] | None = None,
        oracle_hints: list[dict[str, Any]] | None = None,
        accelerated_sim: bool = False,
    ) -> ReplayResult:
        wall_t0 = time.monotonic()
        effective_oracle = oracle_hints if agent.config.sidecar_mode == "oracle" else None
        turns: list[TurnTraceRecord] = []
        err: str | None = None
        timed_out = False

        try:
            async with agent.open_session(
                session_id=session_id,
                auth_context=auth_context,
                prior_context=prior_context,
            ) as session:
                handle = session.begin_turn(
                    scenario_id=scenario_id,
                    user_audio_path=str(Path(audio_path).resolve()),
                    accelerated_sim=accelerated_sim,
                    oracle_hints=effective_oracle,
                    transcript_override=transcript_override,
                )
                await self._stream_utterance_frames(
                    session,
                    handle,
                    audio_path=audio_path,
                    ground_truth_eos_ms=ground_truth_eos_ms,
                    accelerated_sim=accelerated_sim,
                )
                trace = await session.wait_turn_done(handle)
                turns.append(trace)
                timed_out = trace.timed_out
                err = trace.error
        except Exception as exc:
            err = f"replay_error: {exc}"

        return ReplayResult(
            scenario_id=scenario_id,
            session_id=session_id,
            variant=agent.config.effective_variant(),
            mode=agent.config.sidecar_mode,
            replay_kind="single_turn",
            accelerated_sim=accelerated_sim,
            turns=turns,
            total_wall_ms=(time.monotonic() - wall_t0) * 1000.0,
            error=err,
            timed_out=timed_out,
        )

    async def replay_public_scenario(
        self,
        agent: PipecatVoiceAgent,
        public_input: PublicScenarioInput,
        *,
        ground_truth_eos_ms: float | None = None,
        barge_in_audio_path: Path | str | None = None,
        barge_in_offset_ms: float | None = None,
        oracle_hints: list[dict[str, Any]] | None = None,
        transcript_override: str | None = None,
        accelerated_sim: bool = False,
    ) -> ReplayResult:
        if not public_input.audio_path:
            raise ValueError(f"public_input for '{public_input.scenario_id}' has no audio_path")
        auth_ctx = make_auth_context(
            tenant=public_input.tenant,
            principal=public_input.principal,
            scopes=list(public_input.scopes),
            policy_epoch=public_input.policy_epoch,
        )
        if barge_in_audio_path is not None and barge_in_offset_ms is not None:
            return await self.replay_interruption(
                agent,
                scenario_id=public_input.scenario_id,
                initial_audio_path=public_input.audio_path,
                barge_in_audio_path=barge_in_audio_path,
                barge_in_offset_ms=barge_in_offset_ms,
                session_id=public_input.session_id,
                auth_context=auth_ctx,
                ground_truth_eos_ms=ground_truth_eos_ms,
                prior_context=public_input.prior_context,
                oracle_hints=oracle_hints,
                accelerated_sim=accelerated_sim,
            )
        return await self.replay_single_turn(
            agent,
            scenario_id=public_input.scenario_id,
            audio_path=public_input.audio_path,
            session_id=public_input.session_id,
            auth_context=auth_ctx,
            ground_truth_eos_ms=ground_truth_eos_ms,
            transcript_override=transcript_override,
            prior_context=public_input.prior_context,
            oracle_hints=oracle_hints,
            accelerated_sim=accelerated_sim,
        )

    async def replay_multi_turn(
        self,
        agent: PipecatVoiceAgent,
        *,
        scenario_id: str,
        turns: list[ReplayTurnInput],
        session_id: str,
        auth_context: dict[str, Any] | None = None,
        prior_context: list[dict[str, str]] | None = None,
        accelerated_sim: bool = False,
    ) -> ReplayResult:
        wall_t0 = time.monotonic()
        turn_traces: list[TurnTraceRecord] = []
        err: str | None = None
        timed_out = False

        try:
            async with agent.open_session(
                session_id=session_id,
                auth_context=auth_context,
                prior_context=prior_context,
            ) as session:
                for item in turns:
                    effective_oracle = (
                        item.oracle_hints if agent.config.sidecar_mode == "oracle" else None
                    )
                    handle = session.begin_turn(
                        scenario_id=scenario_id,
                        user_audio_path=str(Path(item.audio_path).resolve()),
                        accelerated_sim=accelerated_sim,
                        oracle_hints=effective_oracle,
                    )
                    await self._stream_utterance_frames(
                        session,
                        handle,
                        audio_path=item.audio_path,
                        ground_truth_eos_ms=item.ground_truth_eos_ms,
                        accelerated_sim=accelerated_sim,
                    )
                    trace = await session.wait_turn_done(handle)
                    turn_traces.append(trace)
                    if trace.timed_out:
                        timed_out = True
                    if trace.error and err is None:
                        err = trace.error
        except Exception as exc:
            err = f"replay_multi_turn_error: {exc}"

        return ReplayResult(
            scenario_id=scenario_id,
            session_id=session_id,
            variant=agent.config.effective_variant(),
            mode=agent.config.sidecar_mode,
            replay_kind="multi_turn",
            accelerated_sim=accelerated_sim,
            turns=turn_traces,
            total_wall_ms=(time.monotonic() - wall_t0) * 1000.0,
            error=err,
            timed_out=timed_out,
        )

    async def replay_interruption(
        self,
        agent: PipecatVoiceAgent,
        *,
        scenario_id: str,
        initial_audio_path: Path | str,
        barge_in_audio_path: Path | str,
        barge_in_offset_ms: float = 350.0,
        session_id: str,
        auth_context: dict[str, Any] | None = None,
        ground_truth_eos_ms: float | None = None,
        prior_context: list[dict[str, str]] | None = None,
        oracle_hints: list[dict[str, Any]] | None = None,
        accelerated_sim: bool = False,
    ) -> ReplayResult:
        wall_t0 = time.monotonic()
        effective_oracle = oracle_hints if agent.config.sidecar_mode == "oracle" else None
        turn_traces: list[TurnTraceRecord] = []
        err: str | None = None
        timed_out = False

        try:
            async with agent.open_session(
                session_id=session_id,
                auth_context=auth_context,
                prior_context=prior_context,
            ) as session:
                handle1 = session.begin_turn(
                    scenario_id=scenario_id,
                    user_audio_path=str(Path(initial_audio_path).resolve()),
                    accelerated_sim=accelerated_sim,
                    oracle_hints=effective_oracle,
                )
                await self._stream_utterance_frames(
                    session,
                    handle1,
                    audio_path=initial_audio_path,
                    ground_truth_eos_ms=ground_truth_eos_ms,
                    accelerated_sim=accelerated_sim,
                )

                first_audio_waiter = asyncio.create_task(handle1.first_audio_event.wait())
                done_waiter = asyncio.create_task(handle1.done_event.wait())
                done_set, pending = await asyncio.wait(
                    {first_audio_waiter, done_waiter},
                    timeout=agent.config.turn_timeout_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for p in pending:
                    p.cancel()
                    try:
                        await p
                    except asyncio.CancelledError:
                        pass

                if handle1.first_audio_event.is_set() and not handle1.done_event.is_set():
                    first_mono = handle1.trace.first_audio_mono or time.monotonic()
                    target_barge_mono = first_mono + max(0.0, barge_in_offset_ms) / 1000.0
                    wait_s = target_barge_mono - time.monotonic()
                    if wait_s > 0.0005:
                        try:
                            await asyncio.wait_for(handle1.done_event.wait(), timeout=wait_s)
                        except TimeoutError:
                            pass

                if not handle1.done_event.is_set():
                    handle1.trace.barge_in_onset_mono = time.monotonic()
                    handle2 = session.begin_turn(
                        scenario_id=scenario_id,
                        user_audio_path=str(Path(barge_in_audio_path).resolve()),
                        accelerated_sim=accelerated_sim,
                        stage_as_barge_in=True,
                    )
                    await self._stream_utterance_frames(
                        session,
                        handle2,
                        audio_path=barge_in_audio_path,
                        accelerated_sim=accelerated_sim,
                    )
                    trace1 = await session.wait_turn_done(handle1)
                    trace2 = await session.wait_turn_done(handle2)
                    turn_traces.extend([trace1, trace2])
                else:
                    trace1 = await session.wait_turn_done(handle1)
                    turn_traces.append(trace1)
                    handle2 = session.begin_turn(
                        scenario_id=scenario_id,
                        user_audio_path=str(Path(barge_in_audio_path).resolve()),
                        accelerated_sim=accelerated_sim,
                    )
                    await self._stream_utterance_frames(
                        session,
                        handle2,
                        audio_path=barge_in_audio_path,
                        accelerated_sim=accelerated_sim,
                    )
                    trace2 = await session.wait_turn_done(handle2)
                    turn_traces.append(trace2)

                timed_out = any(t.timed_out for t in turn_traces)
                for t in turn_traces:
                    if t.error:
                        err = t.error
                        break
        except Exception as exc:
            err = f"replay_interruption_error: {exc}"

        return ReplayResult(
            scenario_id=scenario_id,
            session_id=session_id,
            variant=agent.config.effective_variant(),
            mode=agent.config.sidecar_mode,
            replay_kind="interruption",
            accelerated_sim=accelerated_sim,
            turns=turn_traces,
            total_wall_ms=(time.monotonic() - wall_t0) * 1000.0,
            error=err,
            timed_out=timed_out,
        )

    async def replay_branching_conversation(
        self,
        agent: PipecatVoiceAgent,
        *,
        spec: BranchingScenarioSpec,
        clip_library: dict[str, CachedUserClip],
        session_id: str,
        auth_context: dict[str, Any] | None = None,
        mock_admin: MockAdminClient | None = None,
        accelerated_sim: bool = False,
        max_turns: int = 8,
    ) -> ReplayResult:
        wall_t0 = time.monotonic()
        controller_overhead_s = 0.0
        admin_overhead_s = 0.0
        turn_traces: list[TurnTraceRecord] = []
        err: str | None = None
        timed_out = False
        outcome_dict: dict[str, Any] | None = None

        t_ctrl = time.monotonic()
        controller = DeterministicUserController(spec, clip_library)
        action = controller.start()
        controller_overhead_s += time.monotonic() - t_ctrl

        pending_prepared_by_id: dict[str, PreparedWritePreview] = {}

        try:
            async with agent.open_session(
                session_id=session_id,
                auth_context=auth_context,
            ) as session:
                step_count = 0
                while action.kind != "finish" and step_count < max_turns:
                    step_count += 1

                    if action.kind == "authorize_write" and action.action_id:
                        pw = pending_prepared_by_id.get(action.action_id)
                        if (
                            pw is not None
                            and pw.plan_hash
                            and agent.config.sidecar_mode == "prepared-writes"
                        ):
                            try:
                                await session.authorize_prepared_write(
                                    action_id=pw.action_id,
                                    plan_hash=pw.plan_hash,
                                    auth_context=auth_context,
                                )
                            except Exception as exc:
                                err = f"authorize_commit_error: {exc}"

                    if not action.audio_path:
                        break

                    barge_spec = spec.barge_in
                    should_watch_barge = (
                        barge_spec is not None
                        and not controller.outcome().barge_in_triggered
                        and action.kind == "speak_clip"
                    )

                    handle = session.begin_turn(
                        scenario_id=spec.scenario_id,
                        user_audio_path=action.audio_path,
                        accelerated_sim=accelerated_sim,
                    )
                    await self._stream_utterance_frames(
                        session,
                        handle,
                        audio_path=action.audio_path,
                        accelerated_sim=accelerated_sim,
                    )

                    barge_action = None
                    if should_watch_barge and barge_spec is not None:
                        first_waiter = asyncio.create_task(handle.first_audio_event.wait())
                        done_waiter = asyncio.create_task(handle.done_event.wait())
                        _, pending = await asyncio.wait(
                            {first_waiter, done_waiter},
                            timeout=agent.config.turn_timeout_s,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                            try:
                                await p
                            except asyncio.CancelledError:
                                pass

                        if handle.first_audio_event.is_set() and not handle.done_event.is_set():
                            first_mono = handle.trace.first_audio_mono or time.monotonic()
                            target_mono = first_mono + max(0.0, barge_spec.trigger_offset_ms) / 1000.0
                            sleep_s = target_mono - time.monotonic()
                            if sleep_s > 0.0005:
                                try:
                                    await asyncio.wait_for(handle.done_event.wait(), timeout=sleep_s)
                                except TimeoutError:
                                    pass
                            if not handle.done_event.is_set():
                                speaking_ms = (time.monotonic() - first_mono) * 1000.0
                                t_c = time.monotonic()
                                barge_action = controller.check_barge_in(
                                    speaking_ms,
                                    handle.trace.assistant_text,
                                )
                                controller_overhead_s += time.monotonic() - t_c

                    if barge_action is not None and barge_action.audio_path:
                        handle.trace.barge_in_onset_mono = time.monotonic()
                        barge_handle = session.begin_turn(
                            scenario_id=spec.scenario_id,
                            user_audio_path=barge_action.audio_path,
                            accelerated_sim=accelerated_sim,
                            stage_as_barge_in=True,
                        )
                        await self._stream_utterance_frames(
                            session,
                            barge_handle,
                            audio_path=barge_action.audio_path,
                            accelerated_sim=accelerated_sim,
                        )
                        trace1 = await session.wait_turn_done(handle)
                        trace2 = await session.wait_turn_done(barge_handle)
                        turn_traces.extend([trace1, trace2])
                        latest_trace = trace2
                    else:
                        latest_trace = await session.wait_turn_done(handle)
                        turn_traces.append(latest_trace)

                    if latest_trace.timed_out:
                        timed_out = True
                    if latest_trace.error and err is None:
                        err = latest_trace.error

                    for pw in latest_trace.prepared_writes:
                        if pw.action_id:
                            pending_prepared_by_id[pw.action_id] = pw

                    mock_state: dict[str, Any] = {}
                    if mock_admin is not None:
                        t_adm = time.monotonic()
                        try:
                            mock_state = await mock_admin.get_state()
                        except Exception:
                            mock_state = {}
                        admin_overhead_s += time.monotonic() - t_adm

                    t_c = time.monotonic()
                    obs = AgentObservation(
                        agent_text=latest_trace.assistant_text,
                        agent_speaking_ms=latest_trace.assistant_audio_duration_ms,
                        tool_calls=[tc.to_dict() for tc in latest_trace.tool_calls],
                        prepared_writes=[
                            PreparedWriteSpec(
                                action_id=pw.action_id,
                                tool=pw.tool,
                                args=pw.args,
                            )
                            for pw in latest_trace.prepared_writes
                        ],
                        mock_state=mock_state,
                        turn_complete=True,
                    )
                    action = controller.on_agent_observation(obs)
                    controller_overhead_s += time.monotonic() - t_c

            outcome_dict = controller.outcome().model_dump()
        except Exception as exc:
            err = f"replay_branching_error: {exc}"
            outcome_dict = controller.outcome().model_dump()

        return ReplayResult(
            scenario_id=spec.scenario_id,
            session_id=session_id,
            variant=agent.config.effective_variant(),
            mode=agent.config.sidecar_mode,
            replay_kind="branching",
            accelerated_sim=accelerated_sim,
            turns=turn_traces,
            controller_outcome=outcome_dict,
            user_controller_overhead_ms=controller_overhead_s * 1000.0,
            mock_admin_overhead_ms=admin_overhead_s * 1000.0,
            total_wall_ms=(time.monotonic() - wall_t0) * 1000.0,
            error=err,
            timed_out=timed_out,
        )
