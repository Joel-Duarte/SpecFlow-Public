use std::collections::{HashMap, HashSet};

use crate::clock::MonoTime;

use crate::context::EvidenceCandidate;
use crate::predict::transition::TransitionHistory;
use crate::scheduler::{CancelHandle, DispatchId};
use crate::telemetry::TurnTrace;
use crate::types::{
    ActionId, AssistantDelta, AudioFrameRef, AuthContext, BargeIn, CanonicalArgs, PolicyEpoch,
    PrincipalId, SessionClosed, SessionId, SourceVersion, TenantId, ToolId, TranscriptDelta,
    TurnEnded, TurnRef,
};

#[derive(Debug, Clone)]
pub struct PreparedReadBinding {
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub expected_source_version: Option<SourceVersion>,
}

#[derive(Debug, Clone)]
pub struct PreparedTurnBinding {
    pub turn: TurnRef,
    pub tenant: TenantId,
    pub principal: PrincipalId,
    pub scope_fingerprint: String,
    pub policy_epoch: PolicyEpoch,
    pub cache_generation: String,
    pub catalog_version: u64,
    pub reads: HashMap<String, PreparedReadBinding>,
    pub writes: HashMap<String, ActionId>,
    pub consumed_read_ids: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct ActiveTask {
    pub dispatch_id: DispatchId,
    pub turn: TurnRef,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub auth: AuthContext,
    pub cancel_handle: CancelHandle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptUpdate {
    pub applied: bool,
    pub new_turn: bool,
    pub rewound: bool,
    pub common_prefix_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BargeInOutcome {
    pub cancelled_tasks: Vec<DispatchId>,
    pub retained_tasks: Vec<DispatchId>,
    pub cancelled_actions: Vec<ActionId>,
    pub cleared_evidence: usize,
}

#[derive(Debug)]
pub struct SessionState {
    pub session_id: SessionId,
    pub auth: Option<AuthContext>,
    pub turn_id: u64,
    pub revision: u64,
    pub stable_prefix_bytes: usize,
    pub transcript: String,
    pub assistant_text: String,
    pub turn_ended: bool,
    pub closed: bool,
    pub discontinuity_count: u64,
    pub active_tasks: HashMap<DispatchId, ActiveTask>,
    pub pending_evidence: Vec<EvidenceCandidate>,
    pub expected_calls: Vec<(ToolId, CanonicalArgs)>,
    pub prepared_actions: Vec<ActionId>,
    pub last_final_mono: Option<MonoTime>,
    pub trace: TurnTrace,
    pub(crate) transitions: Option<Box<TransitionHistory>>,
    pub prepared_binding: Option<PreparedTurnBinding>,
}

impl SessionState {
    pub fn new(session_id: SessionId, auth: Option<AuthContext>) -> Self {
        let trace = TurnTrace {
            turn: Some(TurnRef {
                session: session_id.clone(),
                turn: 0,
                revision: 0,
            }),
            ..TurnTrace::default()
        };
        Self {
            session_id,
            auth,
            turn_id: 0,
            revision: 0,
            stable_prefix_bytes: 0,
            transcript: String::new(),
            assistant_text: String::new(),
            turn_ended: false,
            closed: false,
            discontinuity_count: 0,
            active_tasks: HashMap::new(),
            pending_evidence: Vec::new(),
            expected_calls: Vec::new(),
            prepared_actions: Vec::new(),
            last_final_mono: None,
            trace,
            transitions: None,
            prepared_binding: None,
        }
    }

    pub fn current_turn_ref(&self) -> TurnRef {
        TurnRef {
            session: self.session_id.clone(),
            turn: self.turn_id,
            revision: self.revision,
        }
    }

    pub fn set_auth(&mut self, auth: AuthContext) {
        if self.auth.as_ref() != Some(&auth) {
            self.transitions = None;
            self.prepared_binding = None;
        }
        self.auth = Some(auth);
    }

    pub fn on_discontinuity(&mut self, dropped_events: u64) -> Vec<DispatchId> {
        if let Some(history) = &mut self.transitions {
            history.interrupt();
        }
        self.discontinuity_count = self.discontinuity_count.saturating_add(1);
        self.stable_prefix_bytes = 0;
        self.transcript.clear();
        self.pending_evidence.clear();
        self.expected_calls.clear();
        self.prepared_binding = None;
        self.trace.dropped_events = self.trace.dropped_events.max(dropped_events);
        self.cancel_all_tasks()
    }

    pub fn on_transcript_delta(&mut self, delta: &TranscriptDelta) -> TranscriptUpdate {
        if self.closed {
            return TranscriptUpdate {
                applied: false,
                new_turn: false,
                rewound: false,
                common_prefix_bytes: self.stable_prefix_bytes,
            };
        }

        if delta.turn.turn < self.turn_id {
            return TranscriptUpdate {
                applied: false,
                new_turn: false,
                rewound: false,
                common_prefix_bytes: self.stable_prefix_bytes,
            };
        }

        if delta.turn.turn == self.turn_id && delta.turn.revision < self.revision {
            return TranscriptUpdate {
                applied: false,
                new_turn: false,
                rewound: false,
                common_prefix_bytes: self.stable_prefix_bytes,
            };
        }

        let new_turn = delta.turn.turn > self.turn_id;
        if new_turn {
            self.turn_id = delta.turn.turn;
            self.revision = delta.turn.revision;
            self.transcript.clear();
            self.stable_prefix_bytes = 0;
            self.turn_ended = false;
            self.last_final_mono = None;
            self.pending_evidence.clear();
            self.expected_calls.clear();
            self.prepared_binding = None;
            self.trace = TurnTrace {
                turn: Some(delta.turn.clone()),
                dropped_events: self.trace.dropped_events,
                ..TurnTrace::default()
            };
        }

        let common = common_prefix_bytes(&self.transcript, &delta.text);
        let rewound = !new_turn
            && (common < self.stable_prefix_bytes
                || (!self.transcript.is_empty() && common < self.transcript.len()));

        self.revision = delta.turn.revision;
        self.prepared_binding = None;
        self.transcript.clear();
        self.transcript.push_str(&delta.text);

        let clamped_stable = clamp_to_char_boundary(&self.transcript, delta.stable_prefix_bytes);
        self.stable_prefix_bytes = clamped_stable;
        self.trace.turn = Some(delta.turn.clone());
        self.trace.revisions = self.trace.revisions.saturating_add(1);
        if self.trace.first_interim_asr_mono.is_none() {
            self.trace.first_interim_asr_mono = Some(delta.observed_at);
        }
        if delta.is_final {
            self.trace.user_speech_end_mono = Some(delta.observed_at);
        }

        TranscriptUpdate {
            applied: true,
            new_turn,
            rewound,
            common_prefix_bytes: common,
        }
    }

    pub fn on_assistant_delta(&mut self, delta: &AssistantDelta) {
        if self.closed {
            return;
        }
        self.assistant_text.clear();
        self.assistant_text.push_str(&delta.text);
        if self.trace.model_first_token_mono.is_none() {
            self.trace.model_first_token_mono = Some(delta.observed_at);
        }
        if delta.is_final {
            self.trace.response_end_mono = Some(delta.observed_at);
        }
    }

    pub fn on_audio_frame(&mut self, frame: &AudioFrameRef) {
        if self.closed {
            return;
        }
        if self.trace.audio_capture_mono.is_none() {
            self.trace.audio_capture_mono = Some(frame.observed_at);
        }
    }

    pub fn on_turn_ended(&mut self, ended: &TurnEnded) {
        if self.closed || ended.turn.turn < self.turn_id {
            return;
        }
        self.turn_id = ended.turn.turn;
        self.revision = self.revision.max(ended.turn.revision);
        self.turn_ended = true;
        self.trace.user_speech_end_mono = Some(ended.observed_at);
        self.trace.endpointing_decision_mono = Some(ended.observed_at);
    }

    pub fn on_barge_in(
        &mut self,
        barge_in: &BargeIn,
        keep_read_keys: &[(ToolId, CanonicalArgs)],
    ) -> BargeInOutcome {
        if let Some(history) = &mut self.transitions {
            history.interrupt();
        }
        self.trace.interruption_start_mono = Some(barge_in.observed_at);
        let cleared_evidence = self.pending_evidence.len();
        self.pending_evidence.clear();
        self.expected_calls.clear();
        self.prepared_binding = None;
        self.assistant_text.clear();

        let cancelled_actions = std::mem::take(&mut self.prepared_actions);

        let mut cancelled_tasks = Vec::new();
        let mut retained_tasks = Vec::new();
        self.active_tasks.retain(|&id, task| {
            let keep = keep_read_keys
                .iter()
                .any(|(tool, args)| tool == &task.tool && args == &task.args);
            if keep {
                retained_tasks.push(id);
                true
            } else {
                task.cancel_handle.cancel();
                cancelled_tasks.push(id);
                false
            }
        });

        BargeInOutcome {
            cancelled_tasks,
            retained_tasks,
            cancelled_actions,
            cleared_evidence,
        }
    }

    pub fn on_session_closed(&mut self, closed: &SessionClosed) -> Vec<DispatchId> {
        self.closed = true;
        self.transitions = None;
        self.trace.response_end_mono = Some(closed.observed_at);
        self.pending_evidence.clear();
        self.prepared_actions.clear();
        self.prepared_binding = None;
        self.cancel_all_tasks()
    }

    pub fn register_task(&mut self, task: ActiveTask) {
        self.active_tasks.insert(task.dispatch_id, task);
    }

    pub fn complete_task(&mut self, dispatch_id: DispatchId) -> Option<ActiveTask> {
        self.active_tasks.remove(&dispatch_id)
    }

    pub fn cancel_tasks_not_in(
        &mut self,
        keep_keys: &[(ToolId, CanonicalArgs)],
    ) -> Vec<DispatchId> {
        let mut cancelled = Vec::new();
        self.active_tasks.retain(|&id, task| {
            let keep = keep_keys
                .iter()
                .any(|(tool, args)| tool == &task.tool && args == &task.args);
            if keep {
                true
            } else {
                task.cancel_handle.cancel();
                cancelled.push(id);
                false
            }
        });
        cancelled
    }

    pub fn cancel_all_tasks(&mut self) -> Vec<DispatchId> {
        let mut cancelled = Vec::with_capacity(self.active_tasks.len());
        for (id, task) in self.active_tasks.drain() {
            task.cancel_handle.cancel();
            cancelled.push(id);
        }
        cancelled
    }

    pub fn add_evidence(&mut self, candidate: EvidenceCandidate) {
        if self.closed {
            return;
        }
        if candidate.turn.turn == self.turn_id {
            self.pending_evidence.push(candidate);
        }
    }

    pub fn add_prepared_action(&mut self, action_id: ActionId) {
        if !self.prepared_actions.contains(&action_id) {
            self.prepared_actions.push(action_id);
        }
    }

    pub fn remove_prepared_action(&mut self, action_id: &ActionId) {
        self.prepared_actions.retain(|id| id != action_id);
    }

    pub fn evidence_candidates(&self) -> &[EvidenceCandidate] {
        &self.pending_evidence
    }

    pub fn set_expected_calls(&mut self, calls: Vec<(ToolId, CanonicalArgs)>) {
        self.expected_calls = calls;
    }

    pub fn expected_calls(&self) -> &[(ToolId, CanonicalArgs)] {
        &self.expected_calls
    }

    pub fn trace(&self) -> &TurnTrace {
        &self.trace
    }
}

pub fn common_prefix_bytes(a: &str, b: &str) -> usize {
    let mut len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        len += ca.len_utf8();
    }
    len
}

pub(crate) fn clamp_to_char_boundary(text: &str, requested: usize) -> usize {
    let mut idx = requested.min(text.len());
    while idx > 0 && !text.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;
    use crate::clock::MonoTime;
    use serde_json::json;

    fn test_task_auth() -> AuthContext {
        AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::new(),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    #[test]
    fn revision_rewind_detects_common_prefix_and_utf8_boundaries() {
        let mut session = SessionState::new(SessionId::new("s1"), None);

        let d1 = TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            stable_prefix_bytes: 18,
            text: "weather in Porto".to_owned(),
            is_final: false,
            audio_end_sample: 1600,
            observed_at: MonoTime::from_ms(100),
        };
        let u1 = session.on_transcript_delta(&d1);
        assert!(u1.applied);
        assert!(u1.new_turn);
        assert!(!u1.rewound);
        assert_eq!(session.stable_prefix_bytes, "weather in Porto".len());

        let d2 = TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 2,
            },
            stable_prefix_bytes: 11,
            text: "weather in Lisbon".to_owned(),
            is_final: false,
            audio_end_sample: 3200,
            observed_at: MonoTime::from_ms(200),
        };
        let u2 = session.on_transcript_delta(&d2);
        assert!(u2.applied);
        assert!(!u2.new_turn);
        assert!(u2.rewound);
        assert_eq!(u2.common_prefix_bytes, "weather in ".len());
        assert_eq!(session.transcript, "weather in Lisbon");
        assert_eq!(session.revision, 2);
    }

    #[test]
    fn barge_in_cancels_obsolete_tasks_and_drafts_but_keeps_valid_reads() {
        let mut session = SessionState::new(SessionId::new("s1"), None);
        let turn = TurnRef {
            session: SessionId::new("s1"),
            turn: 1,
            revision: 1,
        };

        let (h_keep, _t_keep) = CancelHandle::new();
        let (h_drop, _t_drop) = CancelHandle::new();

        let keep_args = CanonicalArgs::from_value(&json!({"location": "Lisbon"})).unwrap();
        let drop_args = CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap();

        session.register_task(ActiveTask {
            dispatch_id: DispatchId(1),
            turn: turn.clone(),
            tool: ToolId::new("weather.forecast"),
            args: keep_args.clone(),
            auth: test_task_auth(),
            cancel_handle: h_keep.clone(),
        });
        session.register_task(ActiveTask {
            dispatch_id: DispatchId(2),
            turn,
            tool: ToolId::new("weather.forecast"),
            args: drop_args,
            auth: test_task_auth(),
            cancel_handle: h_drop.clone(),
        });
        session.add_prepared_action(ActionId::new("act-1"));

        let outcome = session.on_barge_in(
            &BargeIn {
                session: SessionId::new("s1"),
                turn: 1,
                observed_at: MonoTime::from_ms(300),
            },
            &[(ToolId::new("weather.forecast"), keep_args)],
        );

        assert_eq!(outcome.cancelled_tasks, vec![DispatchId(2)]);
        assert_eq!(outcome.retained_tasks, vec![DispatchId(1)]);
        assert_eq!(outcome.cancelled_actions, vec![ActionId::new("act-1")]);
        assert!(!h_keep.is_cancelled());
        assert!(h_drop.is_cancelled());
    }

    #[test]
    fn session_closed_cancels_all_background_tasks() {
        let mut session = SessionState::new(SessionId::new("s1"), None);
        let (h1, _t1) = CancelHandle::new();
        let (h2, _t2) = CancelHandle::new();

        session.register_task(ActiveTask {
            dispatch_id: DispatchId(1),
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            tool: ToolId::new("calendar.next_event"),
            args: CanonicalArgs::empty_object(),
            auth: test_task_auth(),
            cancel_handle: h1.clone(),
        });
        session.register_task(ActiveTask {
            dispatch_id: DispatchId(2),
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::empty_object(),
            auth: test_task_auth(),
            cancel_handle: h2.clone(),
        });

        let cancelled = session.on_session_closed(&SessionClosed {
            session: SessionId::new("s1"),
            observed_at: MonoTime::from_ms(500),
        });

        assert_eq!(cancelled.len(), 2);
        assert!(session.closed);
        assert!(h1.is_cancelled());
        assert!(h2.is_cancelled());
    }
}
