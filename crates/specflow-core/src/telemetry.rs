use std::collections::{VecDeque, hash_map::RandomState};
use std::hash::{BuildHasher, Hash};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::scheduler::SkipReason;
use crate::types::{ActionId, AuthContext, Candidate, CanonicalArgs, ReadLifecycleState, ToolId};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::cache::CacheKey;
use crate::clock::MonoTime;
use crate::predict::ArgValueState;
use crate::types::{ToolCallOrigin, TurnRef};

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TurnTrace {
    pub turn: Option<TurnRef>,
    pub audio_capture_mono: Option<MonoTime>,
    pub user_speech_end_mono: Option<MonoTime>,
    pub endpointing_decision_mono: Option<MonoTime>,
    pub interruption_start_mono: Option<MonoTime>,
    pub interruption_stop_mono: Option<MonoTime>,
    pub first_interim_asr_mono: Option<MonoTime>,
    pub intent_predicted_mono: Option<MonoTime>,
    pub stable_args_mono: Option<MonoTime>,
    pub candidate_dispatched_mono: Option<MonoTime>,
    pub tool_completed_mono: Option<MonoTime>,
    pub context_verified_mono: Option<MonoTime>,
    pub context_delivered_mono: Option<MonoTime>,
    pub model_request_mono: Option<MonoTime>,
    pub model_prefill_mono: Option<MonoTime>,
    pub model_first_token_mono: Option<MonoTime>,
    pub first_generated_audio_mono: Option<MonoTime>,
    pub first_playback_mono: Option<MonoTime>,
    pub first_grounded_audio_mono: Option<MonoTime>,
    pub response_end_mono: Option<MonoTime>,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub in_flight_joins: u64,
    pub revisions: u64,
    pub wasted_calls: u64,
    pub dropped_events: u64,
    pub audio_underruns: u64,
    pub upstream_latency_ms: Option<u64>,
    pub origin: Option<ToolCallOrigin>,
    pub notes: Vec<String>,
}

impl TurnTrace {
    pub fn grounded_audio_latency_ms(&self) -> Option<u64> {
        let start = self.user_speech_end_mono?;
        let end = self.first_grounded_audio_mono?;
        Some(end.saturating_sub_ms(start))
    }

    pub fn redacted(&self) -> Self {
        let mut copy = self.clone();
        copy.notes = copy
            .notes
            .into_iter()
            .map(|_| "[REDACTED]".to_owned())
            .collect();
        copy
    }
}

pub fn redact_json_value(value: &Value) -> Value {
    match value {
        Value::Null | Value::Bool(_) | Value::Number(_) => value.clone(),
        Value::String(_) => Value::String("[REDACTED]".to_owned()),
        Value::Array(items) => Value::Array(items.iter().map(redact_json_value).collect()),
        Value::Object(map) => {
            let mut out = Map::with_capacity(map.len());
            for (k, v) in map {
                out.insert(k.clone(), redact_json_value(v));
            }
            Value::Object(out)
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TraceLevel {
    #[default]
    Off,
    Lifecycle,
    Detailed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TraceId(#[serde(serialize_with = "hex_id")] u64);

fn hex_id<S: serde::Serializer>(id: &u64, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&format_args!("{id:016x}"))
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TraceTurn {
    pub session: TraceId,
    pub turn: u64,
    pub revision: u64,
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TracePhase {
    SpeculativeRead,
    AgentCall,
    Prepare,
    VerifyIntent,
    Authorize,
    Commit,
}

#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct ArgumentProvenance {
    known: usize,
    inferred: usize,
    predicted: usize,
    ambiguous: usize,
    missing: usize,
}

impl From<&Candidate> for ArgumentProvenance {
    fn from(candidate: &Candidate) -> Self {
        let mut counts = Self::default();
        for state in candidate.arg_states.values() {
            match state {
                ArgValueState::Known(_) => counts.known += 1,
                ArgValueState::InferredFromContext(_) => counts.inferred += 1,
                ArgValueState::Predicted(_) => counts.predicted += 1,
                ArgValueState::Ambiguous(_) => counts.ambiguous += 1,
                ArgValueState::Missing => counts.missing += 1,
            }
        }
        counts
    }
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TraceKind {
    Revision {
        rewound: bool,
        is_final: bool,
    },
    Hypothesis {
        intent: TraceId,
        hypothesis: TraceId,
        operation: TraceId,
        tool: TraceId,
        p_tool: f32,
        p_args: f32,
        p_stable: f32,
        ready: bool,
        argument_provenance: ArgumentProvenance,
    },
    SourceSignal {
        source: TraceId,
        tool: TraceId,
        confidence_milli: u16,
    },
    SchedulerSkip {
        hypothesis: TraceId,
        reason: SkipReason,
    },
    InvalidArguments {
        hypothesis: TraceId,
    },
    Decision {
        phase: TracePhase,
        operation: TraceId,
        allowed: bool,
    },
    Scheduled {
        execution: u64,
        hypothesis: TraceId,
        utility_ms: f64,
    },
    Dispatch {
        execution: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        predecessor: Option<u64>,
        hypothesis: TraceId,
        operation: TraceId,
        cache_key: TraceId,
    },
    AgentCacheKey {
        execution: TraceId,
        cache_key: TraceId,
    },
    TransitionPrediction {
        parent: TraceId,
        child: TraceId,
        probability: f32,
        lead_ms: u32,
        trigger: &'static str,
    },
    SpeculationDeferred {
        operation: TraceId,
        delay_ms: u64,
    },
    SpeculationFinished {
        execution: u64,
        state: ReadLifecycleState,
    },
    SpeculativeCacheStored {
        execution: u64,
        expires_mono_ns: MonoTime,
        payload_json_bytes: usize,
    },
    SpeculationReused {
        hypothesis: TraceId,
        operation: TraceId,
    },
    AgentCallStarted {
        execution: TraceId,
        operation: TraceId,
        tool: TraceId,
    },
    AgentCallFinished {
        execution: TraceId,
        operation: TraceId,
        origin: Option<ToolCallOrigin>,
        success: bool,
    },
    BeforeResponse,
    ContextEvidence {
        execution: u64,
    },
    ContextReady {
        evidence_count: usize,
    },
    AssistantOutput {
        is_final: bool,
    },
    TurnEnded,
    BargeIn,
    SessionClosed,
    SessionReset,
}

#[derive(Debug, Clone, Copy, Serialize)]
pub struct TraceEvent {
    pub version: u8,
    pub sequence: u64,
    pub mono_ns: MonoTime,
    pub turn: Option<TraceTurn>,
    #[serde(flatten)]
    pub event: TraceKind,
}

#[derive(Debug, Serialize)]
pub struct TraceBatch {
    pub events: Vec<TraceEvent>,
    pub oldest_sequence: u64,
    pub next_after: u64,
    pub producer_dropped: u64,
    pub overwritten: u64,
    pub cursor_gap: bool,
}

#[derive(Default)]
struct TraceBuffer {
    events: VecDeque<TraceEvent>,
    sequence: u64,
    overwritten: u64,
}

pub struct EventTrace {
    level: TraceLevel,
    capacity: usize,
    ids: RandomState,
    executions: AtomicU64,
    dropped: AtomicU64,
    buffer: Mutex<TraceBuffer>,
}

impl EventTrace {
    pub(crate) fn new(level: TraceLevel, capacity: usize) -> Self {
        Self {
            level,
            capacity,
            ids: RandomState::new(),
            executions: AtomicU64::default(),
            dropped: AtomicU64::default(),
            buffer: Mutex::new(TraceBuffer {
                events: VecDeque::with_capacity(capacity),
                ..TraceBuffer::default()
            }),
        }
    }

    pub(crate) fn detailed(&self) -> bool {
        self.level == TraceLevel::Detailed
    }

    pub(crate) fn id(&self, value: impl Hash) -> TraceId {
        TraceId(self.ids.hash_one(value))
    }

    pub(crate) fn action(&self, action: &ActionId) -> TraceId {
        self.id(("action", action))
    }

    pub(crate) fn intent(&self, turn: &TurnRef, tool: &ToolId, auth: &AuthContext) -> TraceId {
        self.id(("intent", &turn.session, turn.turn, tool, auth))
    }

    pub(crate) fn hypothesis(&self, c: &Candidate, auth: &AuthContext) -> TraceId {
        self.id((
            "hypothesis",
            &c.turn.session,
            c.turn.turn,
            &c.tool,
            &c.args,
            auth,
        ))
    }

    pub(crate) fn operation(
        &self,
        tool: &ToolId,
        args: &CanonicalArgs,
        auth: &AuthContext,
    ) -> TraceId {
        self.id(("operation", tool, args, auth))
    }

    pub(crate) fn cache_key(&self, key: &CacheKey) -> TraceId {
        self.id(("cache", key))
    }

    pub(crate) fn tool(&self, tool: &ToolId) -> TraceId {
        self.id(("tool", tool))
    }

    pub(crate) fn execution(&self) -> TraceId {
        TraceId(self.executions.fetch_add(1, Ordering::Relaxed) + 1)
    }

    pub(crate) fn record(&self, at: MonoTime, turn: Option<&TurnRef>, event: TraceKind) {
        let Ok(mut buffer) = self.buffer.try_lock() else {
            self.dropped.fetch_add(1, Ordering::Relaxed);
            return;
        };
        buffer.sequence += 1;
        if buffer.events.len() == self.capacity {
            buffer.events.pop_front();
            buffer.overwritten += 1;
        }
        let sequence = buffer.sequence;
        buffer.events.push_back(TraceEvent {
            version: 1,
            sequence,
            mono_ns: at,
            turn: turn.map(|turn| TraceTurn {
                session: self.id(("session", &turn.session)),
                turn: turn.turn,
                revision: turn.revision,
            }),
            event,
        });
    }

    pub fn read(&self, after: u64, limit: usize) -> TraceBatch {
        let buffer = self.buffer.lock().unwrap_or_else(|e| e.into_inner());
        let oldest_sequence = buffer.events.front().map_or(1, |event| event.sequence);
        let offset = after.saturating_add(1).saturating_sub(oldest_sequence);
        let events: Vec<_> = buffer
            .events
            .iter()
            .skip(usize::try_from(offset).unwrap_or(usize::MAX))
            .take(limit.clamp(1, 64))
            .copied()
            .collect();
        TraceBatch {
            next_after: events.last().map_or(after, |event| event.sequence),
            events,
            oldest_sequence,
            producer_dropped: self.dropped.load(Ordering::Relaxed),
            overwritten: buffer.overwritten,
            cursor_gap: after.saturating_add(1) < oldest_sequence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::SessionId;

    #[test]
    fn cursor_reports_overwrite_and_contention_without_exposing_session() {
        let trace = EventTrace::new(TraceLevel::Detailed, 64);
        let turn = TurnRef {
            session: SessionId::new("private-session"),
            turn: 8,
            revision: 3,
        };
        for i in 0..65 {
            trace.record(MonoTime(i), Some(&turn), TraceKind::BeforeResponse);
        }
        let guard = trace.buffer.lock().unwrap();
        trace.record(MonoTime(66), Some(&turn), TraceKind::TurnEnded);
        drop(guard);

        let page = trace.read(0, 3);
        assert!(page.cursor_gap);
        assert_eq!(page.oldest_sequence, 2);
        assert_eq!(page.next_after, 4);
        assert_eq!(page.overwritten, 1);
        assert_eq!(page.producer_dropped, 1);
        assert_eq!(trace.read(page.next_after, 3).events[0].sequence, 5);
        let event = serde_json::to_value(page.events[0]).unwrap();
        assert_eq!(event["turn"]["turn"], 8);
        assert_eq!(event["turn"]["revision"], 3);
        assert_eq!(event["mono_ns"], 1);
        assert_eq!(event["version"], 1);
        assert!(!event.to_string().contains("private-session"));
    }
}
