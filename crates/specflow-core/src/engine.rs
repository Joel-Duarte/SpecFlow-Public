use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::actions::{ActionState, PrepareRequest, PreparedAction, WriteManager};
use crate::cache::{CacheKey, CacheLookup, CoalesceRole, ScopedCache};
#[cfg(test)]
use crate::canonicalize::canonicalize_canonical_args;
use crate::canonicalize::canonicalize_canonical_args_with_policy;
use crate::clock::{Clock, MonoTime};
use crate::config::{DependentDispatch, DependentPrediction, OperationMode, SpecflowConfig};
use crate::context::{
    CompileResult, ContextCompiler, ContextCompilerConfig, EvidenceCandidate, IntentExpectation,
};
use crate::error::{Result, SpecflowError};
use crate::fast_path::{FastPathDecision, FastPathRegistry, FastPathRequest};
use crate::ingest::{IngestOutcome, IngestQueue, IngestReceiver, IngestSnapshot};
use crate::policy::{DependentRead, PolicyEngine, SpeculativeDecision, SpeculativeReadGrant};
use crate::predict::transition::{DependentPlan, LearnedParamEdge};
use crate::scheduler::{
    CancelHandle, DispatchId, ScheduleCandidate, ScheduleDecision, SchedulerConfig, UtilityInput,
    UtilityScheduler,
};
use crate::session::{ActiveTask, PreparedReadBinding, PreparedTurnBinding, SessionState};
use crate::telemetry::{EventTrace, TraceKind, TraceLevel, TracePhase, TurnTrace};
use crate::traits::{
    BoxFuture, KnowledgeQuery, LocalKnowledgeStore, PredictionInput, Predictor, ToolExecutor,
    WriteLedger,
};
use crate::types::{
    ActionId, Approval, AuthContext, Candidate, CandidateSource, CanonicalArgs, CompiledContext,
    Event, EvidenceBundleSummary, EvidenceItem, PolicyEpoch, PreparedOpStatus, PreparedReadSummary,
    PreparedSnapshot, PreparedWriteSummary, PrincipalId, ReadLifecycleState, SchemaVersion,
    SelectedOpOutcome, SessionId, SourceVersion, TenantId, ToolCallOrigin, ToolCallRequest,
    ToolCallResponse, ToolId, ToolSpec, TranscriptDelta, TurnRef, UpstreamId,
};

const DEFAULT_INGEST_CAPACITY: usize = 256;
const DEFAULT_WRITE_PREPARE_TTL_MS: u64 = 60_000;

struct DynWriteLedger(Arc<dyn WriteLedger>);

impl WriteLedger for DynWriteLedger {
    fn create_draft(&self, record: PreparedAction) -> BoxFuture<'_, Result<()>> {
        self.0.create_draft(record)
    }

    fn transition(
        &self,
        action_id: ActionId,
        from: ActionState,
        to: ActionState,
        detail: Option<String>,
    ) -> BoxFuture<'_, Result<()>> {
        self.0.transition(action_id, from, to, detail)
    }

    fn get(&self, action_id: ActionId) -> BoxFuture<'_, Result<Option<PreparedAction>>> {
        self.0.get(action_id)
    }

    fn list_unresolved(&self) -> BoxFuture<'_, Result<Vec<PreparedAction>>> {
        self.0.list_unresolved()
    }

    fn mark_unknown_outcome(
        &self,
        action_id: ActionId,
        reason: String,
    ) -> BoxFuture<'_, Result<()>> {
        self.0.mark_unknown_outcome(action_id, reason)
    }

    fn reconcile(
        &self,
        action_id: ActionId,
        final_state: ActionState,
        detail: String,
    ) -> BoxFuture<'_, Result<()>> {
        self.0.reconcile(action_id, final_state, detail)
    }
}

struct DynToolExecutor(Arc<dyn ToolExecutor>);

impl ToolExecutor for DynToolExecutor {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
        self.0.list_tools()
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
        self.0.call(req)
    }

    fn cancel_hint(&self, turn: &TurnRef, tool: &ToolId) -> BoxFuture<'_, ()> {
        self.0.cancel_hint(turn, tool)
    }

    fn health(&self) -> BoxFuture<'_, Result<()>> {
        self.0.health()
    }
}

#[derive(Debug, Default)]
struct EngineCounters {
    cache_hits: AtomicU64,
    cache_misses: AtomicU64,
    inflight_joins: AtomicU64,
    local_memory_hits: AtomicU64,
    speculative_dispatches: AtomicU64,
    speculative_completed: AtomicU64,
    speculative_cancelled: AtomicU64,
    speculative_failed: AtomicU64,
    oracle_dispatches: AtomicU64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineStatsSnapshot {
    pub active_sessions: usize,
    pub cache_entries: usize,
    pub cache_bytes: usize,
    pub inflight_requests: usize,
    pub scheduler_in_flight: usize,
    pub ingest_enqueued: u64,
    pub ingest_dropped: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub inflight_joins: u64,
    pub local_memory_hits: u64,
    pub speculative_dispatches: u64,
    pub speculative_completed: u64,
    pub speculative_cancelled: u64,
    pub speculative_failed: u64,
    pub oracle_dispatches: u64,
}

mod continuous;

#[derive(Clone)]
enum Prerequisite {
    Speculative(DispatchId),
    Observed(Arc<()>),
    DeferredSpeculative(DispatchId, Arc<()>),
    DeferredTranscript(Arc<()>),
}

#[derive(Clone)]
pub struct SpecflowEngine {
    config: Arc<SpecflowConfig>,
    policy: Arc<PolicyEngine>,
    cache: ScopedCache,
    predictor: Arc<Mutex<Box<dyn Predictor>>>,
    scheduler: Arc<Mutex<UtilityScheduler>>,
    context_compiler: ContextCompiler,
    executor: Arc<dyn ToolExecutor>,
    write_manager: Arc<WriteManager<DynWriteLedger, DynToolExecutor>>,
    knowledge_store: Option<Arc<dyn LocalKnowledgeStore>>,
    clock: Arc<dyn Clock>,
    catalog: Arc<RwLock<BTreeMap<ToolId, ToolSpec>>>,
    catalog_version: Arc<AtomicU64>,
    cache_generation: Arc<AtomicU64>,
    sessions: Arc<Mutex<HashMap<SessionId, SessionState>>>,
    ingest: IngestQueue,
    ingest_rx: Arc<tokio::sync::Mutex<Option<IngestReceiver>>>,
    next_action_seq: Arc<AtomicU64>,
    counters: Arc<EngineCounters>,
    event_trace: Option<Arc<EventTrace>>,
    source_calibrator: Arc<Mutex<SourceCalibrator>>,
    learned_param_edges: Arc<Mutex<LearnedParamEdgeMap>>,
}

type LearnedParamEdgeMap =
    HashMap<(TenantId, PrincipalId, PolicyEpoch, u64), Vec<LearnedParamEdge>>;

#[derive(Debug, Default)]
struct SourceStats {
    dispatches: u64,
    hits: u64,
    ewma_precision: f32,
}

#[derive(Debug, Default)]
struct SourceCalibrator {
    sources: HashMap<String, SourceStats>,
    turn_fused: HashMap<(SessionId, u64, ToolId, CanonicalArgs), f32>,
    key_sources: HashMap<CacheKey, String>,
}

impl SourceCalibrator {
    fn register_candidate(
        &mut self,
        turn: &TurnRef,
        tool: &ToolId,
        args: &CanonicalArgs,
        raw_conf: f32,
        source: &str,
    ) -> (f32, bool) {
        let calibrated = if let Some(st) = self.sources.get(source)
            && st.dispatches >= 4
        {
            (0.85 * raw_conf + 0.15 * st.ewma_precision).clamp(0.05, 0.99)
        } else {
            raw_conf.clamp(0.05, 0.99)
        };
        if self.turn_fused.len() > 2048 {
            self.turn_fused.clear();
        }
        let key = (turn.session.clone(), turn.turn, tool.clone(), args.clone());
        let prev = self.turn_fused.get(&key).copied();
        let fused = match prev {
            Some(p) => 1.0 - (1.0 - p) * (1.0 - calibrated),
            None => calibrated,
        };
        self.turn_fused.insert(key, fused);
        (fused.clamp(0.05, 0.99), prev.is_some())
    }

    fn record_dispatch(&mut self, cache_key: CacheKey, source: &str) {
        let st = self
            .sources
            .entry(source.to_owned())
            .or_insert(SourceStats {
                dispatches: 0,
                hits: 0,
                ewma_precision: 0.75,
            });
        st.dispatches = st.dispatches.saturating_add(1);
        if self.key_sources.len() > 2048 {
            self.key_sources.clear();
        }
        self.key_sources.insert(cache_key, source.to_owned());
    }

    fn record_outcome(&mut self, cache_key: &CacheKey, hit: bool) {
        if let Some(src) = self.key_sources.get(cache_key)
            && let Some(st) = self.sources.get_mut(src)
        {
            if hit {
                st.hits = st.hits.saturating_add(1);
            }
            let sample = if hit { 1.0 } else { 0.0 };
            st.ewma_precision = 0.85 * st.ewma_precision + 0.15 * sample;
        }
    }
}

impl SpecflowEngine {
    pub fn new(
        config: SpecflowConfig,
        policy: Arc<PolicyEngine>,
        predictor: Box<dyn Predictor>,
        executor: Arc<dyn ToolExecutor>,
        write_ledger: Arc<dyn WriteLedger>,
        knowledge_store: Option<Arc<dyn LocalKnowledgeStore>>,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        Self::with_ingest_capacity(
            config,
            policy,
            predictor,
            executor,
            write_ledger,
            knowledge_store,
            clock,
            DEFAULT_INGEST_CAPACITY,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_ingest_capacity(
        config: SpecflowConfig,
        policy: Arc<PolicyEngine>,
        predictor: Box<dyn Predictor>,
        executor: Arc<dyn ToolExecutor>,
        write_ledger: Arc<dyn WriteLedger>,
        knowledge_store: Option<Arc<dyn LocalKnowledgeStore>>,
        clock: Arc<dyn Clock>,
        ingest_capacity: usize,
    ) -> Result<Self> {
        config.validate()?;
        let cache = ScopedCache::with_max_mib(config.memory.max_cache_mib);
        let default_sched = SchedulerConfig::default();
        let mut scheduler_cfg = SchedulerConfig {
            max_parallel_tools: config.engine.max_parallel_tools,
            max_calls_per_turn: config.speculation.max_calls_per_turn,
            max_cost_units_per_turn: config
                .speculation
                .max_cost_units_per_turn
                .unwrap_or(default_sched.max_cost_units_per_turn),
            min_joint_confidence: config.prediction.min_joint_confidence,
            parallel_alternatives: config.engine.mode != OperationMode::Observe
                && config.speculation.transparent_beam,
            ..default_sched
        };
        if let Some(profile) = config.speculation.policy_profile {
            scheduler_cfg.apply_profile(profile);
            scheduler_cfg.max_parallel_tools = config.engine.max_parallel_tools;
            scheduler_cfg.parallel_alternatives =
                scheduler_cfg.parallel_alternatives && config.engine.mode != OperationMode::Observe;
        }
        let context_compiler = ContextCompiler::new(ContextCompilerConfig::from(&config.context));
        let write_manager = WriteManager::new(
            Arc::new(DynWriteLedger(write_ledger)),
            Arc::new(DynToolExecutor(Arc::clone(&executor))),
            Arc::clone(&clock),
        );
        let (ingest, rx) = IngestQueue::bounded(ingest_capacity);

        let event_trace = (config.telemetry.trace_level != TraceLevel::Off).then(|| {
            Arc::new(EventTrace::new(
                config.telemetry.trace_level,
                config.telemetry.trace_capacity,
            ))
        });
        Ok(Self {
            config: Arc::new(config),
            policy,
            cache,
            predictor: Arc::new(Mutex::new(predictor)),
            scheduler: Arc::new(Mutex::new(UtilityScheduler::new(scheduler_cfg))),
            context_compiler,
            executor,
            write_manager: Arc::new(write_manager),
            knowledge_store,
            clock,
            catalog: Arc::new(RwLock::new(BTreeMap::new())),
            catalog_version: Arc::new(AtomicU64::new(1)),
            cache_generation: Arc::new(AtomicU64::new(0)),
            sessions: Arc::new(Mutex::new(HashMap::new())),
            ingest,
            ingest_rx: Arc::new(tokio::sync::Mutex::new(Some(rx))),
            next_action_seq: Arc::new(AtomicU64::new(1)),
            counters: Arc::new(EngineCounters::default()),
            event_trace,
            source_calibrator: Arc::new(Mutex::new(SourceCalibrator::default())),
            learned_param_edges: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    pub fn config(&self) -> &SpecflowConfig {
        &self.config
    }

    pub fn policy(&self) -> &Arc<PolicyEngine> {
        &self.policy
    }

    pub fn cache(&self) -> &ScopedCache {
        &self.cache
    }

    pub fn register_tools(&self, tools: Vec<ToolSpec>) {
        let replacement: BTreeMap<_, _> = tools
            .iter()
            .map(|spec| (spec.id.clone(), spec.clone()))
            .collect();
        let Ok(mut predictor) = self.predictor.lock() else {
            return;
        };
        let Ok(mut catalog) = self.catalog.write() else {
            return;
        };
        if *catalog == replacement {
            return;
        }
        *catalog = replacement;
        self.catalog_version.fetch_add(1, Ordering::SeqCst);
        self.cache_generation.fetch_add(1, Ordering::SeqCst);
        drop(catalog);
        self.cache.clear();
        predictor.on_catalog_changed(&tools);
    }

    pub fn register_session_auth(&self, session_id: SessionId, auth: AuthContext) {
        if let Ok(mut sessions) = self.sessions.lock() {
            sessions
                .entry(session_id.clone())
                .or_insert_with(|| SessionState::new(session_id, None))
                .set_auth(auth);
        }
    }

    pub fn try_ingest(&self, event: Event) -> IngestOutcome {
        self.ingest.try_ingest(event)
    }

    pub fn try_ingest_with_auth(&self, event: Event, auth: AuthContext) -> IngestOutcome {
        self.ingest.try_ingest_with_auth(event, auth)
    }

    pub fn ingest_stats(&self) -> IngestSnapshot {
        self.ingest.snapshot()
    }

    pub async fn spawn_ingest_loop(self: &Arc<Self>) -> Option<tokio::task::JoinHandle<()>> {
        let mut rx = self.ingest_rx.lock().await.take()?;
        let engine = Arc::clone(self);
        Some(tokio::spawn(async move {
            while let Some(envelope) = rx.recv().await {
                engine.process_event(envelope.event, envelope.auth).await;
            }
        }))
    }

    pub fn event_trace(&self) -> Option<&Arc<EventTrace>> {
        self.event_trace.as_ref()
    }

    fn trace(&self, turn: Option<&TurnRef>, event: TraceKind) {
        if let Some(trace) = &self.event_trace {
            trace.record(self.clock.now_mono(), turn, event);
        }
    }

    fn trace_hypotheses(&self, at: MonoTime, candidates: &[Candidate], auth: &AuthContext) {
        if let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed()) {
            for c in candidates {
                trace.record(
                    at,
                    Some(&c.turn),
                    TraceKind::Hypothesis {
                        intent: trace.intent(&c.turn, &c.tool, auth),
                        hypothesis: trace.hypothesis(c, auth),
                        operation: trace.operation(&c.tool, &c.args, auth),
                        tool: trace.tool(&c.tool),
                        p_tool: c.p_tool,
                        p_args: c.p_args_given_tool,
                        p_stable: c.p_stable_given_args,
                        ready: c.ready,
                        argument_provenance: c.into(),
                    },
                );
            }
        }
    }

    fn trace_action(&self, action: &ActionId, phase: TracePhase, allowed: bool) {
        if let Some(trace) = &self.event_trace {
            self.trace(
                None,
                TraceKind::Decision {
                    phase,
                    operation: trace.action(action),
                    allowed,
                },
            );
        }
    }

    pub fn session_trace(&self, session_id: &SessionId) -> Option<TurnTrace> {
        let sessions = self.sessions.lock().ok()?;
        let trace = sessions.get(session_id)?.trace();
        if self.config.telemetry.redact {
            Some(trace.redacted())
        } else {
            Some(trace.clone())
        }
    }

    pub fn stats_snapshot(&self) -> EngineStatsSnapshot {
        let active_sessions = self
            .sessions
            .lock()
            .map(|map| map.values().filter(|s| !s.closed).count())
            .unwrap_or(0);
        let scheduler_in_flight = self
            .scheduler
            .lock()
            .map(|sched| sched.in_flight_count())
            .unwrap_or(0);
        let ingest = self.ingest.snapshot();
        EngineStatsSnapshot {
            active_sessions,
            cache_entries: self.cache.len(),
            cache_bytes: self.cache.total_bytes(),
            inflight_requests: self.cache.inflight_len(),
            scheduler_in_flight,
            ingest_enqueued: ingest.ingested_events,
            ingest_dropped: ingest.dropped_events,
            cache_hits: self.counters.cache_hits.load(Ordering::Relaxed),
            cache_misses: self.counters.cache_misses.load(Ordering::Relaxed),
            inflight_joins: self.counters.inflight_joins.load(Ordering::Relaxed),
            local_memory_hits: self.counters.local_memory_hits.load(Ordering::Relaxed),
            speculative_dispatches: self.counters.speculative_dispatches.load(Ordering::Relaxed),
            speculative_completed: self.counters.speculative_completed.load(Ordering::Relaxed),
            speculative_cancelled: self.counters.speculative_cancelled.load(Ordering::Relaxed),
            speculative_failed: self.counters.speculative_failed.load(Ordering::Relaxed),
            oracle_dispatches: self.counters.oracle_dispatches.load(Ordering::Relaxed),
        }
    }

    pub fn invalidate_cache_generation(&self) {
        self.cache_generation.fetch_add(1, Ordering::SeqCst);
        self.cache.clear();
        if let Ok(mut sessions) = self.sessions.lock() {
            for state in sessions.values_mut() {
                state.prepared_binding = None;
                state.pending_evidence.clear();
            }
        }
    }

    pub fn register_session_prepared_action(
        &self,
        session_id: &SessionId,
        action_id: ActionId,
        auth: &AuthContext,
    ) -> bool {
        if !auth.is_identified() {
            return false;
        }
        let Ok(mut sessions) = self.sessions.lock() else {
            return false;
        };
        let state = sessions
            .entry(session_id.clone())
            .or_insert_with(|| SessionState::new(session_id.clone(), Some(auth.clone())));
        if state.closed {
            return false;
        }
        if let Some(existing) = &state.auth
            && (existing.tenant != auth.tenant || existing.principal != auth.principal)
        {
            return false;
        }
        if state.auth.is_none() {
            state.set_auth(auth.clone());
        }
        state.add_prepared_action(action_id);
        true
    }

    pub fn reset_session(&self, session_id: &SessionId) {
        if self.event_trace.is_some() {
            let turn = TurnRef {
                session: session_id.clone(),
                turn: 0,
                revision: 0,
            };
            self.trace(Some(&turn), TraceKind::SessionReset);
        }
        if let Ok(mut sessions) = self.sessions.lock()
            && let Some(mut state) = sessions.remove(session_id)
        {
            state.cancel_all_tasks();
        }
        if let Ok(mut sched) = self.scheduler.lock() {
            sched.cancel_session(session_id);
        }
        if let Ok(mut predictor) = self.predictor.lock() {
            predictor.reset_session(session_id);
        }
    }

    pub async fn before_response_snapshot(
        &self,
        session: &SessionId,
        turn: u64,
        revision: u64,
        final_text: Option<&str>,
        auth: &AuthContext,
    ) -> (
        Option<CompiledContext>,
        Vec<PreparedAction>,
        Option<TurnTrace>,
    ) {
        if !auth.is_identified() {
            return (None, Vec::new(), None);
        }
        {
            let Ok(sessions) = self.sessions.lock() else {
                return (None, Vec::new(), None);
            };
            if let Some(state) = sessions.get(session)
                && (state.closed
                    || state.auth.as_ref().is_some_and(|existing| {
                        existing.tenant != auth.tenant || existing.principal != auth.principal
                    }))
            {
                return (None, Vec::new(), None);
            }
        }

        let turn_ref = TurnRef {
            session: session.clone(),
            turn,
            revision,
        };

        self.trace(Some(&turn_ref), TraceKind::BeforeResponse);
        if let Some(text) = final_text {
            let now_mono = self.clock.now_mono();
            let now_wall = self.clock.now_wall();
            let delta = TranscriptDelta {
                turn: turn_ref.clone(),
                stable_prefix_bytes: text.len(),
                text: text.to_owned(),
                is_final: true,
                audio_end_sample: 0,
                observed_at: now_mono,
            };

            let (applied, rewound, assistant_context) = {
                if let Ok(mut sessions) = self.sessions.lock() {
                    let state = sessions
                        .entry(session.clone())
                        .or_insert_with(|| SessionState::new(session.clone(), Some(auth.clone())));
                    state.set_auth(auth.clone());
                    let update = state.on_transcript_delta(&delta);
                    let assistant = if state.assistant_text.is_empty() {
                        None
                    } else {
                        Some(state.assistant_text.clone())
                    };
                    if update.applied {
                        state.last_final_mono = Some(now_mono);
                    }
                    (update.applied, update.rewound, assistant)
                } else {
                    (false, false, None)
                }
            };

            if applied {
                self.trace(
                    Some(&turn_ref),
                    TraceKind::Revision {
                        rewound,
                        is_final: true,
                    },
                );
            }

            let preserve_oracle_expected = self.config.engine.allow_oracle_prefetch
                && self
                    .sessions
                    .lock()
                    .ok()
                    .and_then(|map| map.get(session).map(|s| !s.expected_calls.is_empty()))
                    .unwrap_or(false);

            if applied && auth.is_identified() && !preserve_oracle_expected {
                let catalog_version = self.catalog_version.load(Ordering::SeqCst);
                let candidates: Vec<Candidate> = {
                    let input = PredictionInput {
                        delta: &delta,
                        auth,
                        assistant_context: assistant_context.as_deref(),
                        catalog_version,
                        now_mono,
                        now_wall,
                    };
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let Ok(mut predictor) = self.predictor.lock() else {
                            return Vec::new();
                        };
                        predictor.update(&input)
                    }));
                    match result {
                        Ok(mut cands) => {
                            cands.truncate(self.config.prediction.max_candidates);
                            cands
                        }
                        Err(_) => Vec::new(),
                    }
                };

                self.trace_hypotheses(now_mono, &candidates, auth);
                let has_write_intent = candidates.iter().any(|c| {
                    c.joint_confidence() >= self.config.prediction.min_joint_confidence
                        && !self.policy.policy_for(&c.tool).effect.is_read_only()
                });
                let mut keep_keys: Vec<(ToolId, CanonicalArgs)> = if has_write_intent {
                    Vec::new()
                } else {
                    candidates
                        .iter()
                        .filter(|c| {
                            c.ready
                                && c.joint_confidence()
                                    >= self.config.prediction.min_joint_confidence
                                && matches!(
                                    self.policy.evaluate_speculative_read(&c.tool, auth, None),
                                    SpeculativeDecision::Dispatch(_)
                                )
                                && (!self.config.speculation.require_valid_arguments
                                    || self.validate_candidate_args(&c.tool, &c.args))
                        })
                        .map(|c| (c.tool.clone(), c.args.clone()))
                        .collect()
                };

                if let Ok(mut sessions) = self.sessions.lock()
                    && let Some(state) = sessions.get_mut(session)
                {
                    if has_write_intent {
                        state.set_expected_calls(Vec::new());
                    } else if keep_keys.len() > 1 {
                        let mut distinct_tools: Vec<ToolId> = Vec::new();
                        for (t, _) in &keep_keys {
                            if !distinct_tools.contains(t) {
                                distinct_tools.push(t.clone());
                            }
                        }
                        let mut selected = Vec::new();
                        for tool in distinct_tools {
                            let covered: Vec<(ToolId, CanonicalArgs)> = keep_keys
                                .iter()
                                .filter(|(t, a)| {
                                    *t == tool
                                        && state.pending_evidence.iter().any(|ev| {
                                            ev.turn.turn == turn
                                                && ev.item.source == *t
                                                && ev.args == *a
                                        })
                                })
                                .cloned()
                                .collect();
                            if !covered.is_empty() {
                                selected.extend(covered);
                            } else if let Some(first) = keep_keys.iter().find(|(t, _)| *t == tool) {
                                selected.push(first.clone());
                            }
                        }
                        keep_keys = selected;
                    }
                    if !keep_keys.is_empty() || rewound || self.config.speculation.transparent_beam
                    {
                        state.set_expected_calls(keep_keys.clone());
                        if rewound {
                            state.cancel_tasks_not_in(&keep_keys);
                            state.pending_evidence.retain(|ev| {
                                keep_keys
                                    .iter()
                                    .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                                    || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                                        keep_keys.iter().any(|(t, a)| *t == *pt && *a == *pa)
                                    })
                            });
                        }
                    }
                    let expected = state.expected_calls.clone();
                    for ev in &mut state.pending_evidence {
                        if ev.turn.turn == turn
                            && (expected
                                .iter()
                                .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                                || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                                    expected.iter().any(|(t, a)| *t == *pt && *a == *pa)
                                }))
                        {
                            ev.turn.revision = revision;
                        }
                    }
                }
                if rewound && let Ok(mut sched) = self.scheduler.lock() {
                    sched.retire_obsolete_for_turn(&turn_ref, &keep_keys, now_mono);
                }
            } else if let Ok(mut sessions) = self.sessions.lock()
                && let Some(state) = sessions.get_mut(session)
            {
                let expected = state.expected_calls.clone();
                for ev in &mut state.pending_evidence {
                    if ev.turn.turn == turn
                        && (expected
                            .iter()
                            .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                            || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                                expected.iter().any(|(t, a)| *t == *pt && *a == *pa)
                            }))
                    {
                        ev.turn.revision = revision;
                    }
                }
            }
        } else if let Ok(mut sessions) = self.sessions.lock()
            && let Some(state) = sessions.get_mut(session)
        {
            let expected = state.expected_calls.clone();
            for ev in &mut state.pending_evidence {
                if ev.turn.turn == turn
                    && (expected
                        .iter()
                        .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                        || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                            expected.iter().any(|(t, a)| *t == *pt && *a == *pa)
                        }))
                {
                    ev.turn.revision = revision;
                }
            }
        }

        if self.config.engine.mode == OperationMode::Inject
            && self.config.context.enabled
            && self.config.context.wait_for_evidence
        {
            let dynamic_wait_ms = self
                .scheduler
                .lock()
                .ok()
                .map(|s| s.adaptive_join_deadline_ms(session, turn, self.clock.now_mono(), 400.0))
                .unwrap_or(250);
            let wait_deadline =
                tokio::time::Instant::now() + Duration::from_millis(dynamic_wait_ms.max(80));
            loop {
                let still_waiting = self
                    .sessions
                    .lock()
                    .ok()
                    .and_then(|map| {
                        map.get(session).map(|s| {
                            !s.active_tasks.is_empty()
                                && !s.expected_calls.is_empty()
                                && !s.expected_calls.iter().all(|(t, a)| {
                                    s.pending_evidence.iter().any(|ev| {
                                        ev.turn.turn == turn
                                            && ev.item.source == *t
                                            && ev.args == *a
                                    })
                                })
                        })
                    })
                    .unwrap_or(false);
                if !still_waiting || tokio::time::Instant::now() >= wait_deadline {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            if let Ok(mut sessions) = self.sessions.lock()
                && let Some(state) = sessions.get_mut(session)
            {
                let expected = state.expected_calls.clone();
                for ev in &mut state.pending_evidence {
                    if ev.turn.turn == turn
                        && expected
                            .iter()
                            .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                    {
                        ev.turn.revision = revision;
                    }
                }
            }
        }

        let compiled =
            if self.config.engine.mode == OperationMode::Inject && self.config.context.enabled {
                let res = self.evidence_for(&turn_ref, auth, None);
                if !res.context.evidence.is_empty() {
                    Some(res.context)
                } else {
                    None
                }
            } else {
                None
            };

        let action_ids: Vec<ActionId> = self
            .sessions
            .lock()
            .ok()
            .and_then(|map| map.get(session).map(|s| s.prepared_actions.clone()))
            .unwrap_or_default();

        let now_wall = self.clock.now_wall();
        let mut prepared_actions = Vec::new();
        for action_id in action_ids {
            if let Ok(Some(record)) = self.write_manager.ledger().get(action_id).await
                && record.tenant == auth.tenant
                && record.principal == auth.principal
                && record.policy_epoch == auth.policy_epoch
                && now_wall <= record.expires_at
                && self
                    .policy
                    .evaluate_prepare_write(&record.tool, auth)
                    .is_ok()
                && matches!(
                    record.state,
                    ActionState::Prepared | ActionState::IntentVerified | ActionState::Authorized
                )
            {
                prepared_actions.push(record);
            }
        }

        if let Some(context) = &compiled {
            self.trace(
                Some(&turn_ref),
                TraceKind::ContextReady {
                    evidence_count: context.evidence.len(),
                },
            );
            if self.event_trace.is_some() {
                for item in &context.evidence {
                    if let Some(execution) = item
                        .record_id
                        .rsplit(':')
                        .next()
                        .and_then(|id| id.parse().ok())
                    {
                        self.trace(Some(&turn_ref), TraceKind::ContextEvidence { execution });
                    }
                }
            }
        }

        let trace = self.session_trace(session);
        (compiled, prepared_actions, trace)
    }

    pub async fn prepared_snapshot(
        &self,
        session: &SessionId,
        turn: u64,
        revision: u64,
        final_text: Option<&str>,
        auth: &AuthContext,
    ) -> PreparedSnapshot {
        let turn_ref = TurnRef {
            session: session.clone(),
            turn,
            revision,
        };
        let empty_snapshot = || PreparedSnapshot {
            turn: turn_ref.clone(),
            reads: Vec::new(),
            writes: Vec::new(),
            bundles: Vec::new(),
            compiled_context: None,
            deterministic_read_ids: Vec::new(),
        };
        if !auth.is_identified() {
            return empty_snapshot();
        }
        {
            let Ok(sessions) = self.sessions.lock() else {
                return empty_snapshot();
            };
            if let Some(state) = sessions.get(session)
                && (state.closed
                    || state.auth.as_ref().is_some_and(|existing| {
                        existing.tenant != auth.tenant || existing.principal != auth.principal
                    })
                    || state.turn_id > turn
                    || (state.turn_id == turn && state.revision > revision))
            {
                return empty_snapshot();
            }
        }

        let (compiled_context, prepared_actions, _) = self
            .before_response_snapshot(session, turn, revision, final_text, auth)
            .await;

        let generation = self.cache_generation.load(Ordering::SeqCst).to_string();
        let catalog_version = self.catalog_version.load(Ordering::SeqCst);
        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();
        let scope_fp = auth.scope_fingerprint();

        #[allow(clippy::type_complexity)]
        let (raw_entries, expected_calls): (
            Vec<(
                ToolId,
                CanonicalArgs,
                PreparedOpStatus,
                Option<(ToolId, CanonicalArgs)>,
                f32,
                SourceVersion,
                Option<String>,
                Option<String>,
            )>,
            Vec<(ToolId, CanonicalArgs)>,
        ) = self
            .sessions
            .lock()
            .ok()
            .and_then(|map| {
                map.get(session).map(|s| {
                    let mut entries = Vec::new();
                    let mut seen = std::collections::HashSet::new();
                    for ev in &s.pending_evidence {
                        if ev.turn.turn != turn {
                            continue;
                        }
                        if ev
                            .cache_generation
                            .as_ref()
                            .is_some_and(|g| g.as_str() != generation)
                        {
                            continue;
                        }
                        if ev.item.tenant != auth.tenant
                            || ev.item.principal != auth.principal
                            || ev.item.scope_fingerprint != scope_fp
                            || ev.item.policy_epoch != auth.policy_epoch
                        {
                            continue;
                        }
                        let expired =
                            now_mono >= ev.item.expires_mono || now_wall >= ev.item.expires_at;
                        let status = if expired {
                            PreparedOpStatus::Expired
                        } else {
                            PreparedOpStatus::Ready
                        };
                        if seen.insert((ev.item.source.clone(), ev.args.clone())) {
                            let preview = serde_json::to_string(&ev.item.data).ok().map(|mut p| {
                                if p.len() > 160 {
                                    p.truncate(160);
                                    p.push_str("...");
                                }
                                p
                            });
                            entries.push((
                                ev.item.source.clone(),
                                ev.args.clone(),
                                status,
                                ev.parent_call.clone(),
                                ev.priority,
                                ev.item.source_version.clone(),
                                preview,
                                Some(ev.item.record_id.clone()),
                            ));
                        }
                    }
                    for task in s.active_tasks.values() {
                        if task.turn.turn != turn
                            || task.auth.tenant != auth.tenant
                            || task.auth.principal != auth.principal
                            || task.auth.scope_fingerprint() != scope_fp
                            || task.auth.policy_epoch != auth.policy_epoch
                        {
                            continue;
                        }
                        if seen.insert((task.tool.clone(), task.args.clone())) {
                            entries.push((
                                task.tool.clone(),
                                task.args.clone(),
                                PreparedOpStatus::InFlight,
                                None,
                                0.5,
                                SourceVersion::new(generation.clone()),
                                None,
                                None,
                            ));
                        }
                    }
                    (entries, s.expected_calls.clone())
                })
            })
            .unwrap_or_default();

        // Sort parents before children, then by confidence descending
        let mut sorted = raw_entries;
        sorted.sort_by(|a, b| {
            a.3.is_some()
                .cmp(&b.3.is_some())
                .then_with(|| b.4.total_cmp(&a.4))
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.as_str().cmp(b.1.as_str()))
        });

        let mut key_to_id: HashMap<(ToolId, CanonicalArgs), String> = HashMap::new();
        for (idx, (tool, args, ..)) in sorted.iter().enumerate() {
            key_to_id.insert((tool.clone(), args.clone()), format!("p{}", idx + 1));
        }

        let mut reads = Vec::with_capacity(sorted.len());
        let mut read_bindings = HashMap::new();
        for (idx, (tool, args, status, parent_call, confidence, source_version, preview, rec_id)) in
            sorted.into_iter().enumerate()
        {
            let id = format!("p{}", idx + 1);
            let parent_id = parent_call.and_then(|pk| key_to_id.get(&pk).cloned());
            if matches!(status, PreparedOpStatus::Ready | PreparedOpStatus::InFlight) {
                read_bindings.insert(
                    id.clone(),
                    PreparedReadBinding {
                        tool: tool.clone(),
                        args: args.clone(),
                        expected_source_version: (status == PreparedOpStatus::Ready)
                            .then(|| source_version.clone()),
                    },
                );
            }
            reads.push(PreparedReadSummary {
                id,
                tool,
                args,
                status,
                parent_id,
                confidence,
                source_version,
                result_preview: preview,
                evidence_record_id: rec_id,
            });
        }

        let mut writes = Vec::with_capacity(prepared_actions.len());
        let mut write_bindings = HashMap::new();
        for (idx, action) in prepared_actions.into_iter().enumerate() {
            let id = format!("w{}", idx + 1);
            let prereq_tools = &self.policy.policy_for(&action.tool).write_prerequisites;
            let prerequisites_ready: Vec<String> = reads
                .iter()
                .filter(|r| r.status == PreparedOpStatus::Ready && prereq_tools.contains(&r.tool))
                .map(|r| r.id.clone())
                .collect();
            write_bindings.insert(id.clone(), action.action_id.clone());
            writes.push(PreparedWriteSummary {
                id,
                action_id: action.action_id,
                plan_hash: action.plan_hash,
                tool: action.tool,
                args: action.canonical_args,
                state: action.state,
                prerequisites_ready,
                requires_approval: true,
            });
        }

        let mut deterministic_read_ids = Vec::new();
        if writes.is_empty()
            && let Some(ctx) = &compiled_context
            && ctx.complete
            && !ctx.evidence.is_empty()
            && !expected_calls.is_empty()
        {
            let no_ambiguous_roots = reads
                .iter()
                .filter(|r| r.parent_id.is_none() && r.status != PreparedOpStatus::Expired)
                .all(|r| {
                    expected_calls
                        .iter()
                        .any(|(et, ea)| *et == r.tool && *ea == r.args)
                });
            let all_ready_and_allowed = no_ambiguous_roots
                && expected_calls.iter().all(|(et, ea)| {
                    reads.iter().any(|r| {
                        r.tool == *et
                            && r.args == *ea
                            && r.status == PreparedOpStatus::Ready
                            && self.policy.policy_for(&r.tool).context_injection
                            && self.policy.check_auth(&r.tool, auth).is_ok()
                    })
                });
            if all_ready_and_allowed {
                for r in &reads {
                    let is_expected = expected_calls
                        .iter()
                        .any(|(et, ea)| *et == r.tool && *ea == r.args);
                    let is_child_of_expected = r.parent_id.as_ref().is_some_and(|pid| {
                        reads.iter().find(|pr| &pr.id == pid).is_some_and(|pr| {
                            expected_calls
                                .iter()
                                .any(|(et, ea)| *et == pr.tool && *ea == pr.args)
                        })
                    });
                    if (is_expected || is_child_of_expected) && r.status == PreparedOpStatus::Ready
                    {
                        deterministic_read_ids.push(r.id.clone());
                    }
                }
            }
        }

        let mut bundles = Vec::new();
        for root in reads.iter().filter(|r| r.parent_id.is_none()) {
            let children: Vec<&PreparedReadSummary> = reads
                .iter()
                .filter(|r| r.parent_id.as_deref() == Some(root.id.as_str()))
                .collect();
            let mut op_ids = vec![root.id.clone()];
            op_ids.extend(children.iter().map(|c| c.id.clone()));
            let complete = root.status == PreparedOpStatus::Ready
                && children.iter().all(|c| c.status == PreparedOpStatus::Ready);
            let det = complete
                && !deterministic_read_ids.is_empty()
                && op_ids.iter().all(|id| deterministic_read_ids.contains(id));
            bundles.push(EvidenceBundleSummary {
                bundle_id: format!("b{}", bundles.len() + 1),
                op_ids,
                complete,
                deterministic_selectable: det,
            });
        }

        if let Ok(mut map) = self.sessions.lock()
            && let Some(state) = map.get_mut(session)
            && !state.closed
            && state.turn_id == turn
            && state.revision == revision
        {
            state.prepared_binding = Some(PreparedTurnBinding {
                turn: turn_ref.clone(),
                tenant: auth.tenant.clone(),
                principal: auth.principal.clone(),
                scope_fingerprint: scope_fp,
                policy_epoch: auth.policy_epoch,
                cache_generation: generation,
                catalog_version,
                reads: read_bindings,
                writes: write_bindings,
                consumed_read_ids: HashSet::new(),
            });
        }

        PreparedSnapshot {
            turn: turn_ref,
            reads,
            writes,
            bundles,
            compiled_context,
            deterministic_read_ids,
        }
    }

    pub async fn select_prepared_ops(
        &self,
        session: &SessionId,
        turn: u64,
        revision: u64,
        ids: &[String],
        auth: &AuthContext,
    ) -> Result<Vec<SelectedOpOutcome>> {
        if !auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "missing tenant or principal identity".to_owned(),
            ));
        }

        let turn_ref = TurnRef {
            session: session.clone(),
            turn,
            revision,
        };
        let generation = self.cache_generation.load(Ordering::SeqCst).to_string();
        let catalog_version = self.catalog_version.load(Ordering::SeqCst);
        let scope_fp = auth.scope_fingerprint();

        enum PlannedId {
            Read(String, PreparedReadBinding),
            Write(String, ActionId),
            Fallback(String, String),
        }

        let planned: Vec<PlannedId> = {
            let Ok(mut map) = self.sessions.lock() else {
                return Ok(ids
                    .iter()
                    .map(|id| SelectedOpOutcome::FallbackRequired {
                        id: id.clone(),
                        reason: "session_lock_unavailable".to_owned(),
                    })
                    .collect());
            };
            let Some(state) = map.get_mut(session) else {
                return Ok(ids
                    .iter()
                    .map(|id| SelectedOpOutcome::FallbackRequired {
                        id: id.clone(),
                        reason: "no_prepared_binding".to_owned(),
                    })
                    .collect());
            };
            if state.closed || state.turn_id != turn || state.revision != revision {
                return Ok(ids
                    .iter()
                    .map(|id| SelectedOpOutcome::FallbackRequired {
                        id: id.clone(),
                        reason: "session_closed_or_stale_turn".to_owned(),
                    })
                    .collect());
            }
            let Some(binding) = state.prepared_binding.as_mut() else {
                return Ok(ids
                    .iter()
                    .map(|id| SelectedOpOutcome::FallbackRequired {
                        id: id.clone(),
                        reason: "no_prepared_binding".to_owned(),
                    })
                    .collect());
            };
            if binding.turn != turn_ref
                || binding.tenant != auth.tenant
                || binding.principal != auth.principal
                || binding.scope_fingerprint != scope_fp
                || binding.policy_epoch != auth.policy_epoch
                || binding.cache_generation != generation
                || binding.catalog_version != catalog_version
            {
                return Ok(ids
                    .iter()
                    .map(|id| SelectedOpOutcome::FallbackRequired {
                        id: id.clone(),
                        reason: "binding_stale_or_auth_changed".to_owned(),
                    })
                    .collect());
            }

            let mut out = Vec::with_capacity(ids.len());
            for id in ids {
                if let Some(rb) = binding.reads.get(id) {
                    if !binding.consumed_read_ids.insert(id.clone()) {
                        out.push(PlannedId::Fallback(
                            id.clone(),
                            "already_consumed_or_replayed".to_owned(),
                        ));
                    } else {
                        out.push(PlannedId::Read(id.clone(), rb.clone()));
                    }
                } else if let Some(action_id) = binding.writes.get(id) {
                    out.push(PlannedId::Write(id.clone(), action_id.clone()));
                } else {
                    out.push(PlannedId::Fallback(
                        id.clone(),
                        "unknown_prepared_id".to_owned(),
                    ));
                }
            }
            out
        };

        let mut outcomes = Vec::with_capacity(ids.len());
        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();

        for item in planned {
            match item {
                PlannedId::Fallback(id, reason) => {
                    outcomes.push(SelectedOpOutcome::FallbackRequired { id, reason });
                }
                PlannedId::Read(id, rb) => {
                    if self.policy.evaluate_normal_call(&rb.tool, auth).is_err() {
                        outcomes.push(SelectedOpOutcome::FallbackRequired {
                            id,
                            reason: "unauthorized".to_owned(),
                        });
                        continue;
                    }
                    let key = self.build_cache_key(auth, &rb.tool, &rb.args);
                    if let Some(lookup) = self.cache.get(&key, now_mono) {
                        match lookup {
                            CacheLookup::Positive(resp) => {
                                let gen_ok =
                                    self.cache_generation.load(Ordering::SeqCst).to_string()
                                        == generation;
                                let src_ok = rb
                                    .expected_source_version
                                    .as_ref()
                                    .is_none_or(|sv| *sv == resp.source_version);
                                if !gen_ok || !src_ok {
                                    outcomes.push(SelectedOpOutcome::FallbackRequired {
                                        id,
                                        reason: "source_version_or_generation_changed".to_owned(),
                                    });
                                    continue;
                                }
                                self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                                if let Ok(mut cal) = self.source_calibrator.lock() {
                                    cal.record_outcome(&key, true);
                                }
                                if let Ok(mut sched) = self.scheduler.lock() {
                                    sched.record_cache_outcome(true);
                                }
                                outcomes.push(SelectedOpOutcome::Served {
                                    id,
                                    tool: rb.tool,
                                    args: rb.args,
                                    response: resp,
                                    origin: ToolCallOrigin::CacheHit,
                                });
                            }
                            CacheLookup::Negative(_) => {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "negative_cache".to_owned(),
                                });
                            }
                        }
                        continue;
                    }
                    if self.cache.is_inflight(&key)
                        && let CoalesceRole::Follower(waiter) = self.cache.acquire_inflight(key)
                    {
                        self.counters.inflight_joins.fetch_add(1, Ordering::Relaxed);
                        match waiter.wait(Some(Duration::from_millis(500))).await {
                            Ok(resp) if !resp.is_error => {
                                let still_valid = self
                                    .cache_generation
                                    .load(Ordering::SeqCst)
                                    .to_string()
                                    == generation
                                    && self.sessions.lock().ok().is_some_and(|map| {
                                        map.get(session).is_some_and(|s| {
                                            !s.closed && s.turn_id == turn && s.revision == revision
                                        })
                                    });
                                if still_valid {
                                    outcomes.push(SelectedOpOutcome::Served {
                                        id,
                                        tool: rb.tool,
                                        args: rb.args,
                                        response: resp,
                                        origin: ToolCallOrigin::InFlightJoin,
                                    });
                                } else {
                                    outcomes.push(SelectedOpOutcome::FallbackRequired {
                                        id,
                                        reason: "invalidated_during_wait".to_owned(),
                                    });
                                }
                            }
                            _ => {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "inflight_unavailable".to_owned(),
                                });
                            }
                        }
                        continue;
                    }
                    outcomes.push(SelectedOpOutcome::FallbackRequired {
                        id,
                        reason: "expired_or_evicted".to_owned(),
                    });
                }
                PlannedId::Write(id, action_id) => {
                    match self.write_manager.ledger().get(action_id).await {
                        Ok(Some(record)) => {
                            if record.tenant != auth.tenant || record.principal != auth.principal {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "unauthorized".to_owned(),
                                });
                                continue;
                            }
                            if record.policy_epoch != auth.policy_epoch {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "policy_epoch_mismatch".to_owned(),
                                });
                                continue;
                            }
                            if self
                                .policy
                                .evaluate_normal_call(&record.tool, auth)
                                .is_err()
                            {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "unauthorized".to_owned(),
                                });
                                continue;
                            }
                            if now_wall > record.expires_at {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "prepared_write_expired".to_owned(),
                                });
                                continue;
                            }
                            if !matches!(
                                record.state,
                                ActionState::Prepared
                                    | ActionState::IntentVerified
                                    | ActionState::Authorized
                            ) {
                                outcomes.push(SelectedOpOutcome::FallbackRequired {
                                    id,
                                    reason: "prepared_write_not_pending".to_owned(),
                                });
                                continue;
                            }
                            outcomes.push(SelectedOpOutcome::WriteRequiresAuthorization {
                                id,
                                action_id: record.action_id,
                                plan_hash: record.plan_hash,
                                tool: record.tool,
                                args: record.canonical_args,
                                state: record.state,
                            });
                        }
                        _ => {
                            outcomes.push(SelectedOpOutcome::FallbackRequired {
                                id,
                                reason: "prepared_write_missing".to_owned(),
                            });
                        }
                    }
                }
            }
        }

        Ok(outcomes)
    }

    pub async fn oracle_prefetch(
        &self,
        session: SessionId,
        turn: u64,
        tool: ToolId,
        args: CanonicalArgs,
        auth: AuthContext,
    ) -> Result<bool> {
        if !self.config.engine.allow_oracle_prefetch
            || self.config.engine.mode == OperationMode::Observe
        {
            return Err(SpecflowError::Unauthorized(
                "oracle_prefetch is disabled by configuration".to_owned(),
            ));
        }
        if !auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "missing tenant or principal identity".to_owned(),
            ));
        }

        let grant = match self.policy.evaluate_speculative_read(&tool, &auth, None) {
            SpeculativeDecision::Dispatch(grant) => grant,
            SpeculativeDecision::Deny(reason) => {
                return Err(SpecflowError::Unauthorized(format!(
                    "oracle prefetch denied for '{tool}': {reason:?}"
                )));
            }
        };

        if self.config.speculation.require_valid_arguments {
            self.validate_call_schema(&tool, &args)?;
        }

        let now_mono = self.clock.now_mono();
        let key = self.build_cache_key(&auth, &tool, &args);
        if self.cache.get(&key, now_mono).is_some() {
            return Ok(false);
        }

        let revision = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return Ok(false);
            };
            let state = sessions
                .entry(session.clone())
                .or_insert_with(|| SessionState::new(session.clone(), Some(auth.clone())));
            state.set_auth(auth.clone());
            if turn > state.turn_id {
                state.turn_id = turn;
                state.revision = 1;
                state.pending_evidence.clear();
                state.expected_calls.clear();
                state.turn_ended = false;
            }
            if !state
                .expected_calls
                .iter()
                .any(|(t, a)| *t == tool && *a == args)
            {
                state.expected_calls.push((tool.clone(), args.clone()));
            }
            state.revision.max(1)
        };

        let candidate = Candidate {
            turn: TurnRef {
                session,
                turn,
                revision,
            },
            tool,
            args,
            arg_states: Default::default(),
            p_tool: 1.0,
            p_args_given_tool: 1.0,
            p_stable_given_args: 1.0,
            ready: true,
            predicted_remaining_ms: 500,
            deadline: now_mono.saturating_add_ms(5_000),
        };

        let sched_candidate = ScheduleCandidate {
            candidate,
            principal: auth.principal.clone(),
            authorized: true,
            policy_allows_speculation: true,
            tool_max_parallel: Some(grant.max_parallel),
            estimated_result_bytes: grant.max_result_bytes.min(4096),
            cost_units: grant.cost_units(),
            utility_input: UtilityInput {
                overlap_ms: 500.0,
                ..UtilityInput::default()
            },
            bypass_debounce: true,
        };

        let decisions = {
            let Ok(mut sched) = self.scheduler.lock() else {
                return Ok(false);
            };
            sched.evaluate_and_schedule(&[sched_candidate], now_mono)
        };

        let mut dispatched = false;
        for decision in decisions {
            if let ScheduleDecision::Skip {
                candidate, reason, ..
            } = &decision
                && let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed())
            {
                self.trace(
                    Some(&candidate.turn),
                    TraceKind::SchedulerSkip {
                        hypothesis: trace.hypothesis(candidate, &auth),
                        reason: *reason,
                    },
                );
            }
            if let ScheduleDecision::Dispatch {
                id,
                candidate,
                cancel_token,
                ..
            } = decision
            {
                self.counters
                    .oracle_dispatches
                    .fetch_add(1, Ordering::Relaxed);
                self.dispatch_speculative_read(
                    id,
                    candidate,
                    auth.clone(),
                    grant.clone(),
                    cancel_token,
                    None,
                    None,
                    0,
                );
                dispatched = true;
            }
        }
        Ok(dispatched)
    }

    pub async fn process_event(&self, event: Event, auth_override: Option<AuthContext>) {
        if self.ingest.take_discontinuity() {
            let dropped = self.ingest.dropped_events();
            if let Ok(mut sessions) = self.sessions.lock() {
                for state in sessions.values_mut() {
                    let cancelled = state.on_discontinuity(dropped);
                    if let Ok(mut sched) = self.scheduler.lock() {
                        for id in cancelled {
                            sched.transition_state(id, ReadLifecycleState::Cancelled);
                        }
                    }
                }
            }
        }

        match event {
            Event::TranscriptDelta(delta) => {
                self.handle_transcript_delta(delta, auth_override).await;
            }
            Event::AssistantDelta(delta) => {
                self.trace(
                    Some(&delta.turn),
                    TraceKind::AssistantOutput {
                        is_final: delta.is_final,
                    },
                );
                if let Ok(mut sessions) = self.sessions.lock() {
                    let state = sessions
                        .entry(delta.turn.session.clone())
                        .or_insert_with(|| {
                            SessionState::new(delta.turn.session.clone(), auth_override.clone())
                        });
                    state.on_assistant_delta(&delta);
                }
                if !delta.is_final
                    && self.config.speculation.dependent_prediction
                        == DependentPrediction::Continuous
                    && let Some(auth) = &auth_override
                {
                    self.on_assistant_prediction(&delta, auth);
                }
            }
            Event::AudioFrameRef(frame) => {
                if let Ok(mut sessions) = self.sessions.lock() {
                    let state = sessions
                        .entry(frame.session.clone())
                        .or_insert_with(|| SessionState::new(frame.session.clone(), auth_override));
                    state.on_audio_frame(&frame);
                }
            }
            Event::ExternalCandidateHint(hint) => {
                self.handle_external_candidate_hint(hint, auth_override)
                    .await;
            }
            Event::TurnEnded(ended) => {
                self.trace(Some(&ended.turn), TraceKind::TurnEnded);
                if let Ok(mut sessions) = self.sessions.lock() {
                    let state = sessions
                        .entry(ended.turn.session.clone())
                        .or_insert_with(|| {
                            SessionState::new(ended.turn.session.clone(), auth_override)
                        });
                    state.on_turn_ended(&ended);
                }
            }
            Event::BargeIn(barge_in) => {
                if self.event_trace.is_some() {
                    let turn = TurnRef {
                        session: barge_in.session.clone(),
                        turn: barge_in.turn,
                        revision: 0,
                    };
                    self.trace(Some(&turn), TraceKind::BargeIn);
                }
                let outcome = {
                    let Ok(mut sessions) = self.sessions.lock() else {
                        return;
                    };
                    let Some(state) = sessions.get_mut(&barge_in.session) else {
                        return;
                    };
                    state.on_barge_in(&barge_in, &[])
                };
                if let Ok(mut sched) = self.scheduler.lock() {
                    for id in outcome.cancelled_tasks {
                        sched.transition_state(id, ReadLifecycleState::Cancelled);
                    }
                }
                for action_id in outcome.cancelled_actions {
                    let _ = self
                        .write_manager
                        .ledger()
                        .transition(
                            action_id,
                            ActionState::Prepared,
                            ActionState::Cancelled,
                            Some("cancelled on barge-in".to_owned()),
                        )
                        .await;
                }
            }
            Event::Approval(approval) => {
                let _ = self.authorize_write(&approval, &BTreeMap::new()).await;
            }
            Event::RegistryChanged(_) => {
                self.catalog_version.fetch_add(1, Ordering::SeqCst);
                self.invalidate_cache_generation();
            }
            Event::ResourceChanged(_) => {
                self.invalidate_cache_generation();
            }
            Event::SessionClosed(closed) => {
                if self.event_trace.is_some() {
                    let turn = TurnRef {
                        session: closed.session.clone(),
                        turn: 0,
                        revision: 0,
                    };
                    self.trace(Some(&turn), TraceKind::SessionClosed);
                }
                let cancelled = {
                    let Ok(mut sessions) = self.sessions.lock() else {
                        return;
                    };
                    sessions
                        .get_mut(&closed.session)
                        .map(|state| state.on_session_closed(&closed))
                        .unwrap_or_default()
                };
                if let Ok(mut sched) = self.scheduler.lock() {
                    for id in cancelled {
                        sched.transition_state(id, ReadLifecycleState::Cancelled);
                    }
                }
                if let Ok(mut predictor) = self.predictor.lock() {
                    predictor.reset_session(&closed.session);
                }
            }
        }
    }

    async fn handle_transcript_delta(
        &self,
        delta: crate::types::TranscriptDelta,
        auth_override: Option<AuthContext>,
    ) {
        let (applied, rewound, auth, assistant_context) = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let state = sessions
                .entry(delta.turn.session.clone())
                .or_insert_with(|| SessionState::new(delta.turn.session.clone(), None));
            if let Some(auth) = auth_override {
                state.set_auth(auth);
            }
            let prior_revision = state.revision;
            let update = state.on_transcript_delta(&delta);
            if update.applied
                && let Some(history) = &mut state.transitions
            {
                if update.new_turn {
                    history.advance_turn();
                } else if update.rewound {
                    history.interrupt();
                } else if prior_revision != state.revision {
                    history.pending = None;
                    history.deferred = None;
                }
            }
            let assistant = if state.assistant_text.is_empty() {
                None
            } else {
                Some(state.assistant_text.clone())
            };
            (
                update.applied,
                update.rewound,
                state.auth.clone(),
                assistant,
            )
        };

        if !applied {
            return;
        }

        self.trace(
            Some(&delta.turn),
            TraceKind::Revision {
                rewound,
                is_final: delta.is_final,
            },
        );

        let Some(auth) = auth else {
            return;
        };
        if !auth.is_identified() {
            return;
        }

        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();
        let catalog_version = self.catalog_version.load(Ordering::SeqCst);

        let beam = self.config.engine.mode != OperationMode::Observe
            && self.config.speculation.transparent_beam;
        let candidates: Vec<Candidate> = {
            let input = PredictionInput {
                delta: &delta,
                auth: &auth,
                assistant_context: assistant_context.as_deref(),
                catalog_version,
                now_mono,
                now_wall,
            };
            let result = catch_unwind(AssertUnwindSafe(|| {
                let Ok(mut predictor) = self.predictor.lock() else {
                    return Vec::new();
                };
                predictor.update(&input)
            }));
            match result {
                Ok(mut cands) => {
                    if beam {
                        if self.config.prediction.backend != "schema_only" {
                            for candidate in &mut cands {
                                candidate.args = self.canonicalize_for_tool(
                                    &candidate.tool,
                                    &candidate.args,
                                    &auth,
                                    now_wall,
                                );
                            }
                        }
                        cands.sort_by(|a, b| {
                            b.joint_confidence()
                                .total_cmp(&a.joint_confidence())
                                .then_with(|| a.tool.cmp(&b.tool))
                                .then_with(|| a.args.as_str().cmp(b.args.as_str()))
                        });
                        let mut seen = std::collections::HashSet::new();
                        cands.retain(|c| seen.insert((c.tool.clone(), c.args.clone())));
                    }
                    cands.truncate(self.config.prediction.max_candidates);
                    cands
                }
                Err(_) => return,
            }
        };

        self.trace_hypotheses(now_mono, &candidates, &auth);

        let keep_keys: Vec<(ToolId, CanonicalArgs)> = candidates
            .iter()
            .filter(|c| {
                c.ready
                    && c.joint_confidence() >= self.config.prediction.min_joint_confidence
                    && matches!(
                        self.policy.evaluate_speculative_read(&c.tool, &auth, None),
                        SpeculativeDecision::Dispatch(_)
                    )
                    && (!self.config.speculation.require_valid_arguments
                        || self.validate_candidate_args(&c.tool, &c.args))
            })
            .map(|c| (c.tool.clone(), c.args.clone()))
            .collect();
        let prune_obsolete = rewound || beam;
        if let Ok(mut sessions) = self.sessions.lock()
            && let Some(state) = sessions.get_mut(&delta.turn.session)
        {
            if !beam || self.config.engine.mode == OperationMode::Inject {
                state.set_expected_calls(keep_keys.clone());
            }
            if prune_obsolete {
                state.cancel_tasks_not_in(&keep_keys);
                state.pending_evidence.retain(|ev| {
                    keep_keys
                        .iter()
                        .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                        || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                            keep_keys.iter().any(|(t, a)| *t == *pt && *a == *pa)
                        })
                });
            }
            for ev in &mut state.pending_evidence {
                if ev.turn.turn == delta.turn.turn
                    && (keep_keys
                        .iter()
                        .any(|(t, a)| *t == ev.item.source && *a == ev.args)
                        || ev.parent_call.as_ref().is_some_and(|(pt, pa)| {
                            keep_keys.iter().any(|(t, a)| *t == *pt && *a == *pa)
                        }))
                {
                    ev.turn.revision = delta.turn.revision;
                }
            }
        }
        if prune_obsolete && let Ok(mut sched) = self.scheduler.lock() {
            sched.retire_obsolete_for_turn(&delta.turn, &keep_keys, now_mono);
        }

        if self.config.engine.mode == OperationMode::Observe {
            return;
        }

        let mut schedule_inputs = Vec::new();
        let mut grants: HashMap<(ToolId, CanonicalArgs), SpeculativeReadGrant> = HashMap::new();

        for candidate in candidates {
            if self.config.prediction.backend == "schema_only"
                && !self.tool_spec(&candidate.tool).is_some_and(|spec| {
                    auth.has_scopes(&spec.required_scopes)
                        && crate::predict::l0::validate_args_against_schema(
                            &spec.schema.input_schema,
                            &candidate.args.to_value().unwrap_or_default(),
                        )
                })
            {
                continue;
            }
            let decision = self
                .policy
                .evaluate_speculative_read(&candidate.tool, &auth, None);
            if let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed()) {
                self.trace(
                    Some(&candidate.turn),
                    TraceKind::Decision {
                        phase: TracePhase::SpeculativeRead,
                        operation: trace.operation(&candidate.tool, &candidate.args, &auth),
                        allowed: matches!(decision, SpeculativeDecision::Dispatch(_)),
                    },
                );
            }
            match decision {
                SpeculativeDecision::Dispatch(grant) => {
                    if self.config.speculation.require_valid_arguments
                        && !self.validate_candidate_args(&candidate.tool, &candidate.args)
                    {
                        if let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed()) {
                            self.trace(
                                Some(&candidate.turn),
                                TraceKind::InvalidArguments {
                                    hypothesis: trace.hypothesis(&candidate, &auth),
                                },
                            );
                        }
                        continue;
                    }
                    let key = self.build_cache_key(&auth, &candidate.tool, &candidate.args);
                    if self.cache.get(&key, now_mono).is_some() {
                        if let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed()) {
                            self.trace(
                                Some(&candidate.turn),
                                TraceKind::SpeculationReused {
                                    hypothesis: trace.hypothesis(&candidate, &auth),
                                    operation: trace.operation(
                                        &candidate.tool,
                                        &candidate.args,
                                        &auth,
                                    ),
                                },
                            );
                        }
                        continue;
                    }
                    if self.config.speculation.dependent_dispatch
                        == DependentDispatch::FreshnessAware
                        && self.scheduler.lock().ok().is_some_and(|scheduler| {
                            scheduler.freshness_delay_ms(&candidate, grant.max_ttl_ms, now_mono) > 0
                        })
                    {
                        self.schedule_read_plan(
                            None,
                            &auth,
                            DependentPlan {
                                candidate,
                                grant,
                                key,
                                parent_operation: None,
                                parent_call: None,
                            },
                        );
                        continue;
                    }
                    grants.insert(
                        (candidate.tool.clone(), candidate.args.clone()),
                        grant.clone(),
                    );
                    let overlap_ms = self
                        .scheduler
                        .lock()
                        .ok()
                        .map_or(250.0, |s| s.estimated_overlap_ms());
                    schedule_inputs.push(ScheduleCandidate {
                        candidate,
                        principal: auth.principal.clone(),
                        authorized: true,
                        policy_allows_speculation: true,
                        tool_max_parallel: Some(grant.max_parallel),
                        estimated_result_bytes: grant.max_result_bytes.min(4096),
                        cost_units: grant.cost_units(),
                        utility_input: UtilityInput {
                            overlap_ms,
                            ..UtilityInput::default()
                        },
                        bypass_debounce: false,
                    });
                }
                SpeculativeDecision::Deny(_) => {
                    if candidate.ready
                        && self
                            .policy
                            .evaluate_prepare_write(&candidate.tool, &auth)
                            .is_ok()
                    {
                        self.try_prepare_local_write(&candidate, &auth).await;
                    }
                    let prereqs = self
                        .policy
                        .policy_for(&candidate.tool)
                        .write_prerequisites
                        .clone();
                    for prereq_tool in prereqs {
                        if let SpeculativeDecision::Dispatch(p_grant) = self
                            .policy
                            .evaluate_speculative_read(&prereq_tool, &auth, None)
                            && let Ok(empty_args) =
                                CanonicalArgs::from_value(&serde_json::json!({}))
                            && self.validate_candidate_args(&prereq_tool, &empty_args)
                        {
                            let prereq_cand = Candidate {
                                turn: candidate.turn.clone(),
                                tool: prereq_tool,
                                args: empty_args,
                                arg_states: BTreeMap::new(),
                                p_tool: candidate.p_tool,
                                p_args_given_tool: 0.9,
                                p_stable_given_args: candidate.p_stable_given_args,
                                ready: true,
                                predicted_remaining_ms: candidate.predicted_remaining_ms,
                                deadline: candidate.deadline,
                            };
                            let p_key =
                                self.build_cache_key(&auth, &prereq_cand.tool, &prereq_cand.args);
                            if self.cache.get(&p_key, now_mono).is_none() {
                                grants.insert(
                                    (prereq_cand.tool.clone(), prereq_cand.args.clone()),
                                    p_grant.clone(),
                                );
                                schedule_inputs.push(ScheduleCandidate {
                                    candidate: prereq_cand,
                                    principal: auth.principal.clone(),
                                    authorized: true,
                                    policy_allows_speculation: true,
                                    tool_max_parallel: Some(p_grant.max_parallel),
                                    estimated_result_bytes: p_grant.max_result_bytes.min(4096),
                                    cost_units: p_grant.cost_units(),
                                    utility_input: UtilityInput {
                                        overlap_ms: 250.0,
                                        ..UtilityInput::default()
                                    },
                                    bypass_debounce: false,
                                });
                            }
                        }
                    }
                }
            }
        }

        if schedule_inputs.is_empty() {
            return;
        }

        let decisions = {
            let Ok(mut sched) = self.scheduler.lock() else {
                return;
            };
            if self.config.speculation.dependent_prediction != DependentPrediction::Fixed {
                let pressure =
                    sched.in_flight_count() as f64 / self.config.engine.max_parallel_tools as f64;
                let mut earlier_mass = HashMap::<ToolId, f64>::new();
                for item in &mut schedule_inputs {
                    let mass = earlier_mass.entry(item.candidate.tool.clone()).or_default();
                    let latency = sched.expected_latency_ms(&item.candidate.tool);
                    item.utility_input.resource_penalty_ms_equiv =
                        pressure * 25.0 + mass.min(1.0) * latency * 0.25;
                    if item.candidate.ready {
                        *mass += f64::from(item.candidate.joint_confidence());
                    }
                }
            }
            sched.evaluate_and_schedule(&schedule_inputs, now_mono)
        };

        for decision in decisions {
            if let ScheduleDecision::Dispatch {
                id,
                candidate,
                cancel_token,
                utility,
            } = decision
            {
                let Some(grant) = grants.get(&(candidate.tool.clone(), candidate.args.clone()))
                else {
                    continue;
                };
                if let Some(trace) = self.event_trace.as_ref().filter(|t| t.detailed()) {
                    self.trace(
                        Some(&candidate.turn),
                        TraceKind::Scheduled {
                            execution: id.0,
                            hypothesis: trace.hypothesis(&candidate, &auth),
                            utility_ms: utility.utility_ms,
                        },
                    );
                }
                self.dispatch_speculative_read(
                    id,
                    candidate,
                    auth.clone(),
                    grant.clone(),
                    cancel_token,
                    None,
                    None,
                    0,
                );
            }
        }
    }

    async fn try_prepare_local_write(&self, candidate: &Candidate, auth: &AuthContext) {
        let Some(spec) = self.tool_spec(&candidate.tool) else {
            return;
        };
        let Ok(args_value) = candidate.args.to_value() else {
            return;
        };
        let seq = self.next_action_seq.fetch_add(1, Ordering::Relaxed);
        let action_id = ActionId::new(format!(
            "prep-{}-{}-{}",
            candidate.turn.session, candidate.turn.turn, seq
        ));
        let req = PrepareRequest {
            action_id: action_id.clone(),
            auth: auth.clone(),
            tool: spec,
            args: args_value,
            source_versions: BTreeMap::new(),
            ttl_ms: DEFAULT_WRITE_PREPARE_TTL_MS,
            human_preview: None,
        };
        if self.write_manager.prepare_locally(req).await.is_ok()
            && let Ok(mut sessions) = self.sessions.lock()
            && let Some(state) = sessions.get_mut(&candidate.turn.session)
        {
            state.add_prepared_action(action_id);
        }
    }

    async fn handle_external_candidate_hint(
        &self,
        hint: crate::types::ExternalCandidateHint,
        auth_override: Option<AuthContext>,
    ) {
        if self.config.engine.mode == OperationMode::Observe {
            return;
        }
        let conf = hint.confidence();
        let src = CandidateSource::ExternalHint(hint.source);
        self.submit_external_or_stream_candidate(
            hint.turn,
            hint.tool,
            hint.args,
            conf,
            src,
            auth_override,
        );
    }

    pub(super) fn submit_external_or_stream_candidate(
        &self,
        turn: TurnRef,
        tool: ToolId,
        args: CanonicalArgs,
        raw_conf: f32,
        source: CandidateSource,
        auth_override: Option<AuthContext>,
    ) {
        if self.config.engine.mode == OperationMode::Observe {
            return;
        }
        let auth = {
            let Ok(mut sessions) = self.sessions.lock() else {
                return;
            };
            let state = sessions
                .entry(turn.session.clone())
                .or_insert_with(|| SessionState::new(turn.session.clone(), None));
            if let Some(auth) = auth_override {
                state.set_auth(auth);
            }
            if state.closed || state.turn_id > turn.turn {
                return;
            }
            if state.turn_id < turn.turn {
                state.turn_id = turn.turn;
                state.revision = turn.revision;
            }
            state.auth.clone()
        };
        let Some(auth) = auth else {
            return;
        };
        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();
        let canon_args = self.canonicalize_for_tool(&tool, &args, &auth, now_wall);
        if let Some(trace) = &self.event_trace {
            trace.record(
                now_mono,
                Some(&turn),
                TraceKind::SourceSignal {
                    source: trace.id(source.label()),
                    tool: trace.id(tool.as_str()),
                    confidence_milli: (raw_conf.clamp(0.0, 1.0) * 1000.0) as u16,
                },
            );
        }

        let mut to_dispatch: Vec<(Candidate, SpeculativeReadGrant)> = Vec::new();
        if let SpeculativeDecision::Dispatch(grant) =
            self.policy.evaluate_speculative_read(&tool, &auth, None)
        {
            if !self.validate_candidate_args(&tool, &canon_args) {
                return;
            }
            let (fused_conf, seen_before) =
                self.source_calibrator
                    .lock()
                    .ok()
                    .map_or((raw_conf, false), |mut cal| {
                        cal.register_candidate(&turn, &tool, &canon_args, raw_conf, source.label())
                    });
            let key = self.build_cache_key(&auth, &tool, &canon_args);
            if self.cache.get(&key, now_mono).is_none() && !seen_before {
                let candidate = Candidate {
                    turn: turn.clone(),
                    tool: tool.clone(),
                    args: canon_args.clone(),
                    arg_states: BTreeMap::new(),
                    p_tool: fused_conf,
                    p_args_given_tool: 0.95,
                    p_stable_given_args: 0.95,
                    ready: true,
                    predicted_remaining_ms: 350,
                    deadline: now_mono.saturating_add_ms(2000),
                };
                to_dispatch.push((candidate, grant.clone()));
            }
            if self.config.prediction.parallel_arg_hypotheses
                && self.config.speculation.transparent_beam
                && let Ok(mut alts) = canon_args.to_value()
                && let Some(obj) = alts.as_object_mut()
                && obj.contains_key("date")
                && let Some(date_s) = obj.get("date").and_then(Value::as_str).map(str::to_owned)
            {
                let today_iso = now_wall.date_naive().format("%Y-%m-%d").to_string();
                let alt_date = if date_s == today_iso {
                    Some("today")
                } else {
                    Some(today_iso.as_str())
                };
                if let Some(ad) = alt_date {
                    obj.insert("date".to_owned(), Value::String(ad.to_owned()));
                    if let Ok(alt_ca) = CanonicalArgs::from_value(&alts) {
                        let alt_canon = self.canonicalize_for_tool(&tool, &alt_ca, &auth, now_wall);
                        let alt_key = self.build_cache_key(&auth, &tool, &alt_canon);
                        if alt_canon != canon_args
                            && self.cache.get(&alt_key, now_mono).is_none()
                            && self.validate_candidate_args(&tool, &alt_canon)
                        {
                            to_dispatch.push((
                                Candidate {
                                    turn: turn.clone(),
                                    tool: tool.clone(),
                                    args: alt_canon,
                                    arg_states: BTreeMap::new(),
                                    p_tool: (fused_conf * 0.90).clamp(0.1, 0.96),
                                    p_args_given_tool: 0.90,
                                    p_stable_given_args: 0.95,
                                    ready: true,
                                    predicted_remaining_ms: 350,
                                    deadline: now_mono.saturating_add_ms(2000),
                                },
                                grant,
                            ));
                        }
                    }
                }
            }
        } else if self.policy.policy_for(&tool).effect == crate::policy::EffectClass::Write {
            let prereqs = self.policy.policy_for(&tool).write_prerequisites.clone();
            for prereq_tool in prereqs {
                if let SpeculativeDecision::Dispatch(p_grant) = self
                    .policy
                    .evaluate_speculative_read(&prereq_tool, &auth, None)
                    && let Ok(empty_args) = CanonicalArgs::from_value(&serde_json::json!({}))
                    && self.validate_candidate_args(&prereq_tool, &empty_args)
                {
                    let p_key = self.build_cache_key(&auth, &prereq_tool, &empty_args);
                    if self.cache.get(&p_key, now_mono).is_none() {
                        to_dispatch.push((
                            Candidate {
                                turn: turn.clone(),
                                tool: prereq_tool,
                                args: empty_args,
                                arg_states: BTreeMap::new(),
                                p_tool: raw_conf,
                                p_args_given_tool: 0.90,
                                p_stable_given_args: 0.95,
                                ready: true,
                                predicted_remaining_ms: 350,
                                deadline: now_mono.saturating_add_ms(2000),
                            },
                            p_grant,
                        ));
                    }
                }
            }
        }

        if to_dispatch.is_empty() {
            return;
        }
        let overlap_ms = self
            .scheduler
            .lock()
            .ok()
            .map_or(250.0, |s| s.estimated_overlap_ms());
        let sched_items: Vec<ScheduleCandidate> = to_dispatch
            .iter()
            .map(|(cand, grant)| ScheduleCandidate {
                candidate: cand.clone(),
                principal: auth.principal.clone(),
                authorized: true,
                policy_allows_speculation: true,
                tool_max_parallel: Some(grant.max_parallel),
                estimated_result_bytes: grant.max_result_bytes.min(4096),
                cost_units: grant.cost_units(),
                utility_input: UtilityInput {
                    overlap_ms,
                    ..UtilityInput::default()
                },
                bypass_debounce: true,
            })
            .collect();
        let decisions = {
            let Ok(mut sched) = self.scheduler.lock() else {
                return;
            };
            sched.evaluate_and_schedule(&sched_items, now_mono)
        };
        for decision in decisions {
            if let ScheduleDecision::Dispatch {
                id,
                candidate,
                cancel_token,
                ..
            } = decision
                && let Some((_, grant)) = to_dispatch
                    .iter()
                    .find(|(c, _)| c.tool == candidate.tool && c.args == candidate.args)
            {
                let c_key = self.build_cache_key(&auth, &candidate.tool, &candidate.args);
                if let Ok(mut cal) = self.source_calibrator.lock() {
                    cal.record_dispatch(c_key, source.label());
                }
                self.dispatch_speculative_read(
                    id,
                    candidate,
                    auth.clone(),
                    grant.clone(),
                    cancel_token,
                    None,
                    None,
                    0,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_speculative_read(
        &self,
        dispatch_id: DispatchId,
        candidate: Candidate,
        auth: AuthContext,
        grant: SpeculativeReadGrant,
        mut cancel_token: crate::scheduler::CancelToken,
        predecessor: Option<(Prerequisite, CacheKey)>,
        parent_call: Option<(ToolId, CanonicalArgs)>,
        hop: u8,
    ) {
        let key = predecessor.as_ref().map_or_else(
            || self.build_cache_key(&auth, &candidate.tool, &candidate.args),
            |(_, key)| key.clone(),
        );
        let CoalesceRole::Leader(guard) = self.cache.acquire_inflight(key.clone()) else {
            self.trace(
                Some(&candidate.turn),
                TraceKind::SpeculationFinished {
                    execution: dispatch_id.0,
                    state: ReadLifecycleState::Abstained,
                },
            );
            if let Ok(mut sched) = self.scheduler.lock() {
                sched.complete_dispatch(
                    dispatch_id,
                    ReadLifecycleState::Abstained,
                    None,
                    self.clock.now_mono(),
                );
            }
            return;
        };
        let cancel_handle = self
            .scheduler
            .lock()
            .ok()
            .and_then(|s| s.cancel_handle(dispatch_id))
            .unwrap_or_else(|| CancelHandle::new().0);
        let registered = self.sessions.lock().ok().is_some_and(|mut sessions| {
            let Some(state) = sessions.get_mut(&candidate.turn.session) else {
                return false;
            };
            if let Some((parent, _)) = &predecessor
                && (state.closed
                    || match parent {
                        Prerequisite::Speculative(parent) => {
                            !state.active_tasks.contains_key(parent)
                        }
                        Prerequisite::Observed(epoch)
                        | Prerequisite::DeferredSpeculative(_, epoch)
                        | Prerequisite::DeferredTranscript(epoch) => !state
                            .transitions
                            .as_ref()
                            .is_some_and(|history| Arc::ptr_eq(epoch, &history.epoch)),
                    }
                    || state.current_turn_ref() != candidate.turn
                    || state.auth.as_ref() != Some(&auth))
            {
                return false;
            }
            state
                .trace
                .candidate_dispatched_mono
                .get_or_insert(self.clock.now_mono());
            state.register_task(ActiveTask {
                dispatch_id,
                turn: candidate.turn.clone(),
                tool: candidate.tool.clone(),
                args: candidate.args.clone(),
                auth: auth.clone(),
                cancel_handle,
            });
            true
        });
        if predecessor.is_some() && !registered {
            if let Ok(mut sched) = self.scheduler.lock() {
                sched.complete_dispatch(
                    dispatch_id,
                    ReadLifecycleState::Cancelled,
                    None,
                    self.clock.now_mono(),
                );
            }
            return;
        }

        if let Some(trace) = &self.event_trace {
            self.trace(
                Some(&candidate.turn),
                TraceKind::Dispatch {
                    execution: dispatch_id.0,
                    predecessor: predecessor.as_ref().and_then(|(parent, _)| match parent {
                        Prerequisite::Speculative(id)
                        | Prerequisite::DeferredSpeculative(id, _) => Some(id.0),
                        Prerequisite::Observed(_) | Prerequisite::DeferredTranscript(_) => None,
                    }),
                    hypothesis: trace.hypothesis(&candidate, &auth),
                    cache_key: trace.cache_key(&key),
                    operation: trace.operation(&candidate.tool, &candidate.args, &auth),
                },
            );
        }
        self.counters
            .speculative_dispatches
            .fetch_add(1, Ordering::Relaxed);

        let executor = Arc::clone(&self.executor);
        let cache = self.cache.clone();
        let scheduler = Arc::clone(&self.scheduler);
        let sessions = Arc::clone(&self.sessions);
        let clock = Arc::clone(&self.clock);
        let counters = Arc::clone(&self.counters);
        let started_mono = clock.now_mono();
        let event_trace = self.event_trace.clone();
        let cache_generation = Arc::clone(&self.cache_generation);
        let is_dependent = predecessor
            .as_ref()
            .is_some_and(|(source, _)| !matches!(source, Prerequisite::DeferredTranscript(_)));
        let deadline_fenced = predecessor.is_some();
        let follow = (hop < 3
            && self.config.engine.mode != OperationMode::Observe
            && self.config.speculation.transparent_beam
            && (!self
                .policy
                .policy_for(&candidate.tool)
                .all_dependent_reads()
                .is_empty()
                || self.has_learned_param_edges_for(&auth, &candidate.tool)))
        .then(|| self.clone());

        tokio::spawn(async move {
            let req = ToolCallRequest {
                turn: Some(candidate.turn.clone()),
                auth: auth.clone(),
                tool: candidate.tool.clone(),
                args: candidate.args.clone(),
                idempotency_key: None,
                deadline: Some(candidate.deadline),
                speculative: true,
            };

            let read_stale = |now| {
                (deadline_fenced && now >= candidate.deadline)
                    || key.relevant_source_version.as_str()
                        != cache_generation.load(Ordering::SeqCst).to_string()
            };
            let result = tokio::select! {
                biased;
                _ = cancel_token.cancelled() => {
                    Err(SpecflowError::Cancelled("speculative read cancelled".to_owned()))
                }
                res = async {
                    if read_stale(clock.now_mono()) {
                        return Err(SpecflowError::Cancelled("speculative read stale or expired".to_owned()));
                    }
                    executor.call(req).await
                } => res,
            };

            let finished_mono = clock.now_mono();
            let result = if read_stale(finished_mono) {
                Err(SpecflowError::Cancelled(
                    "speculative read stale or expired".to_owned(),
                ))
            } else {
                result
            };
            let finished_wall = clock.now_wall();
            let elapsed_ms = finished_mono.saturating_sub_ms(started_mono) as f64;

            if let Some(trace) = &event_trace {
                let state = match &result {
                    Ok(response) if !response.is_error => ReadLifecycleState::Completed,
                    Err(SpecflowError::Cancelled(_)) => ReadLifecycleState::Cancelled,
                    _ => ReadLifecycleState::Failed,
                };
                trace.record(
                    finished_mono,
                    Some(&candidate.turn),
                    TraceKind::SpeculationFinished {
                        execution: dispatch_id.0,
                        state,
                    },
                );
            }
            match result {
                Ok(resp) => {
                    counters
                        .speculative_completed
                        .fetch_add(1, Ordering::Relaxed);
                    let evidence_generation = key.relevant_source_version.clone();
                    let dependent =
                        follow.and_then(|engine| (!resp.is_error).then(|| (engine, key.clone())));
                    if grant.cache && !resp.is_error {
                        let ttl_ms = if is_dependent {
                            grant
                                .max_ttl_ms
                                .min(candidate.deadline.saturating_sub_ms(finished_mono))
                        } else {
                            grant.max_ttl_ms
                        };
                        if cache.insert_positive(
                            key,
                            resp.clone(),
                            ttl_ms,
                            finished_mono,
                            finished_wall,
                        ) && let Some(trace) =
                            event_trace.as_ref().filter(|trace| trace.detailed())
                            && let Ok(payload) = serde_json::to_vec(&resp.payload)
                        {
                            trace.record(
                                finished_mono,
                                Some(&candidate.turn),
                                TraceKind::SpeculativeCacheStored {
                                    execution: dispatch_id.0,
                                    expires_mono_ns: finished_mono.saturating_add_ms(ttl_ms),
                                    payload_json_bytes: payload.len(),
                                },
                            );
                        }
                    }
                    if grant.context_injection && !resp.is_error {
                        let ttl_ms = grant.max_ttl_ms;
                        let expires_mono = finished_mono.saturating_add_ms(ttl_ms);
                        let expires_at = finished_wall
                            + chrono::Duration::milliseconds(
                                i64::try_from(ttl_ms).unwrap_or(i64::MAX),
                            );
                        let mut evidence = EvidenceCandidate {
                            cache_generation: Some(evidence_generation),
                            turn: candidate.turn.clone(),
                            args: candidate.args.clone(),
                            parent_call: parent_call.clone(),
                            priority: candidate.joint_confidence(),
                            item: EvidenceItem {
                                source: candidate.tool.clone(),
                                record_id: format!(
                                    "{}:{}:{}",
                                    candidate.turn.session, candidate.turn.turn, dispatch_id.0
                                ),
                                observed_at: resp.observed_at,
                                observed_mono: resp.observed_mono,
                                expires_at,
                                expires_mono,
                                source_version: resp.source_version.clone(),
                                policy_epoch: auth.policy_epoch,
                                tenant: auth.tenant.clone(),
                                principal: auth.principal.clone(),
                                scope_fingerprint: auth.scope_fingerprint(),
                                verified_for: candidate.args.to_value().unwrap_or(Value::Null),
                                data: resp.payload.clone(),
                            },
                        };
                        if let Ok(mut map) = sessions.lock()
                            && let Some(state) = map.get_mut(&candidate.turn.session)
                        {
                            state.trace.tool_completed_mono = Some(finished_mono);
                            if state.turn_id == candidate.turn.turn
                                && state
                                    .expected_calls
                                    .iter()
                                    .any(|(t, a)| *t == candidate.tool && *a == candidate.args)
                            {
                                evidence.turn.revision = state.revision.max(evidence.turn.revision);
                            }
                            state.add_evidence(evidence);
                        }
                    }
                    if let Ok(mut sched) = scheduler.lock() {
                        sched.complete_dispatch(
                            dispatch_id,
                            ReadLifecycleState::Completed,
                            Some(elapsed_ms),
                            finished_mono,
                        );
                    }
                    if let Some((engine, parent_key)) = dependent {
                        engine.dispatch_dependent_reads(
                            dispatch_id,
                            &candidate,
                            &auth,
                            &parent_key,
                            &resp,
                            finished_mono.saturating_sub_ms(started_mono),
                            hop,
                        );
                    }
                    if let Ok(mut map) = sessions.lock()
                        && let Some(state) = map.get_mut(&candidate.turn.session)
                    {
                        state.complete_task(dispatch_id);
                    }
                    if resp.is_error {
                        guard.complete(Err(SpecflowError::Cancelled(
                            "speculative read returned an error".to_owned(),
                        )));
                    } else {
                        guard.complete(Ok(resp));
                    }
                }
                Err(err) => {
                    let final_state = if matches!(err, SpecflowError::Cancelled(_)) {
                        counters
                            .speculative_cancelled
                            .fetch_add(1, Ordering::Relaxed);
                        ReadLifecycleState::Cancelled
                    } else {
                        counters.speculative_failed.fetch_add(1, Ordering::Relaxed);
                        ReadLifecycleState::Failed
                    };
                    if let Ok(mut map) = sessions.lock()
                        && let Some(state) = map.get_mut(&candidate.turn.session)
                    {
                        state.complete_task(dispatch_id);
                    }
                    if let Ok(mut sched) = scheduler.lock() {
                        sched.complete_dispatch(dispatch_id, final_state, None, finished_mono);
                    }
                    guard.complete(Err(SpecflowError::Cancelled(
                        "speculative result unavailable".to_owned(),
                    )));
                }
            }
        });
    }

    pub(super) fn bind_dependent_read(
        &self,
        parent: &Candidate,
        auth: &AuthContext,
        parent_key: &CacheKey,
        result: &ToolCallResponse,
        parent_elapsed_ms: u64,
    ) -> Option<DependentPlan> {
        self.bind_dependent_reads(parent, auth, parent_key, result, parent_elapsed_ms)
            .into_iter()
            .next()
    }

    pub(super) fn bind_dependent_reads(
        &self,
        parent: &Candidate,
        auth: &AuthContext,
        parent_key: &CacheKey,
        result: &ToolCallResponse,
        parent_elapsed_ms: u64,
    ) -> Vec<DependentPlan> {
        let policy = self.policy.policy_for(&parent.tool);
        let mut read_specs: Vec<DependentRead> =
            policy.all_dependent_reads().into_iter().cloned().collect();
        let min_conf = self.learned_param_min_confirmations();
        let catalog = self.catalog_version.load(Ordering::SeqCst);
        if let Ok(edges) = self.learned_param_edges.lock()
            && let Some(list) = edges.get(&(
                auth.tenant.clone(),
                auth.principal.clone(),
                auth.policy_epoch,
                catalog,
            ))
        {
            for edge in list {
                if edge.parent_tool == parent.tool
                    && edge.confirmations >= min_conf
                    && !read_specs.iter().any(|r| r.tool == edge.child_tool)
                {
                    read_specs.push(DependentRead {
                        tool: edge.child_tool.clone(),
                        collection_pointer: edge.collection_pointer.clone(),
                        value_pointer: edge.value_pointer.clone(),
                        argument: edge.argument.clone(),
                        max_fanout: 2,
                    });
                }
            }
        }
        if read_specs.is_empty() {
            return Vec::new();
        }
        let now = self.clock.now_mono();
        let deadline = parent
            .deadline
            .min(result.observed_mono.saturating_add_ms(policy.max_ttl_ms));
        if deadline <= now
            || result.tool != parent.tool
            || result.schema_version != parent_key.schema_version
            || result.source_version.as_str().is_empty()
            || !self
                .tool_spec(&parent.tool)
                .is_some_and(|spec| auth.has_scopes(&spec.required_scopes))
        {
            return Vec::new();
        }
        let mut plans = Vec::new();
        let mut seen_keys = std::collections::HashSet::new();
        for read in read_specs {
            let owned_items: Vec<&Value>;
            let items: &[Value] = if read.collection_pointer.is_empty() {
                owned_items = vec![&result.payload];
                &[]
            } else {
                let Some(arr) = result
                    .payload
                    .pointer(&read.collection_pointer)
                    .and_then(Value::as_array)
                else {
                    continue;
                };
                owned_items = Vec::new();
                arr.as_slice()
            };
            let item_count = if read.collection_pointer.is_empty() {
                owned_items.len()
            } else {
                items.len()
            };
            if read.max_fanout == 1 && item_count != 1 {
                continue;
            }
            let Some(spec) = self.tool_spec(&read.tool) else {
                continue;
            };
            if spec.upstream != parent_key.upstream_id || !auth.has_scopes(&spec.required_scopes) {
                continue;
            }
            let SpeculativeDecision::Dispatch(mut grant) = self
                .policy
                .evaluate_speculative_read(&read.tool, auth, None)
            else {
                continue;
            };
            if !grant.cache {
                continue;
            }
            grant.max_ttl_ms = grant.max_ttl_ms.min(deadline.saturating_sub_ms(now));

            let item_refs: Vec<&Value> = if read.collection_pointer.is_empty() {
                owned_items
            } else {
                items.iter().take(read.max_fanout).collect()
            };
            for item in item_refs {
                let Some(value) = item.pointer(&read.value_pointer).filter(|value| {
                    value
                        .as_str()
                        .is_some_and(|s| !s.is_empty() && s.len() <= 256)
                        || value.is_i64()
                }) else {
                    continue;
                };
                let Ok(args) =
                    CanonicalArgs::from_value(&serde_json::json!({(&read.argument): value}))
                else {
                    continue;
                };
                if !self.validate_candidate_args(&read.tool, &args) {
                    continue;
                }
                if !seen_keys.insert((read.tool.clone(), args.clone())) {
                    continue;
                }
                let key = self.build_cache_key(auth, &read.tool, &args);
                if key.relevant_source_version != parent_key.relevant_source_version {
                    continue;
                }
                let mut candidate = parent.clone();
                candidate.tool = read.tool.clone();
                candidate.args = args;
                candidate.arg_states = BTreeMap::from([(
                    read.argument.clone(),
                    crate::predict::ArgValueState::InferredFromContext(value.clone()),
                )]);
                candidate.deadline = deadline;
                candidate.predicted_remaining_ms = parent
                    .predicted_remaining_ms
                    .saturating_sub(u32::try_from(parent_elapsed_ms).unwrap_or(u32::MAX));
                plans.push(DependentPlan {
                    candidate,
                    grant: grant.clone(),
                    key,
                    parent_operation: self
                        .event_trace
                        .as_ref()
                        .map(|trace| trace.operation(&parent.tool, &parent.args, auth)),
                    parent_call: Some((parent.tool.clone(), parent.args.clone())),
                });
            }
        }
        plans
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch_dependent_reads(
        &self,
        parent_id: DispatchId,
        parent: &Candidate,
        auth: &AuthContext,
        parent_key: &CacheKey,
        result: &ToolCallResponse,
        parent_elapsed_ms: u64,
        parent_hop: u8,
    ) {
        let plans = self.bind_dependent_reads(parent, auth, parent_key, result, parent_elapsed_ms);
        if plans.is_empty() {
            return;
        }
        let mode = self.config.speculation.dependent_prediction;
        for mut plan in plans {
            if mode != DependentPrediction::Fixed {
                let (probability, lead) = if mode == DependentPrediction::Adaptive {
                    (
                        f32::from(self.user_requests_dependency(
                            &parent.turn,
                            auth,
                            &plan.candidate.tool,
                        )),
                        0,
                    )
                } else {
                    self.transition_probability(
                        &parent.turn,
                        auth,
                        &parent.tool,
                        &plan.candidate.tool,
                    )
                    .or_else(|| {
                        self.learned_param_edge_probability(
                            auth,
                            &parent.tool,
                            &plan.candidate.tool,
                        )
                    })
                    .or_else(|| {
                        ((mode == DependentPrediction::Continuous
                            && self.user_requests_dependency(
                                &parent.turn,
                                auth,
                                &plan.candidate.tool,
                            ))
                            || self.config.speculation.policy_profile
                                == Some(crate::config::SpeculationPolicyProfile::Aggressive))
                        .then_some((0.9, 0))
                    })
                    .unwrap_or_default()
                };
                plan.candidate.p_tool *= probability;
                if mode == DependentPrediction::Continuous {
                    if self.config.speculation.dependent_dispatch
                        == DependentDispatch::FreshnessAware
                    {
                        plan.candidate.predicted_remaining_ms =
                            plan.candidate.predicted_remaining_ms.saturating_add(lead);
                    } else {
                        plan.candidate.predicted_remaining_ms =
                            plan.candidate.predicted_remaining_ms.max(lead);
                    }
                }
                self.trace_transition(&plan, auth, probability, "speculative_result");
            }
            self.schedule_read_plan_with_hop(
                Some(Prerequisite::Speculative(parent_id)),
                auth,
                plan,
                parent_hop.saturating_add(1),
            );
        }
    }

    fn dispatch_read_plan_with_hop(
        &self,
        parent: Option<Prerequisite>,
        auth: &AuthContext,
        mut plan: DependentPlan,
        hop: u8,
    ) {
        let now = self.clock.now_mono();
        if plan.key.relevant_source_version.as_str()
            != self.cache_generation.load(Ordering::SeqCst).to_string()
            || self.cache.get(&plan.key, now).is_some()
            || (self.config.speculation.dependent_prediction != DependentPrediction::Fixed
                && self.cache.is_inflight(&plan.key))
        {
            return;
        }
        if parent
            .as_ref()
            .is_some_and(|source| !matches!(source, Prerequisite::DeferredTranscript(_)))
        {
            plan.grant.max_ttl_ms = plan
                .grant
                .max_ttl_ms
                .min(plan.candidate.deadline.saturating_sub_ms(now));
        }
        let DependentPlan {
            candidate,
            grant,
            key,
            parent_call,
            ..
        } = plan;
        let mut schedule = ScheduleCandidate {
            candidate,
            principal: auth.principal.clone(),
            authorized: true,
            policy_allows_speculation: true,
            tool_max_parallel: Some(grant.max_parallel),
            estimated_result_bytes: grant.max_result_bytes.min(4096),
            cost_units: grant.cost_units(),
            utility_input: UtilityInput::default(),
            bypass_debounce: hop > 0,
        };
        let decision = self.scheduler.lock().ok().and_then(|mut scheduler| {
            schedule.utility_input.overlap_ms = scheduler.estimated_overlap_ms();
            if self.config.speculation.dependent_prediction != DependentPrediction::Fixed {
                schedule.utility_input.resource_penalty_ms_equiv = 25.0
                    * scheduler.in_flight_count() as f64
                    / self.config.engine.max_parallel_tools as f64;
            }
            match parent {
                Some(Prerequisite::Observed(_)) => {
                    scheduler.schedule_from_confirmed_parent(schedule, now)
                }
                _ => scheduler.evaluate_and_schedule(&[schedule], now).pop(),
            }
        });
        if let Some(ScheduleDecision::Dispatch {
            id,
            candidate,
            cancel_token,
            ..
        }) = decision
        {
            self.dispatch_speculative_read(
                id,
                candidate,
                auth.clone(),
                grant,
                cancel_token,
                parent.map(|parent| (parent, key)),
                parent_call,
                hop,
            );
        }
    }

    pub fn effective_session_auth(
        &self,
        session: &SessionId,
        caller_auth: &AuthContext,
    ) -> Result<AuthContext> {
        let Ok(sessions) = self.sessions.lock() else {
            return Ok(caller_auth.clone());
        };
        let Some(state) = sessions.get(session) else {
            return Ok(caller_auth.clone());
        };
        let Some(session_auth) = &state.auth else {
            return Ok(caller_auth.clone());
        };
        if caller_auth.tenant != session_auth.tenant
            || caller_auth.principal != session_auth.principal
            || caller_auth.policy_epoch != session_auth.policy_epoch
        {
            return Err(SpecflowError::Unauthorized(
                "session identity mismatch".to_owned(),
            ));
        }
        let mut attenuated = caller_auth.clone();
        attenuated.scopes = caller_auth
            .scopes
            .intersection(&session_auth.scopes)
            .cloned()
            .collect();
        Ok(attenuated)
    }

    pub async fn call(&self, mut req: ToolCallRequest) -> Result<ToolCallResponse> {
        if let Some(turn_ref) = &req.turn {
            req.auth = self.effective_session_auth(&turn_ref.session, &req.auth)?;
        }
        if let Some(turn_ref) = &req.turn
            && let Ok(mut sessions) = self.sessions.lock()
            && let Some(state) = sessions.get_mut(&turn_ref.session)
            && state.turn_id == turn_ref.turn
            && let Some(final_mono) = state.last_final_mono.take()
        {
            let now = self.clock.now_mono();
            let elapsed_ms = now.saturating_sub_ns(final_mono) as f64 / 1_000_000.0;
            if let Ok(mut sched) = self.scheduler.lock() {
                sched.record_demand_overlap_ms(elapsed_ms);
            }
        }
        let observation = self.begin_observation(&req);
        let trace_call = self.event_trace.as_ref().map(|trace| {
            let operation = trace.operation(&req.tool, &req.args, &req.auth);
            let execution = trace.execution();
            self.trace(
                req.turn.as_ref(),
                TraceKind::AgentCallStarted {
                    execution,
                    operation,
                    tool: trace.tool(&req.tool),
                },
            );
            (execution, operation)
        });
        let turn = trace_call.and(req.turn.clone());
        let result = self.call_inner(req, trace_call).await;
        if let Some((execution, operation)) = trace_call {
            self.trace(
                turn.as_ref(),
                TraceKind::AgentCallFinished {
                    execution,
                    operation,
                    origin: result.as_ref().ok().map(|response| response.origin),
                    success: result.as_ref().is_ok_and(|response| !response.is_error),
                },
            );
        }
        if let Some(observation) = observation {
            self.finish_observation(observation, &result);
        }
        result
    }

    async fn call_inner(
        &self,
        req: ToolCallRequest,
        trace_call: Option<(crate::telemetry::TraceId, crate::telemetry::TraceId)>,
    ) -> Result<ToolCallResponse> {
        let policy = self.policy.evaluate_normal_call(&req.tool, &req.auth);
        if let Some((_, operation)) = trace_call {
            self.trace(
                req.turn.as_ref(),
                TraceKind::Decision {
                    phase: TracePhase::AgentCall,
                    operation,
                    allowed: policy.is_ok(),
                },
            );
        }
        let policy = policy?;

        if req.speculative {
            match self
                .policy
                .evaluate_speculative_read(&req.tool, &req.auth, None)
            {
                SpeculativeDecision::Dispatch(_) => {}
                SpeculativeDecision::Deny(reason) => {
                    return Err(SpecflowError::Unauthorized(format!(
                        "speculative read denied for '{}': {reason:?}",
                        req.tool
                    )));
                }
            }
        }

        self.validate_call_schema(&req.tool, &req.args)?;

        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();

        if !policy.cache {
            let res = self.executor.call(req).await;
            if !policy.effect.is_read_only() {
                self.invalidate_cache_generation();
            }
            return res;
        }

        let key = self.build_cache_key(&req.auth, &req.tool, &req.args);
        if let (Some(trace), Some((execution, _))) = (&self.event_trace, trace_call) {
            self.trace(
                req.turn.as_ref(),
                TraceKind::AgentCacheKey {
                    execution,
                    cache_key: trace.cache_key(&key),
                },
            );
        }

        if let Some(lookup) = self.cache.get(&key, now_mono) {
            return match lookup {
                CacheLookup::Positive(resp) => {
                    self.counters.cache_hits.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut cal) = self.source_calibrator.lock() {
                        cal.record_outcome(&key, true);
                    }
                    if let Ok(mut sched) = self.scheduler.lock() {
                        sched.record_cache_outcome(true);
                    }
                    Ok(resp)
                }
                CacheLookup::Negative(err) => Err(err),
            };
        }

        if self.config.speculation.coalesce_requests {
            match self.cache.acquire_inflight(key.clone()) {
                CoalesceRole::Follower(waiter) => {
                    self.counters.inflight_joins.fetch_add(1, Ordering::Relaxed);
                    let timeout = req.deadline.map(|dl| {
                        let remaining_ms = dl.saturating_sub_ms(self.clock.now_mono());
                        Duration::from_millis(remaining_ms)
                    });
                    match waiter.wait(timeout).await {
                        Err(SpecflowError::Cancelled(_)) => {}
                        result => return result,
                    }
                }
                CoalesceRole::Leader(guard) => {
                    if let Some(local_resp) = self.try_local_memory(&req, policy).await {
                        self.counters
                            .local_memory_hits
                            .fetch_add(1, Ordering::Relaxed);
                        self.cache.insert_positive(
                            key,
                            local_resp.clone(),
                            policy.max_ttl_ms,
                            now_mono,
                            now_wall,
                        );
                        guard.complete(Ok(local_resp.clone()));
                        return Ok(local_resp);
                    }

                    self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut cal) = self.source_calibrator.lock() {
                        cal.record_outcome(&key, false);
                    }
                    if let Ok(mut sched) = self.scheduler.lock() {
                        sched.record_cache_outcome(false);
                    }
                    let res = self.executor.call(req).await;
                    let done_mono = self.clock.now_mono();
                    let done_wall = self.clock.now_wall();
                    match &res {
                        Ok(resp) if !resp.is_error => {
                            self.cache.insert_positive(
                                key,
                                resp.clone(),
                                policy.max_ttl_ms,
                                done_mono,
                                done_wall,
                            );
                        }
                        Err(err) if policy.negative_cache_ttl_ms > 0 => {
                            self.cache.insert_negative(
                                key,
                                err.clone(),
                                policy.negative_cache_ttl_ms,
                                done_mono,
                                done_wall,
                            );
                        }
                        _ => {}
                    }
                    guard.complete(res.clone());
                    return res;
                }
            }
        }

        if let Some(local_resp) = self.try_local_memory(&req, policy).await {
            self.counters
                .local_memory_hits
                .fetch_add(1, Ordering::Relaxed);
            self.cache.insert_positive(
                key,
                local_resp.clone(),
                policy.max_ttl_ms,
                now_mono,
                now_wall,
            );
            return Ok(local_resp);
        }

        self.counters.cache_misses.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut cal) = self.source_calibrator.lock() {
            cal.record_outcome(&key, false);
        }
        if let Ok(mut sched) = self.scheduler.lock() {
            sched.record_cache_outcome(false);
        }
        let res = self.executor.call(req).await;
        let done_mono = self.clock.now_mono();
        let done_wall = self.clock.now_wall();
        match &res {
            Ok(resp) if !resp.is_error => {
                self.cache.insert_positive(
                    key,
                    resp.clone(),
                    policy.max_ttl_ms,
                    done_mono,
                    done_wall,
                );
            }
            Err(err) if policy.negative_cache_ttl_ms > 0 => {
                self.cache.insert_negative(
                    key,
                    err.clone(),
                    policy.negative_cache_ttl_ms,
                    done_mono,
                    done_wall,
                );
            }
            _ => {}
        }
        res
    }

    async fn try_local_memory(
        &self,
        req: &ToolCallRequest,
        policy: &crate::policy::ToolPolicy,
    ) -> Option<ToolCallResponse> {
        if !policy.sync || !self.config.memory.sync_enabled {
            return None;
        }
        let store = self.knowledge_store.as_ref()?;
        let query = KnowledgeQuery {
            auth: req.auth.clone(),
            source_id: Some(req.tool.0.clone()),
            text_query: None,
            limit: 1,
            now_wall: self.clock.now_wall(),
        };
        let records = store.query_view(query).await.ok()?;
        let record = records.into_iter().next()?;
        let schema_version = self
            .tool_spec(&req.tool)
            .map(|s| s.schema.version)
            .unwrap_or_else(|| SchemaVersion::new("1"));
        Some(ToolCallResponse {
            tool: req.tool.clone(),
            schema_version,
            source_version: record.source_version,
            payload: record.payload,
            is_error: false,
            observed_at: record.observed_at,
            observed_mono: self.clock.now_mono(),
            origin: ToolCallOrigin::LocalMemory,
        })
    }

    pub fn evidence_for(
        &self,
        turn: &TurnRef,
        auth: &AuthContext,
        max_tokens: Option<usize>,
    ) -> CompileResult {
        let generation = self.cache_generation.load(Ordering::SeqCst).to_string();
        let (candidates, mut expected_calls) = self
            .sessions
            .lock()
            .ok()
            .and_then(|map| {
                map.get(&turn.session).map(|s| {
                    (
                        s.evidence_candidates()
                            .iter()
                            .filter(|candidate| {
                                candidate
                                    .cache_generation
                                    .as_ref()
                                    .is_some_and(|version| version.as_str() == generation)
                            })
                            .cloned()
                            .collect::<Vec<_>>(),
                        s.expected_calls().to_vec(),
                    )
                })
            })
            .unwrap_or_default();

        for cand in &candidates {
            if cand.turn.turn == turn.turn
                && let Some((pt, pa)) = &cand.parent_call
                && expected_calls.iter().any(|(t, a)| t == pt && a == pa)
                && !expected_calls
                    .iter()
                    .any(|(t, a)| *t == cand.item.source && *a == cand.args)
            {
                expected_calls.push((cand.item.source.clone(), cand.args.clone()));
            }
        }

        let expectation = IntentExpectation {
            turn: turn.clone(),
            expected_calls,
            expected_source_versions: BTreeMap::new(),
        };

        let compiler = match max_tokens {
            Some(tokens) => {
                let mut cfg = self.context_compiler.config().clone();
                cfg.max_tokens = tokens;
                ContextCompiler::new(cfg)
            }
            None => self.context_compiler.clone(),
        };

        let result = compiler.compile(&expectation, &candidates, auth, self.clock.as_ref());

        if let Ok(mut map) = self.sessions.lock()
            && let Some(state) = map.get_mut(&turn.session)
        {
            let now = self.clock.now_mono();
            state.trace.context_verified_mono = Some(now);
            state.trace.context_delivered_mono = Some(now);
        }

        result
    }

    pub async fn prepare_write(&self, req: PrepareRequest) -> Result<PreparedAction> {
        let decision = self.policy.evaluate_prepare_write(&req.tool.id, &req.auth);
        self.trace_action(&req.action_id, TracePhase::Prepare, decision.is_ok());
        decision?;
        self.write_manager.prepare_locally(req).await
    }

    pub async fn verify_write_intent(
        &self,
        action_id: &ActionId,
        final_args: &Value,
        current_sources: &BTreeMap<String, SourceVersion>,
        auth: &AuthContext,
    ) -> Result<PreparedAction> {
        let result = self
            .write_manager
            .verify_intent(action_id, final_args, current_sources, auth)
            .await;
        self.trace_action(action_id, TracePhase::VerifyIntent, result.is_ok());
        result
    }

    pub async fn authorize_write(
        &self,
        approval: &Approval,
        current_sources: &BTreeMap<String, SourceVersion>,
    ) -> Result<PreparedAction> {
        let result = self
            .write_manager
            .authorize(approval, current_sources)
            .await;
        self.trace_action(&approval.action_id, TracePhase::Authorize, result.is_ok());
        result
    }

    pub async fn commit_write(
        &self,
        action_id: &ActionId,
        auth: &AuthContext,
        deadline: Option<MonoTime>,
    ) -> Result<ToolCallResponse> {
        let result = self.write_manager.commit(action_id, auth, deadline).await;
        self.trace_action(action_id, TracePhase::Commit, result.is_ok());
        if result.is_ok() || matches!(result, Err(SpecflowError::UnknownCommitOutcome { .. })) {
            self.invalidate_cache_generation();
        }
        result
    }

    pub async fn reconcile_write(
        &self,
        action_id: &ActionId,
        final_state: ActionState,
        detail: impl Into<String>,
    ) -> Result<PreparedAction> {
        self.write_manager
            .reconcile(action_id, final_state, detail)
            .await
    }

    fn tool_spec(&self, tool: &ToolId) -> Option<ToolSpec> {
        self.catalog.read().ok()?.get(tool).cloned()
    }

    pub fn evaluate_fast_path(
        &self,
        registry: &FastPathRegistry,
        turn: &TurnRef,
        auth: &AuthContext,
        compiled_context: &crate::types::CompiledContext,
        final_text: Option<&str>,
        host_opted_in: bool,
    ) -> FastPathDecision {
        let expected_calls = self
            .sessions
            .lock()
            .ok()
            .and_then(|map| map.get(&turn.session).map(|s| s.expected_calls().to_vec()))
            .unwrap_or_default();
        registry.evaluate(&FastPathRequest {
            turn,
            auth,
            policy: &self.policy,
            compiled_context,
            expected_calls: &expected_calls,
            final_text,
            host_opted_in,
            now_mono: self.clock.now_mono(),
            now_wall: self.clock.now_wall(),
        })
    }

    fn canonicalize_for_tool(
        &self,
        tool: &ToolId,
        args: &CanonicalArgs,
        auth: &AuthContext,
        now_wall: chrono::DateTime<chrono::Utc>,
    ) -> CanonicalArgs {
        let equivalence = &self.policy.policy_for(tool).equivalence;
        if equivalence.is_strict() {
            return args.clone();
        }
        let schema = self.tool_spec(tool).map(|spec| spec.schema.input_schema);
        canonicalize_canonical_args_with_policy(
            tool,
            args,
            schema.as_ref(),
            equivalence,
            auth,
            now_wall,
        )
    }

    fn build_cache_key(&self, auth: &AuthContext, tool: &ToolId, args: &CanonicalArgs) -> CacheKey {
        let (upstream, schema_version) = self
            .tool_spec(tool)
            .map(|spec| (spec.upstream, spec.schema.version))
            .unwrap_or_else(|| (UpstreamId::new("default"), SchemaVersion::new("1")));
        let normalized_args = if self.config.prediction.backend == "schema_only" {
            args.clone()
        } else {
            self.canonicalize_for_tool(tool, args, auth, self.clock.now_wall())
        };
        CacheKey::from_auth(
            auth,
            upstream,
            tool.clone(),
            schema_version,
            normalized_args,
            BTreeMap::new(),
            SourceVersion::new(self.cache_generation.load(Ordering::SeqCst).to_string()),
        )
    }

    fn validate_candidate_args(&self, tool: &ToolId, args: &CanonicalArgs) -> bool {
        self.validate_call_schema(tool, args).is_ok()
    }

    fn validate_call_schema(&self, tool: &ToolId, args: &CanonicalArgs) -> Result<()> {
        let Some(spec) = self.tool_spec(tool) else {
            return Ok(());
        };
        let value = args.to_value()?;
        let validator = jsonschema::validator_for(&spec.schema.input_schema).map_err(|err| {
            SpecflowError::InvalidSchema(format!("invalid tool schema for '{tool}': {err}"))
        })?;
        if let Err(err) = validator.validate(&value) {
            return Err(SpecflowError::InvalidSchema(format!(
                "arguments failed schema validation for '{tool}': {err}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::json;
    use tokio::sync::Notify;

    use super::*;
    use crate::actions::InMemoryWriteLedger;
    use crate::clock::ManualClock;
    use crate::policy::{EffectClass, ToolPolicy};
    use crate::types::{PolicyEpoch, PrincipalId, TenantId, ToolSchema, TranscriptDelta};

    struct StaticPredictor {
        candidates: Vec<Candidate>,
        panic_on_update: bool,
    }

    impl Predictor for StaticPredictor {
        fn update(&mut self, input: &PredictionInput<'_>) -> Vec<Candidate> {
            if self.panic_on_update {
                panic!("simulated predictor failure");
            }
            self.candidates
                .iter()
                .cloned()
                .map(|mut c| {
                    c.turn = input.delta.turn.clone();
                    c
                })
                .collect()
        }

        fn on_catalog_changed(&mut self, _catalog: &[ToolSpec]) {}

        fn reset_session(&mut self, _session: &SessionId) {}
    }

    struct MockExecutor {
        calls: AtomicUsize,
        gate: Option<Arc<Notify>>,
        clock: Arc<ManualClock>,
    }

    impl ToolExecutor for MockExecutor {
        fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
            let count = self.calls.fetch_add(1, Ordering::SeqCst) + 1;
            let gate = self.gate.clone();
            let now_mono = self.clock.now_mono();
            let now_wall = self.clock.now_wall();
            Box::pin(async move {
                if let Some(notify) = gate {
                    notify.notified().await;
                }
                Ok(ToolCallResponse {
                    tool: req.tool,
                    schema_version: SchemaVersion::new("1"),
                    source_version: SourceVersion::new("v1"),
                    payload: json!({"call_number": count, "args": req.args.to_value().unwrap()}),
                    is_error: false,
                    observed_at: now_wall,
                    observed_mono: now_mono,
                    origin: ToolCallOrigin::Upstream,
                })
            })
        }

        fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn health(&self) -> BoxFuture<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    fn test_auth(principal: &str, scopes: &[&str]) -> AuthContext {
        AuthContext {
            tenant: TenantId::new("tenant-a"),
            principal: PrincipalId::new(principal),
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    fn test_policy() -> Arc<PolicyEngine> {
        let mut tools = BTreeMap::new();
        tools.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                sync: false,
                context_injection: true,
                allow_zero_llm_fast_path: false,
                max_ttl_ms: 30_000,
                max_parallel: 2,
                max_result_bytes: 65_536,
                requires: BTreeSet::from(["weather.read".to_owned()]),
                prepare_locally: false,
                commit_requires_authorization: false,
                negative_cache_ttl_ms: 0,
                dependent_read: None,
                ..ToolPolicy::unknown_default()
            },
        );
        tools.insert(
            ToolId::new("email.send"),
            ToolPolicy {
                effect: EffectClass::Write,
                speculate: false,
                cache: false,
                sync: false,
                context_injection: false,
                allow_zero_llm_fast_path: false,
                max_ttl_ms: 0,
                max_parallel: 1,
                max_result_bytes: 65_536,
                requires: BTreeSet::from(["email.send".to_owned()]),
                prepare_locally: true,
                commit_requires_authorization: true,
                negative_cache_ttl_ms: 0,
                dependent_read: None,
                ..ToolPolicy::unknown_default()
            },
        );
        Arc::new(PolicyEngine::new(PolicyEpoch(1), tools).unwrap())
    }

    fn weather_spec() -> ToolSpec {
        ToolSpec {
            id: ToolId::new("weather.forecast"),
            upstream: UpstreamId::new("mock"),
            name: "weather.forecast".to_owned(),
            description: "Get weather forecast".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({
                    "type": "object",
                    "required": ["location"],
                    "properties": {
                        "location": { "type": "string" }
                    }
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["weather.read".to_owned()]),
        }
    }

    fn email_spec() -> ToolSpec {
        ToolSpec {
            id: ToolId::new("email.send"),
            upstream: UpstreamId::new("mock"),
            name: "email.send".to_owned(),
            description: "Send an email".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({
                    "type": "object",
                    "required": ["to", "subject", "body"],
                    "properties": {
                        "to": { "type": "string" },
                        "subject": { "type": "string" },
                        "body": { "type": "string" }
                    }
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["email.send".to_owned()]),
        }
    }

    #[tokio::test]
    async fn transparent_call_miss_hit_and_inflight_join() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let gate = Arc::new(Notify::new());
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: Some(Arc::clone(&gate)),
            clock: Arc::clone(&clock),
        });
        let engine = Arc::new(
            SpecflowEngine::new(
                SpecflowConfig::default(),
                test_policy(),
                Box::new(StaticPredictor {
                    candidates: Vec::new(),
                    panic_on_update: false,
                }),
                executor.clone(),
                Arc::new(InMemoryWriteLedger::new()),
                None,
                clock.clone(),
            )
            .unwrap(),
        );
        engine.register_tools(vec![weather_spec()]);

        let req = ToolCallRequest {
            turn: None,
            auth: test_auth("alice", &["weather.read"]),
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
            idempotency_key: None,
            deadline: None,
            speculative: false,
        };

        let e1 = Arc::clone(&engine);
        let r1 = req.clone();
        let h1 = tokio::spawn(async move { e1.call(r1).await });

        tokio::task::yield_now().await;

        let e2 = Arc::clone(&engine);
        let r2 = req.clone();
        let h2 = tokio::spawn(async move { e2.call(r2).await });

        tokio::task::yield_now().await;
        gate.notify_waiters();

        let resp1 = h1.await.unwrap().unwrap();
        let resp2 = h2.await.unwrap().unwrap();

        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);
        assert!(
            (resp1.origin == ToolCallOrigin::Upstream
                && resp2.origin == ToolCallOrigin::InFlightJoin)
                || (resp2.origin == ToolCallOrigin::Upstream
                    && resp1.origin == ToolCallOrigin::InFlightJoin)
        );

        let resp3 = engine.call(req.clone()).await.unwrap();
        assert_eq!(resp3.origin, ToolCallOrigin::CacheHit);
        assert_eq!(executor.calls.load(Ordering::SeqCst), 1);

        engine
            .process_event(
                Event::ResourceChanged(crate::types::ResourceChanged {
                    upstream: UpstreamId::new("mock"),
                    source_id: "weather".to_owned(),
                    source_version: SourceVersion::new("v2"),
                    observed_at: clock.now_mono(),
                }),
                None,
            )
            .await;
        let uncached = {
            let engine = engine.clone();
            tokio::spawn(async move { engine.call(req).await })
        };
        tokio::task::yield_now().await;
        gate.notify_waiters();
        assert_eq!(
            uncached.await.unwrap().unwrap().origin,
            ToolCallOrigin::Upstream
        );
        assert_eq!(executor.calls.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    #[ignore = "release-mode telemetry overhead benchmark"]
    async fn telemetry_overhead() {
        let mut engines = Vec::new();
        let turn = TurnRef {
            session: SessionId::new("bench"),
            revision: 1,
            turn: 1,
        };
        let candidates = ["Porto", "Lisbon"].map(|location| Candidate {
            turn: turn.clone(),
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": location})).unwrap(),
            arg_states: BTreeMap::new(),
            p_tool: 0.9,
            p_args_given_tool: 0.8,
            p_stable_given_args: 1.0,
            ready: false,
            predicted_remaining_ms: 500,
            deadline: MonoTime::from_ms(5000),
        });
        for level in [TraceLevel::Off, TraceLevel::Lifecycle, TraceLevel::Detailed] {
            let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
            let executor = Arc::new(MockExecutor {
                calls: AtomicUsize::new(0),
                gate: None,
                clock: Arc::clone(&clock),
            });
            let mut cfg = SpecflowConfig::default();
            cfg.telemetry.trace_level = level;
            cfg.engine.mode = OperationMode::Observe;
            let engine = SpecflowEngine::new(
                cfg,
                test_policy(),
                Box::new(StaticPredictor {
                    candidates: candidates.to_vec(),
                    panic_on_update: false,
                }),
                executor.clone(),
                Arc::new(InMemoryWriteLedger::new()),
                None,
                Arc::new(crate::clock::SystemClock::new()),
            )
            .unwrap();
            engines.push((level, engine, executor));
        }

        let req = ToolCallRequest {
            turn: None,
            auth: test_auth("alice", &["weather.read"]),
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
            idempotency_key: None,
            deadline: None,
            speculative: false,
        };
        for (_, engine, _) in &engines {
            for _ in 0..1000 {
                std::hint::black_box(engine.call(req.clone()).await.unwrap());
            }
        }
        const CALLS: usize = 20_000;
        for round in 0..7 {
            for offset in 0..engines.len() {
                let (level, engine, executor) = &engines[(round + offset) % engines.len()];
                let start = std::time::Instant::now();
                for _ in 0..CALLS {
                    let result = engine.call(req.clone()).await.unwrap();
                    assert_eq!(result.origin, ToolCallOrigin::CacheHit);
                    std::hint::black_box(result);
                }
                let ns = start.elapsed().as_nanos() / CALLS as u128;
                assert_eq!(executor.calls.load(Ordering::Relaxed), 1);
                println!("round={round} level={level:?} calls={CALLS} ns_per_call={ns}");

                let start = std::time::Instant::now();
                for index in 0..CALLS {
                    let mut turn = turn.clone();
                    turn.revision = (round * CALLS + index) as u64 + 1;
                    engine
                        .process_event(
                            Event::TranscriptDelta(TranscriptDelta {
                                turn,
                                text: "weather".to_owned(),
                                stable_prefix_bytes: 7,
                                is_final: false,
                                audio_end_sample: 0,
                                observed_at: MonoTime::ZERO,
                            }),
                            Some(req.auth.clone()),
                        )
                        .await;
                }
                let ns = start.elapsed().as_nanos() / CALLS as u128;
                let revisions = engine.session_trace(&turn.session).unwrap().revisions;
                assert_eq!(revisions, ((round + 1) * CALLS) as u64);
                println!("round={round} level={level:?} revisions={CALLS} ns_per_revision={ns}");
            }
        }
    }

    struct BeamExecutor(AtomicUsize);

    impl ToolExecutor for BeamExecutor {
        fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
            Box::pin(async { Ok(vec![weather_spec()]) })
        }

        fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Box::pin(async move {
                assert_eq!(req.tool.as_str(), "weather.forecast");
                assert!(req.auth.scopes.contains("weather.read"));
                tokio::time::sleep(Duration::from_millis(18)).await;
                let args = req.args.to_value()?;
                Ok(ToolCallResponse {
                    tool: req.tool,
                    schema_version: SchemaVersion::new("1"),
                    source_version: SourceVersion::new("fixture"),
                    payload: json!({"location": args["location"]}),
                    is_error: false,
                    observed_at: chrono::Utc::now(),
                    observed_mono: MonoTime::ZERO,
                    origin: ToolCallOrigin::Upstream,
                })
            })
        }

        fn cancel_hint(&self, _: &TurnRef, _: &ToolId) -> BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn health(&self) -> BoxFuture<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    async fn beam_trial(
        width: usize,
        target: &str,
        lead_ms: u64,
        trace_file: Option<&std::path::Path>,
    ) {
        let clock = Arc::new(crate::clock::SystemClock::new());
        let executor = Arc::new(BeamExecutor(AtomicUsize::new(0)));
        let turn = TurnRef {
            session: SessionId::new("beam"),
            turn: 1,
            revision: 1,
        };
        let tool = ToolId::new("weather.forecast");
        let auth = test_auth("alice", &["weather.read"]);
        let args =
            |location: &str| CanonicalArgs::from_value(&json!({"location": location})).unwrap();
        let candidates: Vec<_> = ["Porto", "Paris", "Lisbon", "Rome"]
            .into_iter()
            .enumerate()
            .map(|(i, city)| Candidate {
                turn: turn.clone(),
                tool: tool.clone(),
                args: args(city),
                arg_states: BTreeMap::new(),
                p_tool: 0.99 - i as f32 * 0.03,
                p_args_given_tool: 1.0,
                p_stable_given_args: 1.0,
                ready: true,
                predicted_remaining_ms: 60,
                deadline: MonoTime::from_ms(10_000),
            })
            .collect();
        let recall = match width {
            0 => false,
            5 => true,
            _ => candidates
                .iter()
                .take(width)
                .any(|c| c.args == args(target)),
        };
        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = if width == 0 {
            OperationMode::Observe
        } else {
            OperationMode::Transparent
        };
        cfg.engine.allow_oracle_prefetch = width == 5;
        cfg.engine.max_parallel_tools = 4;
        cfg.speculation.transparent_beam = true;
        cfg.prediction.max_candidates = width.clamp(1, 4);
        cfg.telemetry.trace_level = if trace_file.is_some() {
            TraceLevel::Detailed
        } else {
            TraceLevel::Off
        };
        let mut policy: BTreeMap<_, _> = test_policy()
            .iter_tools()
            .map(|(tool, policy)| (tool.clone(), policy.clone()))
            .collect();
        policy.get_mut(&tool).unwrap().max_parallel = 4;
        let engine = SpecflowEngine::new(
            cfg,
            Arc::new(PolicyEngine::new(PolicyEpoch(1), policy).unwrap()),
            Box::new(StaticPredictor {
                candidates,
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);

        let start = std::time::Instant::now();
        if width == 5 {
            assert!(
                engine
                    .oracle_prefetch(
                        turn.session.clone(),
                        turn.turn,
                        tool.clone(),
                        args(target),
                        auth.clone()
                    )
                    .await
                    .unwrap()
            );
        } else if width != 0 {
            engine
                .process_event(
                    Event::TranscriptDelta(TranscriptDelta {
                        turn: turn.clone(),
                        stable_prefix_bytes: 8,
                        text: "forecast".to_owned(),
                        is_final: false,
                        audio_end_sample: 0,
                        observed_at: clock.now_mono(),
                    }),
                    Some(auth.clone()),
                )
                .await;
        }
        let ingest_us = start.elapsed().as_micros();
        tokio::time::sleep(Duration::from_millis(lead_ms)).await;
        let req = ToolCallRequest {
            turn: Some(turn.clone()),
            auth,
            tool,
            args: args(target),
            idempotency_key: None,
            deadline: None,
            speculative: false,
        };
        let agent_start = std::time::Instant::now();
        let result = engine.call(req.clone()).await.unwrap();
        let tool_us = agent_start.elapsed().as_micros();
        assert_eq!(result.payload["location"], target);
        let hit = result.origin != ToolCallOrigin::Upstream;
        assert_eq!(hit, recall);
        let reads = executor.0.load(Ordering::Relaxed);
        assert_eq!(
            reads,
            if width == 5 {
                1
            } else {
                width + usize::from(!recall)
            }
        );
        let mut follow = req;
        follow.turn.as_mut().unwrap().turn += 1;
        follow.args = args("Porto");
        let reused = engine.call(follow).await.unwrap();
        assert_eq!(reused.payload["location"], "Porto");
        println!(
            "beam={width} target={target} lead_ms={lead_ms} recall={recall} origin={:?} reads={reads} tool_us={tool_us} ingest_us={ingest_us} follow={:?}",
            result.origin, reused.origin
        );
        if let Some(path) = trace_file {
            let lines = engine
                .event_trace()
                .unwrap()
                .read(0, 64)
                .events
                .into_iter()
                .map(|e| serde_json::to_string(&e).unwrap())
                .collect::<Vec<_>>()
                .join("\n");
            std::fs::write(path, lines + "\n").unwrap();
        }
    }

    #[tokio::test]
    async fn transparent_beam_joins_exact_fourth_argument_and_retains_reads() {
        beam_trial(4, "Rome", 8, None).await;
    }

    #[tokio::test]
    async fn cancelling_a_speculative_leader_preserves_the_joining_agent_call() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let gate = Arc::new(Notify::new());
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: Some(gate.clone()),
            clock: clock.clone(),
        });
        let turn = TurnRef {
            session: SessionId::new("cancel-follow"),
            turn: 1,
            revision: 1,
        };
        let auth = test_auth("alice", &["weather.read"]);
        let args = CanonicalArgs::from_value(&json!({"location":"Porto"})).unwrap();
        let tool = ToolId::new("weather.forecast");
        let candidate = Candidate {
            turn: turn.clone(),
            tool: tool.clone(),
            args: args.clone(),
            arg_states: BTreeMap::new(),
            p_tool: 0.99,
            p_args_given_tool: 1.0,
            p_stable_given_args: 1.0,
            ready: true,
            predicted_remaining_ms: 500,
            deadline: MonoTime::from_ms(10_000),
        };
        let mut cfg = SpecflowConfig::default();
        cfg.speculation.transparent_beam = true;
        cfg.prediction.max_candidates = 1;
        let engine = Arc::new(
            SpecflowEngine::new(
                cfg,
                test_policy(),
                Box::new(StaticPredictor {
                    candidates: vec![candidate],
                    panic_on_update: false,
                }),
                executor.clone(),
                Arc::new(InMemoryWriteLedger::new()),
                None,
                clock.clone(),
            )
            .unwrap(),
        );
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: turn.clone(),
                    stable_prefix_bytes: 8,
                    text: "forecast".to_owned(),
                    is_final: false,
                    audio_end_sample: 0,
                    observed_at: MonoTime::ZERO,
                }),
                Some(auth.clone()),
            )
            .await;
        let request = ToolCallRequest {
            turn: Some(turn.clone()),
            auth,
            tool,
            args,
            idempotency_key: None,
            deadline: None,
            speculative: false,
        };
        let caller = {
            let engine = engine.clone();
            tokio::spawn(async move { engine.call(request).await })
        };
        tokio::time::timeout(Duration::from_secs(2), async {
            while engine.stats_snapshot().inflight_joins == 0
                || executor.calls.load(Ordering::Relaxed) != 1
            {
                tokio::task::yield_now().await;
            }
            engine
                .process_event(
                    Event::BargeIn(crate::types::BargeIn {
                        session: turn.session,
                        turn: turn.turn,
                        observed_at: MonoTime::from_ms(1),
                    }),
                    None,
                )
                .await;
            while executor.calls.load(Ordering::Relaxed) != 2 {
                tokio::task::yield_now().await;
            }
            gate.notify_one();
            let response = caller.await.unwrap().unwrap();
            assert_eq!(response.origin, ToolCallOrigin::Upstream);
            assert_eq!(response.payload["args"]["location"], "Porto");
        })
        .await
        .expect("agent must finish after speculative cancellation");
    }

    #[tokio::test]
    #[ignore = "release-mode beam experiment"]
    async fn beam_experiment() {
        for round in 0..5 {
            for offset in 0..5 {
                let width = [0, 1, 2, 4, 5][(round + offset) % 5];
                for target in ["Porto", "Paris", "Rome", "Tokyo"] {
                    for lead_ms in [8, 28] {
                        beam_trial(width, target, lead_ms, None).await;
                    }
                }
            }
        }
        if let Some(path) = std::env::var_os("SPECFLOW_BEAM_TRACE") {
            beam_trial(4, "Rome", 8, Some(std::path::Path::new(&path))).await;
        }
    }

    #[test]
    #[ignore = "release-mode predictor beam recall"]
    fn beam_predictor_recall() {
        use crate::predict::{EvalSplit, MicroPredictor, default_eval_dataset};
        let data = default_eval_dataset();
        let clock = ManualClock::from_epoch_ms(1_778_580_000_000);
        let mut auth = test_auth("alice", &[]);
        auth.scopes.extend(
            data.catalog
                .iter()
                .flat_map(|tool| tool.required_scopes.iter().cloned()),
        );
        for width in [1, 2, 4] {
            let config = crate::config::PredictionConfig {
                max_candidates: width,
                ..Default::default()
            };
            let mut predictor = MicroPredictor::new(config, None);
            predictor.on_catalog_changed(&data.catalog);
            let mut counts = [[0; 4]; 2];
            for ex in &data.examples {
                let split = match ex.split {
                    EvalSplit::HeldOutTest => 0,
                    EvalSplit::UnseenTools => 1,
                    _ => continue,
                };
                let Some(tool) = ex.expected_tool.as_ref() else {
                    continue;
                };
                let tool = ToolId::new(tool);
                let canonical = canonicalize_canonical_args(
                    &tool,
                    &CanonicalArgs::from_value(&ex.expected_args).unwrap(),
                    &auth,
                    clock.now_wall(),
                );
                let words: Vec<_> = ex.text.split_whitespace().collect();
                counts[split][0] += 1;
                let session = SessionId::new(&ex.id);
                for (idx, percent) in [50, 75, 100].into_iter().enumerate() {
                    let prefix = words[..(words.len() * percent).div_ceil(100)].join(" ");
                    let delta = TranscriptDelta {
                        turn: TurnRef {
                            session: session.clone(),
                            turn: 1,
                            revision: idx as u64 + 1,
                        },
                        stable_prefix_bytes: prefix.len(),
                        text: prefix,
                        is_final: percent == 100,
                        audio_end_sample: 0,
                        observed_at: MonoTime::from_ms(idx as u64 * 200),
                    };
                    let candidates = predictor.update(&PredictionInput {
                        delta: &delta,
                        auth: &auth,
                        assistant_context: None,
                        catalog_version: 1,
                        now_mono: delta.observed_at,
                        now_wall: clock.now_wall(),
                    });
                    counts[split][idx + 1] += usize::from(
                        candidates
                            .iter()
                            .any(|c| c.ready && c.tool == tool && c.args == canonical),
                    );
                }
                predictor.reset_session(&session);
            }
            println!(
                "predictor beam={width} [total, p50, p75, final] held_out={:?} unseen={:?}",
                counts[0], counts[1]
            );
        }
    }

    #[tokio::test]
    async fn speculative_write_never_dispatches_upstream() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: None,
            clock: Arc::clone(&clock),
        });
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let candidate = Candidate {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            tool: ToolId::new("email.send"),
            args: CanonicalArgs::from_value(&json!({
                "to": "bob@example.com",
                "subject": "Hi",
                "body": "Hello"
            }))
            .unwrap(),
            arg_states: Default::default(),
            p_tool: 0.99,
            p_args_given_tool: 0.99,
            p_stable_given_args: 0.99,
            ready: true,
            predicted_remaining_ms: 800,
            deadline: MonoTime::from_ms(5000),
        };
        let engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            test_policy(),
            Box::new(StaticPredictor {
                candidates: vec![candidate],
                panic_on_update: false,
            }),
            executor.clone(),
            ledger.clone(),
            None,
            clock,
        )
        .unwrap();
        engine.register_tools(vec![email_spec()]);

        let auth = test_auth("alice", &["email.send"]);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: SessionId::new("s1"),
                        turn: 1,
                        revision: 1,
                    },
                    stable_prefix_bytes: 10,
                    text: "send email to bob".to_owned(),
                    is_final: false,
                    audio_end_sample: 1600,
                    observed_at: MonoTime::from_ms(100),
                }),
                Some(auth),
            )
            .await;

        assert_eq!(executor.calls.load(Ordering::SeqCst), 0);
        let unresolved = ledger.list_unresolved().await.unwrap();
        assert_eq!(unresolved.len(), 1);
        assert_eq!(unresolved[0].state, ActionState::Prepared);
    }

    #[tokio::test]
    async fn inject_mode_verifies_evidence_and_rejects_cross_user() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: None,
            clock: Arc::clone(&clock),
        });
        let turn = TurnRef {
            session: SessionId::new("s1"),
            turn: 1,
            revision: 1,
        };
        let candidate = Candidate {
            turn: turn.clone(),
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": "Lisbon"})).unwrap(),
            arg_states: Default::default(),
            p_tool: 0.98,
            p_args_given_tool: 0.98,
            p_stable_given_args: 0.98,
            ready: true,
            predicted_remaining_ms: 800,
            deadline: MonoTime::from_ms(5000),
        };
        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.context.enabled = true;
        cfg.telemetry.trace_level = TraceLevel::Detailed;

        let engine = SpecflowEngine::new(
            cfg,
            test_policy(),
            Box::new(StaticPredictor {
                candidates: vec![candidate],
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);

        let alice = test_auth("alice", &["weather.read"]);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: turn.clone(),
                    stable_prefix_bytes: 16,
                    text: "weather in Lisbon".to_owned(),
                    is_final: false,
                    audio_end_sample: 1600,
                    observed_at: MonoTime::from_ms(100),
                }),
                Some(alice.clone()),
            )
            .await;

        tokio::time::sleep(Duration::from_millis(20)).await;

        let compiled_alice = engine.evidence_for(&turn, &alice, None);
        assert_eq!(compiled_alice.context.evidence.len(), 1);
        assert!(compiled_alice.context.untrusted_boundary);

        let bob = test_auth("bob", &["weather.read"]);
        let compiled_bob = engine.evidence_for(&turn, &bob, None);
        assert!(compiled_bob.context.evidence.is_empty());

        let (context, _, _) = engine
            .before_response_snapshot(&turn.session, turn.turn, turn.revision, None, &alice)
            .await;
        assert!(context.is_some());
        let res = engine
            .call(ToolCallRequest {
                turn: Some(turn.clone()),
                auth: alice,
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Lisbon"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(res.origin, ToolCallOrigin::CacheHit);
        let page = serde_json::to_value(engine.event_trace().unwrap().read(0, 64)).unwrap();
        let events = page["events"].as_array().unwrap();
        let dispatch = events.iter().find(|e| e["kind"] == "dispatch").unwrap();
        let hypothesis = events.iter().find(|e| e["kind"] == "hypothesis").unwrap();
        let context = events
            .iter()
            .find(|e| e["kind"] == "context_evidence")
            .unwrap();
        let agent_key = events
            .iter()
            .find(|e| e["kind"] == "agent_cache_key")
            .unwrap();
        let agent_finish = events
            .iter()
            .find(|e| e["kind"] == "agent_call_finished")
            .unwrap();
        assert_eq!(dispatch["hypothesis"], hypothesis["hypothesis"]);
        assert_eq!(dispatch["execution"], context["execution"]);
        assert_eq!(dispatch["cache_key"], agent_key["cache_key"]);
        assert_eq!(agent_finish["origin"], "cache_hit");
        let body = page.to_string();
        assert!(!body.contains("Lisbon"));
        assert!(!body.contains("alice"));
    }

    #[tokio::test]
    async fn fail_open_speculation_and_fail_closed_auth() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: None,
            clock: Arc::clone(&clock),
        });
        let engine = SpecflowEngine::with_ingest_capacity(
            SpecflowConfig::default(),
            test_policy(),
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: true,
            }),
            executor,
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
            1,
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);

        let delta = Event::TranscriptDelta(TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            stable_prefix_bytes: 5,
            text: "weather".to_owned(),
            is_final: false,
            audio_end_sample: 160,
            observed_at: MonoTime::from_ms(10),
        });
        assert_eq!(engine.try_ingest(delta.clone()), IngestOutcome::Enqueued);
        assert_eq!(engine.try_ingest(delta.clone()), IngestOutcome::DroppedFull);

        let alice = test_auth("alice", &["weather.read"]);
        engine.process_event(delta, Some(alice.clone())).await;

        let ok = engine
            .call(ToolCallRequest {
                turn: None,
                auth: alice,
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await;
        assert!(ok.is_ok());

        let unauth = engine
            .call(ToolCallRequest {
                turn: None,
                auth: test_auth("", &["weather.read"]),
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await;
        assert!(matches!(unauth, Err(SpecflowError::Unauthorized(_))));
    }

    struct DropNotify {
        dropped: Arc<AtomicUsize>,
        notify: Arc<Notify>,
    }

    impl Drop for DropNotify {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
            self.notify.notify_waiters();
        }
    }

    struct CancellableExecutor {
        started: Arc<Notify>,
        gate: Arc<Notify>,
        dropped: Arc<AtomicUsize>,
        dropped_notify: Arc<Notify>,
        clock: Arc<ManualClock>,
        block_location: Option<String>,
    }

    impl ToolExecutor for CancellableExecutor {
        fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
            let started = Arc::clone(&self.started);
            let gate = Arc::clone(&self.gate);
            let dropped = Arc::clone(&self.dropped);
            let dropped_notify = Arc::clone(&self.dropped_notify);
            let now_mono = self.clock.now_mono();
            let now_wall = self.clock.now_wall();
            let should_block = match &self.block_location {
                Some(loc) => {
                    req.args
                        .to_value()
                        .ok()
                        .and_then(|v| v.get("location").and_then(Value::as_str).map(str::to_owned))
                        .as_deref()
                        == Some(loc.as_str())
                }
                None => true,
            };
            Box::pin(async move {
                if should_block {
                    let _guard = DropNotify {
                        dropped,
                        notify: dropped_notify,
                    };
                    started.notify_waiters();
                    gate.notified().await;
                    std::mem::forget(_guard);
                }
                Ok(ToolCallResponse {
                    tool: req.tool,
                    schema_version: SchemaVersion::new("1"),
                    source_version: SourceVersion::new("v1"),
                    payload: json!({"args": req.args.to_value().unwrap()}),
                    is_error: false,
                    observed_at: now_wall,
                    observed_mono: now_mono,
                    origin: ToolCallOrigin::Upstream,
                })
            })
        }

        fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn health(&self) -> BoxFuture<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    struct DynamicLocationPredictor;

    impl Predictor for DynamicLocationPredictor {
        fn update(&mut self, input: &PredictionInput<'_>) -> Vec<Candidate> {
            let location = if input.delta.text.contains("Lisbon") {
                "Lisbon"
            } else if input.delta.text.contains("Porto") {
                "Porto"
            } else {
                return Vec::new();
            };
            vec![Candidate {
                turn: input.delta.turn.clone(),
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": location})).unwrap(),
                arg_states: Default::default(),
                p_tool: 0.98,
                p_args_given_tool: 0.98,
                p_stable_given_args: 0.98,
                ready: true,
                predicted_remaining_ms: 800,
                deadline: input.now_mono.saturating_add_ms(5_000),
            }]
        }

        fn on_catalog_changed(&mut self, _catalog: &[ToolSpec]) {}

        fn reset_session(&mut self, _session: &SessionId) {}
    }

    #[tokio::test]
    async fn barge_in_cancels_inflight_speculative_future_via_cancel_handle() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let started = Arc::new(Notify::new());
        let gate = Arc::new(Notify::new());
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_notify = Arc::new(Notify::new());
        let executor = Arc::new(CancellableExecutor {
            started: Arc::clone(&started),
            gate: Arc::clone(&gate),
            dropped: Arc::clone(&dropped),
            dropped_notify: Arc::clone(&dropped_notify),
            clock: Arc::clone(&clock),
            block_location: None,
        });

        let engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            test_policy(),
            Box::new(DynamicLocationPredictor),
            executor,
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);

        let alice = test_auth("alice", &["weather.read"]);
        let session = SessionId::new("sess-barge");
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: session.clone(),
                        turn: 1,
                        revision: 1,
                    },
                    stable_prefix_bytes: 16,
                    text: "weather in Porto".to_owned(),
                    is_final: false,
                    audio_end_sample: 1600,
                    observed_at: clock.now_mono(),
                }),
                Some(alice),
            )
            .await;

        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .expect("speculative executor call should start");
        assert_eq!(dropped.load(Ordering::SeqCst), 0);

        engine
            .process_event(
                Event::BargeIn(crate::types::BargeIn {
                    session,
                    turn: 1,
                    observed_at: clock.now_mono().saturating_add_ms(50),
                }),
                None,
            )
            .await;

        tokio::time::timeout(Duration::from_secs(1), dropped_notify.notified())
            .await
            .expect("in-flight speculative future should be cancelled and dropped on barge-in");
        assert_eq!(dropped.load(Ordering::SeqCst), 1);

        tokio::time::sleep(Duration::from_millis(20)).await;
        let stats = engine.stats_snapshot();
        assert_eq!(stats.speculative_dispatches, 1);
        assert_eq!(stats.speculative_cancelled, 1);
        assert_eq!(stats.scheduler_in_flight, 0);
    }

    #[tokio::test]
    async fn revision_rewind_cancels_obsolete_inflight_speculative_future() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let started = Arc::new(Notify::new());
        let gate = Arc::new(Notify::new());
        let dropped = Arc::new(AtomicUsize::new(0));
        let dropped_notify = Arc::new(Notify::new());
        let executor = Arc::new(CancellableExecutor {
            started: Arc::clone(&started),
            gate: Arc::clone(&gate),
            dropped: Arc::clone(&dropped),
            dropped_notify: Arc::clone(&dropped_notify),
            clock: Arc::clone(&clock),
            block_location: Some("Porto".to_owned()),
        });

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.context.enabled = true;
        let engine = SpecflowEngine::new(
            cfg,
            test_policy(),
            Box::new(DynamicLocationPredictor),
            executor,
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);

        let alice = test_auth("alice", &["weather.read"]);
        let session = SessionId::new("sess-rewind");
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: session.clone(),
                        turn: 1,
                        revision: 1,
                    },
                    stable_prefix_bytes: 16,
                    text: "weather in Porto".to_owned(),
                    is_final: false,
                    audio_end_sample: 1600,
                    observed_at: clock.now_mono(),
                }),
                Some(alice.clone()),
            )
            .await;

        tokio::time::timeout(Duration::from_secs(1), started.notified())
            .await
            .expect("Porto speculative future should start");

        clock.advance_ms(150);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: session.clone(),
                        turn: 1,
                        revision: 2,
                    },
                    stable_prefix_bytes: 11,
                    text: "weather in Lisbon".to_owned(),
                    is_final: true,
                    audio_end_sample: 3200,
                    observed_at: clock.now_mono(),
                }),
                Some(alice.clone()),
            )
            .await;

        tokio::time::timeout(Duration::from_secs(1), dropped_notify.notified())
            .await
            .expect("superseded Porto future should be cancelled on rewind");
        assert_eq!(dropped.load(Ordering::SeqCst), 1);

        tokio::time::sleep(Duration::from_millis(20)).await;
        let (ctx, _, _) = engine
            .before_response_snapshot(&session, 1, 2, None, &alice)
            .await;
        let ctx = ctx.expect("Lisbon context should be compiled");
        assert_eq!(ctx.evidence.len(), 1);
        assert_eq!(ctx.evidence[0].data["args"]["location"], "Lisbon");
        let stats = engine.stats_snapshot();
        assert_eq!(stats.speculative_cancelled, 1);
        assert_eq!(stats.speculative_completed, 1);
    }

    #[tokio::test]
    async fn snapshot_without_wait_returns_before_active_read_finishes() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let gate = Arc::new(Notify::new());
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: Some(gate.clone()),
            clock: clock.clone(),
        });
        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.engine.allow_oracle_prefetch = true;
        cfg.context.enabled = true;
        cfg.context.wait_for_evidence = false;
        let engine = SpecflowEngine::new(
            cfg,
            test_policy(),
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
        )
        .unwrap();
        engine.register_tools(vec![weather_spec()]);
        let session = SessionId::new("nonblocking-snapshot");
        let auth = test_auth("alice", &["weather.read"]);
        assert!(
            engine
                .oracle_prefetch(
                    session.clone(),
                    1,
                    ToolId::new("weather.forecast"),
                    CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                    auth.clone(),
                )
                .await
                .unwrap()
        );

        let result = tokio::time::timeout(
            Duration::from_millis(30),
            engine.before_response_snapshot(&session, 1, 1, None, &auth),
        )
        .await
        .unwrap();
        assert!(result.0.is_none());

        gate.notify_one();
        tokio::time::timeout(Duration::from_secs(1), async {
            while engine.stats_snapshot().speculative_completed == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let (context, _, _) = engine
            .before_response_snapshot(&session, 1, 1, None, &auth)
            .await;
        assert_eq!(context.unwrap().evidence.len(), 1);
        engine
            .process_event(
                Event::ResourceChanged(crate::types::ResourceChanged {
                    upstream: UpstreamId::new("mock"),
                    source_id: "weather".to_owned(),
                    source_version: SourceVersion::new("v2"),
                    observed_at: MonoTime::ZERO,
                }),
                None,
            )
            .await;
        assert!(
            engine
                .before_response_snapshot(&session, 1, 1, None, &auth)
                .await
                .0
                .is_none()
        );
    }

    #[tokio::test]
    async fn before_response_snapshot_reset_session_stats_and_oracle_prefetch() {
        let mut bad_cfg = SpecflowConfig::default();
        bad_cfg.engine.mode = OperationMode::Observe;
        bad_cfg.engine.allow_oracle_prefetch = true;
        assert!(bad_cfg.validate().is_err());

        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: None,
            clock: Arc::clone(&clock),
        });
        let alice = test_auth("alice", &["weather.read", "email.send"]);
        let session = SessionId::new("sess-oracle");

        let default_engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            test_policy(),
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();
        default_engine.register_tools(vec![weather_spec(), email_spec()]);

        let denied = default_engine
            .oracle_prefetch(
                session.clone(),
                1,
                ToolId::new("weather.forecast"),
                CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                alice.clone(),
            )
            .await;
        assert!(matches!(denied, Err(SpecflowError::Unauthorized(_))));

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.engine.allow_oracle_prefetch = true;
        cfg.context.enabled = true;
        let engine = SpecflowEngine::new(
            cfg,
            test_policy(),
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
        )
        .unwrap();
        engine.register_tools(vec![weather_spec(), email_spec()]);

        let write_denied = engine
            .oracle_prefetch(
                session.clone(),
                1,
                ToolId::new("email.send"),
                CanonicalArgs::from_value(&json!({
                    "to": "bob@example.com",
                    "subject": "Hi",
                    "body": "Test"
                }))
                .unwrap(),
                alice.clone(),
            )
            .await;
        assert!(matches!(write_denied, Err(SpecflowError::Unauthorized(_))));

        let dispatched = engine
            .oracle_prefetch(
                session.clone(),
                1,
                ToolId::new("weather.forecast"),
                CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                alice.clone(),
            )
            .await
            .expect("oracle prefetch read");
        assert!(dispatched);

        tokio::time::sleep(Duration::from_millis(20)).await;

        let (ctx, actions, trace) = engine
            .before_response_snapshot(&session, 1, 2, None, &alice)
            .await;
        let ctx = ctx.expect("compiled context from oracle prefetch");
        assert!(ctx.complete);
        assert_eq!(ctx.evidence.len(), 1);
        assert_eq!(ctx.evidence[0].data["args"]["location"], "Porto");
        assert!(actions.is_empty());
        assert!(trace.is_some());

        let stats = engine.stats_snapshot();
        assert_eq!(stats.active_sessions, 1);
        assert_eq!(stats.oracle_dispatches, 1);
        assert_eq!(stats.speculative_completed, 1);

        engine.reset_session(&session);
        assert_eq!(engine.stats_snapshot().active_sessions, 0);
        assert!(engine.session_trace(&session).is_none());
    }

    #[tokio::test]
    async fn write_intent_suppresses_runner_up_read_injection_and_fast_path() {
        let clock = Arc::new(ManualClock::new(
            MonoTime::from_ms(1_000),
            chrono::Utc::now(),
        ));
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: None,
            clock: clock.clone(),
        });
        let session = SessionId::new("s-write-guard");
        let alice = test_auth("u-alice", &["weather.read", "email.send"]);
        let turn = TurnRef {
            session: session.clone(),
            turn: 1,
            revision: 1,
        };

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.context.enabled = true;
        let engine = SpecflowEngine::new(
            cfg,
            test_policy(),
            Box::new(StaticPredictor {
                candidates: vec![
                    Candidate {
                        turn: turn.clone(),
                        tool: ToolId::new("email.send"),
                        args: CanonicalArgs::from_value(&json!({
                            "to": "bob@example.com",
                            "subject": "Hi",
                            "body": "Test"
                        }))
                        .unwrap(),
                        arg_states: BTreeMap::new(),
                        p_tool: 0.90,
                        p_args_given_tool: 0.90,
                        p_stable_given_args: 0.95,
                        ready: true,
                        predicted_remaining_ms: 0,
                        deadline: MonoTime::from_ms(10_000),
                    },
                    Candidate {
                        turn,
                        tool: ToolId::new("weather.forecast"),
                        args: CanonicalArgs::from_value(&json!({"location": "Porto"})).unwrap(),
                        arg_states: BTreeMap::new(),
                        p_tool: 0.80,
                        p_args_given_tool: 0.80,
                        p_stable_given_args: 0.95,
                        ready: true,
                        predicted_remaining_ms: 0,
                        deadline: MonoTime::from_ms(10_000),
                    },
                ],
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
        )
        .unwrap();
        engine.register_tools(vec![weather_spec(), email_spec()]);

        let (ctx, _actions, _trace) = engine
            .before_response_snapshot(
                &session,
                1,
                1,
                Some("Send an email to bob@example.com about Porto."),
                &alice,
            )
            .await;
        assert!(ctx.is_none());
    }

    #[tokio::test]
    async fn before_response_preserves_distinct_tools_and_returns_partial_evidence() {
        let clock = Arc::new(ManualClock::new(
            MonoTime::from_ms(1_000),
            chrono::Utc::now(),
        ));
        let gate = Arc::new(Notify::new());
        let executor = Arc::new(MockExecutor {
            calls: AtomicUsize::new(0),
            gate: Some(Arc::clone(&gate)),
            clock: Arc::clone(&clock),
        });
        let alice = test_auth("alice", &["weather.read", "calendar.read"]);
        let session = SessionId::from("partial-evidence-test");
        let turn = TurnRef {
            session: session.clone(),
            turn: 1,
            revision: 1,
        };

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.prediction.max_candidates = 4;
        cfg.prediction.min_joint_confidence = 0.5;
        cfg.speculation.max_calls_per_turn = 2;
        cfg.context.enabled = true;
        cfg.context.wait_for_evidence = false;

        let mut tools = BTreeMap::new();
        for (name, scope) in [
            ("weather.forecast", "weather.read"),
            ("calendar.list_events", "calendar.read"),
        ] {
            tools.insert(
                ToolId::new(name),
                ToolPolicy {
                    effect: EffectClass::Read,
                    speculate: true,
                    cache: true,
                    context_injection: true,
                    max_ttl_ms: 60_000,
                    max_parallel: 2,
                    max_result_bytes: 32_768,
                    requires: BTreeSet::from([scope.to_owned()]),
                    ..ToolPolicy::unknown_default()
                },
            );
        }
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), tools).unwrap());

        let engine = SpecflowEngine::new(
            cfg,
            policy,
            Box::new(StaticPredictor {
                candidates: vec![
                    Candidate {
                        turn: turn.clone(),
                        tool: ToolId::new("weather.forecast"),
                        args: CanonicalArgs::from_value(&json!({"location": "Berlin"})).unwrap(),
                        arg_states: BTreeMap::new(),
                        p_tool: 0.9,
                        p_args_given_tool: 0.9,
                        p_stable_given_args: 0.95,
                        ready: true,
                        predicted_remaining_ms: 0,
                        deadline: MonoTime::from_ms(10_000),
                    },
                    Candidate {
                        turn: turn.clone(),
                        tool: ToolId::new("calendar.list_events"),
                        args: CanonicalArgs::from_value(&json!({"date": "today"})).unwrap(),
                        arg_states: BTreeMap::new(),
                        p_tool: 0.9,
                        p_args_given_tool: 0.9,
                        p_stable_given_args: 0.95,
                        ready: true,
                        predicted_remaining_ms: 0,
                        deadline: MonoTime::from_ms(10_000),
                    },
                ],
                panic_on_update: false,
            }),
            executor.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock,
        )
        .unwrap();

        let cal_spec = ToolSpec {
            id: ToolId::new("calendar.list_events"),
            upstream: UpstreamId::new("mock"),
            name: "calendar.list_events".to_owned(),
            description: "List calendar events".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({"type": "object", "properties": {"date": {"type": "string"}}}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["calendar.read".to_owned()]),
        };
        engine.register_tools(vec![weather_spec(), cal_spec]);

        engine
            .handle_transcript_delta(
                TranscriptDelta {
                    turn,
                    stable_prefix_bytes: 35,
                    text: "What is the weather in Berlin today".to_owned(),
                    is_final: false,
                    audio_end_sample: 0,
                    observed_at: MonoTime::ZERO,
                },
                Some(alice.clone()),
            )
            .await;

        // Wait until both speculative calls are parked on `gate`, then release only one.
        for _ in 0..50 {
            if executor.calls.load(Ordering::SeqCst) >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        gate.notify_one();
        tokio::time::sleep(Duration::from_millis(20)).await;

        let (ctx_partial, _, _) = engine
            .before_response_snapshot(
                &session,
                1,
                2,
                Some("What is the weather in Berlin today and what is on my calendar today?"),
                &alice,
            )
            .await;
        let ctx_partial = ctx_partial.expect("partial verified evidence should be returned");
        assert!(
            !ctx_partial.complete,
            "must not mark complete when calendar.list_events is missing"
        );
        assert_eq!(ctx_partial.evidence.len(), 1);
        assert_eq!(
            ctx_partial.evidence[0].source,
            ToolId::new("weather.forecast")
        );

        // Release the second read and re-check completeness.
        gate.notify_waiters();
        tokio::time::sleep(Duration::from_millis(20)).await;
        let (ctx_full, _, _) = engine
            .before_response_snapshot(
                &session,
                1,
                3,
                Some("What is the weather in Berlin today and what is on my calendar today?"),
                &alice,
            )
            .await;
        let ctx_full = ctx_full.expect("complete verified evidence should be returned");
        assert!(ctx_full.complete);
        assert_eq!(ctx_full.evidence.len(), 2);
    }

    #[tokio::test]
    async fn m11_parallel_arg_hypotheses_fanout_cost_tiers_and_external_hints() {
        use crate::policy::{CostTier, DependentRead};
        use crate::types::ExternalCandidateHint;

        let clock = Arc::new(ManualClock::new(
            MonoTime::from_ms(1_000),
            chrono::DateTime::from_timestamp(1_764_842_400, 0).unwrap(),
        ));
        let mut policies = BTreeMap::new();
        policies.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                max_ttl_ms: 30_000,
                max_parallel: 4,
                cost_tier: Some(CostTier::Local),
                requires: BTreeSet::from(["weather.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("contacts.search"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                max_ttl_ms: 30_000,
                max_parallel: 2,
                cost_tier: Some(CostTier::Local),
                requires: BTreeSet::from(["contacts.read".to_owned()]),
                dependent_reads: vec![DependentRead {
                    tool: ToolId::new("contacts.get"),
                    collection_pointer: "/matches".to_owned(),
                    value_pointer: "/contact_id".to_owned(),
                    argument: "contact_id".to_owned(),
                    max_fanout: 2,
                }],
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("contacts.get"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                max_ttl_ms: 30_000,
                max_parallel: 2,
                cost_tier: Some(CostTier::Local),
                requires: BTreeSet::from(["contacts.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("email.send"),
            ToolPolicy {
                effect: EffectClass::Write,
                speculate: false,
                cache: false,
                prepare_locally: true,
                requires: BTreeSet::from(["email.send".to_owned()]),
                write_prerequisites: vec![ToolId::new("contacts.search")],
                ..ToolPolicy::unknown_default()
            },
        );

        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), policies).unwrap());
        let mut cfg = crate::config::SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Transparent;
        cfg.prediction.max_candidates = 6;
        cfg.prediction.min_joint_confidence = 0.45;
        cfg.speculation.transparent_beam = true;
        cfg.speculation.max_calls_per_turn = 8;
        cfg.speculation.max_cost_units_per_turn = Some(4.0);

        let calls = Arc::new(std::sync::Mutex::new(Vec::<(String, Value)>::new()));
        struct RecordingExecutor {
            calls: Arc<std::sync::Mutex<Vec<(String, Value)>>>,
        }
        impl ToolExecutor for RecordingExecutor {
            fn list_tools(&self) -> crate::traits::BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }

            fn call(
                &self,
                req: ToolCallRequest,
            ) -> crate::traits::BoxFuture<'_, Result<ToolCallResponse>> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    let args_val = req.args.to_value().unwrap_or(Value::Null);
                    calls
                        .lock()
                        .unwrap()
                        .push((req.tool.as_str().to_owned(), args_val.clone()));
                    let payload = if req.tool.as_str() == "contacts.search" {
                        json!({
                            "matches": [
                                {"contact_id": "c-1", "name": "Alex Chen"},
                                {"contact_id": "c-2", "name": "Alex Rivera"}
                            ]
                        })
                    } else {
                        json!({"ok": true, "args": args_val})
                    };
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("v1"),
                        source_version: SourceVersion::new("1"),
                        payload,
                        is_error: false,
                        observed_mono: MonoTime::from_ms(1_010),
                        observed_at: chrono::DateTime::from_timestamp(1_764_842_400, 0).unwrap(),
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }

            fn cancel_hint(
                &self,
                _turn: &TurnRef,
                _tool: &ToolId,
            ) -> crate::traits::BoxFuture<'_, ()> {
                Box::pin(async {})
            }

            fn health(&self) -> crate::traits::BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let executor = Arc::new(RecordingExecutor {
            calls: Arc::clone(&calls),
        });
        let engine = SpecflowEngine::new(
            cfg,
            policy,
            Box::new(crate::predict::MicroPredictor::new(
                crate::config::PredictionConfig {
                    max_candidates: 6,
                    min_joint_confidence: 0.45,
                    parallel_arg_hypotheses: true,
                    ..Default::default()
                },
                None,
            )),
            executor,
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();

        let contacts_search_spec = ToolSpec {
            id: ToolId::new("contacts.search"),
            upstream: UpstreamId::new("mock"),
            name: "contacts.search".to_owned(),
            description: "Search contacts".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({"type": "object", "properties": {"query": {"type": "string"}}}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
        };
        let contacts_get_spec = ToolSpec {
            id: ToolId::new("contacts.get"),
            upstream: UpstreamId::new("mock"),
            name: "contacts.get".to_owned(),
            description: "Get contact".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({"type": "object", "properties": {"contact_id": {"type": "string"}}, "required": ["contact_id"]}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
        };
        engine.register_tools(vec![
            weather_spec(),
            contacts_search_spec,
            contacts_get_spec,
            email_spec(),
        ]);

        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["weather.read".to_owned(), "contacts.read".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };

        // 1. ExternalCandidateHint: read-only weather accepted, unauthorized email.send rejected
        engine
            .process_event(
                Event::ExternalCandidateHint(ExternalCandidateHint {
                    turn: TurnRef {
                        session: SessionId::new("s-m11"),
                        turn: 1,
                        revision: 1,
                    },
                    tool: ToolId::new("weather.forecast"),
                    args: CanonicalArgs::from_value(&json!({"location": "Tokyo"})).unwrap(),
                    confidence_milli: 900,
                    source: "audio_probe".to_owned(),
                    observed_at: MonoTime::from_ms(1_000),
                }),
                Some(auth.clone()),
            )
            .await;
        engine
            .process_event(
                Event::ExternalCandidateHint(ExternalCandidateHint {
                    turn: TurnRef {
                        session: SessionId::new("s-m11"),
                        turn: 1,
                        revision: 2,
                    },
                    tool: ToolId::new("email.send"),
                    args: CanonicalArgs::from_value(
                        &json!({"to": "a@b.com", "subject": "hi", "body": "x"}),
                    )
                    .unwrap(),
                    confidence_milli: 990,
                    source: "audio_probe".to_owned(),
                    observed_at: MonoTime::from_ms(1_005),
                }),
                Some(auth.clone()),
            )
            .await;

        // 2. Fan-out dependent read (max_fanout = 2) on contacts.search -> contacts.get x2
        engine
            .process_event(
                Event::ExternalCandidateHint(ExternalCandidateHint {
                    turn: TurnRef {
                        session: SessionId::new("s-m11"),
                        turn: 2,
                        revision: 1,
                    },
                    tool: ToolId::new("contacts.search"),
                    args: CanonicalArgs::from_value(&json!({"query": "Alex"})).unwrap(),
                    confidence_milli: 920,
                    source: "audio_probe".to_owned(),
                    observed_at: MonoTime::from_ms(1_020),
                }),
                Some(auth),
            )
            .await;

        tokio::time::sleep(Duration::from_millis(80)).await;
        let recorded = calls.lock().unwrap().clone();
        assert!(recorded.iter().any(|(t, _)| t == "weather.forecast"));
        assert!(!recorded.iter().any(|(t, _)| t == "email.send"));
        let get_calls: Vec<_> = recorded
            .iter()
            .filter(|(t, _)| t == "contacts.get")
            .collect();
        assert_eq!(
            get_calls.len(),
            2,
            "expected fan-out of 2 contacts.get calls, got {recorded:?}"
        );
    }

    #[tokio::test]
    async fn m12_fusion_assistant_stream_write_prereqs_and_policy_profiles() {
        use crate::config::SpeculationPolicyProfile;
        use crate::scheduler::SchedulerConfig;
        use crate::types::{AssistantDelta, ExternalCandidateHint};

        // 1. reference_date config validation
        let mut bad_cfg = crate::config::SpecflowConfig::default();
        bad_cfg.engine.reference_date = Some("not-a-date".to_owned());
        assert!(bad_cfg.validate().is_err());

        // 2. Policy profiles & adaptive scaling
        let mut s_cfg = SchedulerConfig::default();
        s_cfg.apply_profile(SpeculationPolicyProfile::Conservative);
        assert_eq!(s_cfg.max_calls_per_turn, 2);
        s_cfg.apply_profile(SpeculationPolicyProfile::Adaptive);
        let mut sched = UtilityScheduler::new(s_cfg);
        for _ in 0..10 {
            sched.record_cache_outcome(true);
        }
        assert!(sched.effective_limits().0 >= 10);
        for _ in 0..20 {
            sched.record_cache_outcome(false);
        }
        assert!(sched.effective_limits().0 <= 6);

        // 3. Engine with AssistantDelta streaming prefetch, dedup, write_prerequisites, and trace
        let mut policies = BTreeMap::new();
        policies.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: EffectClass::Pure,
                speculate: true,
                cache: true,
                max_ttl_ms: 60_000,
                requires: BTreeSet::from(["weather.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("contacts.search"),
            ToolPolicy {
                effect: EffectClass::Pure,
                speculate: true,
                cache: true,
                max_ttl_ms: 60_000,
                requires: BTreeSet::from(["contacts.read".to_owned()]),
                dependent_reads: vec![crate::policy::DependentRead {
                    tool: ToolId::new("contacts.get"),
                    collection_pointer: "/items".to_owned(),
                    value_pointer: "/id".to_owned(),
                    argument: "contact_id".to_owned(),
                    max_fanout: 1,
                }],
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("contacts.get"),
            ToolPolicy {
                effect: EffectClass::Pure,
                speculate: true,
                cache: true,
                max_ttl_ms: 60_000,
                requires: BTreeSet::from(["contacts.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        policies.insert(
            ToolId::new("email.send"),
            ToolPolicy {
                effect: EffectClass::Write,
                speculate: false,
                cache: false,
                prepare_locally: true,
                requires: BTreeSet::from(["email.send".to_owned()]),
                write_prerequisites: vec![ToolId::new("contacts.search")],
                ..ToolPolicy::unknown_default()
            },
        );

        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), policies).unwrap());
        let mut cfg = crate::config::SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Transparent;
        cfg.engine.reference_date = Some("2026-05-12".to_owned());
        cfg.speculation.transparent_beam = true;
        cfg.speculation.dependent_prediction = DependentPrediction::Continuous;
        cfg.speculation.policy_profile = Some(SpeculationPolicyProfile::Aggressive);
        cfg.telemetry.trace_level = crate::telemetry::TraceLevel::Detailed;

        let calls: Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            Arc::new(std::sync::Mutex::new(Vec::new()));
        struct M12Exec {
            calls: Arc<std::sync::Mutex<Vec<(String, Value)>>>,
        }
        impl ToolExecutor for M12Exec {
            fn list_tools(&self) -> crate::traits::BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(
                &self,
                req: ToolCallRequest,
            ) -> crate::traits::BoxFuture<'_, Result<ToolCallResponse>> {
                let calls = Arc::clone(&self.calls);
                Box::pin(async move {
                    calls
                        .lock()
                        .unwrap()
                        .push((req.tool.as_str().to_owned(), req.args.to_value().unwrap()));
                    let payload = if req.tool.as_str() == "contacts.search" {
                        json!({"items": [{"id": "cnt-david"}]})
                    } else {
                        json!({"ok": true, "tool": req.tool.as_str()})
                    };
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new("v1"),
                        payload,
                        is_error: false,
                        origin: ToolCallOrigin::Upstream,
                        observed_mono: MonoTime::from_ms(10),
                        observed_at: chrono::DateTime::from_timestamp(1_764_842_400, 0).unwrap(),
                    })
                })
            }
            fn cancel_hint(
                &self,
                _turn: &TurnRef,
                _tool: &ToolId,
            ) -> crate::traits::BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> crate::traits::BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let engine = SpecflowEngine::new(
            cfg.clone(),
            policy,
            Box::new(crate::predict::MicroPredictor::new(
                cfg.prediction.clone(),
                None,
            )),
            Arc::new(M12Exec {
                calls: Arc::clone(&calls),
            }),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            Arc::new(crate::clock::SystemClock::new()),
        )
        .unwrap();
        let catalog = vec![
            ToolSpec {
                id: ToolId::new("weather.forecast"),
                upstream: UpstreamId::new("mock"),
                name: "weather.forecast".to_owned(),
                description: "weather".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"location":{"type":"string"}},"required":["location"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["weather.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("contacts.search"),
                upstream: UpstreamId::new("mock"),
                name: "contacts.search".to_owned(),
                description: "contacts search".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"query":{"type":"string"}}}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("contacts.get"),
                upstream: UpstreamId::new("mock"),
                name: "contacts.get".to_owned(),
                description: "contacts get".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"contact_id":{"type":"string"}},"required":["contact_id"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("email.send"),
                upstream: UpstreamId::new("mock"),
                name: "email.send".to_owned(),
                description: "send email".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"to":{"type":"string"}},"required":["to"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["email.send".to_owned()]),
            },
        ];
        engine.register_tools(catalog);
        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from([
                "weather.read".to_owned(),
                "contacts.read".to_owned(),
                "email.send".to_owned(),
            ]),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
            policy_epoch: PolicyEpoch(1),
        };
        let turn1 = TurnRef {
            session: SessionId::new("s-m12"),
            turn: 1,
            revision: 1,
        };
        engine
            .process_event(
                Event::AssistantDelta(AssistantDelta {
                    turn: turn1.clone(),
                    text: r#"Calling {"name":"weather.forecast","arguments":{"location":"Tokyo"}}"#
                        .to_owned(),
                    is_final: false,
                    observed_at: MonoTime::from_ms(1),
                }),
                Some(auth.clone()),
            )
            .await;
        engine
            .process_event(
                Event::ExternalCandidateHint(ExternalCandidateHint {
                    turn: turn1.clone(),
                    tool: ToolId::new("weather.forecast"),
                    args: CanonicalArgs::from_value(&json!({"location": "Tokyo"})).unwrap(),
                    confidence_milli: 900,
                    source: "lfm3".to_owned(),
                    observed_at: MonoTime::from_ms(2),
                }),
                Some(auth.clone()),
            )
            .await;
        engine
            .process_event(
                Event::ExternalCandidateHint(ExternalCandidateHint {
                    turn: turn1.clone(),
                    tool: ToolId::new("email.send"),
                    args: CanonicalArgs::from_value(&json!({"to": "david@acme.example"})).unwrap(),
                    confidence_milli: 900,
                    source: "lfm3".to_owned(),
                    observed_at: MonoTime::from_ms(3),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(80)).await;

        let fg_weather = engine
            .call(ToolCallRequest {
                turn: Some(turn1),
                auth,
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Tokyo"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_ne!(fg_weather.origin, ToolCallOrigin::Upstream);

        let recorded = calls.lock().unwrap().clone();
        assert_eq!(
            recorded
                .iter()
                .filter(|(t, _)| t == "weather.forecast")
                .count(),
            1
        );
        assert!(!recorded.iter().any(|(t, _)| t == "email.send"));
        assert!(recorded.iter().any(|(t, _)| t == "contacts.search"));
        assert!(recorded.iter().any(|(t, _)| t == "contacts.get"));
    }

    #[tokio::test]
    async fn execution_integrity_rejects_uncontracted_equivalence_and_preserves_isolation() {
        let mut pol_map = BTreeMap::new();
        for (name, scope) in [
            ("weather.forecast", "weather.read"),
            ("travel.search_flights", "travel.read"),
            ("calendar.list_events", "calendar.read"),
            ("calc.convert_units", "calc.read"),
            ("calc.evaluate", "calc.read"),
        ] {
            pol_map.insert(
                ToolId::new(name),
                ToolPolicy {
                    effect: crate::policy::EffectClass::Read,
                    speculate: true,
                    cache: true,
                    max_ttl_ms: 60_000,
                    max_parallel: 2,
                    max_result_bytes: 32_768,
                    requires: BTreeSet::from([scope.to_owned()]),
                    ..ToolPolicy::unknown_default()
                },
            );
        }
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), pol_map).unwrap());
        let recorded = Arc::new(Mutex::new(Vec::<(String, Value)>::new()));
        let rec_clone = Arc::clone(&recorded);

        struct EchoExecutor(Arc<Mutex<Vec<(String, Value)>>>);
        impl ToolExecutor for EchoExecutor {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                let rec = Arc::clone(&self.0);
                Box::pin(async move {
                    let val = req.args.to_value().unwrap_or(Value::Null);
                    rec.lock()
                        .unwrap()
                        .push((req.tool.as_str().to_owned(), val.clone()));
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        payload: val,
                        is_error: false,
                        origin: ToolCallOrigin::Upstream,
                        source_version: SourceVersion::new("v1"),
                        observed_mono: MonoTime::from_ms(100),
                        observed_at: chrono::DateTime::parse_from_rfc3339("2026-05-12T10:00:00Z")
                            .unwrap()
                            .with_timezone(&chrono::Utc),
                    })
                })
            }
            fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Transparent;
        cfg.engine.reference_date = Some("2026-05-12".to_owned());
        let engine = SpecflowEngine::new(
            cfg.clone(),
            policy,
            Box::new(crate::predict::MicroPredictor::new(
                cfg.prediction.clone(),
                None,
            )),
            Arc::new(EchoExecutor(rec_clone)),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            Arc::new(ManualClock::new(
                MonoTime::from_ms(100),
                chrono::DateTime::parse_from_rfc3339("2026-05-12T10:00:00Z")
                    .unwrap()
                    .with_timezone(&chrono::Utc),
            )),
        )
        .unwrap();

        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from([
                "weather.read".to_owned(),
                "travel.read".to_owned(),
                "calendar.read".to_owned(),
                "calc.read".to_owned(),
            ]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };

        let pairs: Vec<(&str, Value, Value)> = vec![
            (
                "weather.forecast",
                json!({"location": "Lisbon", "date": "today"}),
                json!({"location": "Lisbon", "date": "todays"}),
            ),
            (
                "travel.search_flights",
                json!({"origin": "Lisbon", "destination": "Madrid", "date": "2026-05-13"}),
                json!({"origin": "Lisbon", "destination": "Madrid", "date": "2026-05-13", "cabin": "economy"}),
            ),
            (
                "calendar.list_events",
                json!({"date": "2026-05-12"}),
                json!({"date": "2026-05-12", "page_size": 50}),
            ),
            (
                "calc.convert_units",
                json!({"value": 100, "from_unit": "km", "to_unit": "miles"}),
                json!({"value": 100, "from_unit": "km", "to_unit": "mi"}),
            ),
            (
                "calc.evaluate",
                json!({"expression": "15*4"}),
                json!({"expression": "15 * 4"}),
            ),
        ];

        for (tool, first_args, second_args) in pairs {
            let r1 = engine
                .call(ToolCallRequest {
                    turn: None,
                    auth: auth.clone(),
                    tool: ToolId::new(tool),
                    args: CanonicalArgs::from_value(&first_args).unwrap(),
                    idempotency_key: None,
                    deadline: None,
                    speculative: false,
                })
                .await
                .unwrap();
            let r2 = engine
                .call(ToolCallRequest {
                    turn: None,
                    auth: auth.clone(),
                    tool: ToolId::new(tool),
                    args: CanonicalArgs::from_value(&second_args).unwrap(),
                    idempotency_key: None,
                    deadline: None,
                    speculative: false,
                })
                .await
                .unwrap();
            assert_eq!(r1.payload, first_args);
            assert_eq!(
                r2.payload, second_args,
                "must not substitute mismatched cache for {tool}"
            );
            assert_eq!(r2.origin, ToolCallOrigin::Upstream);
        }

        // Cross-principal isolation
        let mut auth_u2 = auth.clone();
        auth_u2.principal = PrincipalId::new("u2");
        let r_u2 = engine
            .call(ToolCallRequest {
                turn: None,
                auth: auth_u2,
                tool: ToolId::new("calc.evaluate"),
                args: CanonicalArgs::from_value(&json!({"expression": "15 * 4"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_u2.origin, ToolCallOrigin::Upstream);
    }

    #[tokio::test]
    async fn prepared_snapshot_and_selection_bundles_multihop_and_gates_writes() {
        let mut pol_map = BTreeMap::new();
        let mut search_pol = ToolPolicy {
            effect: crate::policy::EffectClass::Read,
            speculate: true,
            cache: true,
            context_injection: true,
            max_ttl_ms: 60_000,
            max_parallel: 2,
            max_result_bytes: 32_768,
            requires: BTreeSet::from(["contacts.read".to_owned()]),
            ..ToolPolicy::unknown_default()
        };
        search_pol.dependent_read = Some(crate::policy::DependentRead {
            tool: ToolId::new("contacts.get"),
            collection_pointer: "/matches".to_owned(),
            value_pointer: "/contact_id".to_owned(),
            argument: "contact_id".to_owned(),
            max_fanout: 2,
        });
        pol_map.insert(ToolId::new("contacts.search"), search_pol);
        pol_map.insert(
            ToolId::new("contacts.get"),
            ToolPolicy {
                effect: crate::policy::EffectClass::Read,
                speculate: true,
                cache: true,
                context_injection: true,
                max_ttl_ms: 60_000,
                max_parallel: 2,
                max_result_bytes: 32_768,
                requires: BTreeSet::from(["contacts.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        pol_map.insert(
            ToolId::new("email.send"),
            ToolPolicy {
                effect: crate::policy::EffectClass::Write,
                prepare_locally: true,
                commit_requires_authorization: true,
                max_parallel: 1,
                max_result_bytes: 32_768,
                requires: BTreeSet::from(["email.send".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), pol_map).unwrap());

        let committed_writes = Arc::new(Mutex::new(0usize));
        let cw_clone = Arc::clone(&committed_writes);

        struct MultiHopExec(Arc<Mutex<usize>>);
        impl ToolExecutor for MultiHopExec {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                let cw = Arc::clone(&self.0);
                Box::pin(async move {
                    let payload = match req.tool.as_str() {
                        "contacts.search" => json!({
                            "matches": [{"contact_id": "cnt-david", "name": "David Kim"}]
                        }),
                        "contacts.get" => json!({
                            "contact_id": "cnt-david",
                            "email": "david@acme.example"
                        }),
                        "email.send" => {
                            *cw.lock().unwrap() += 1;
                            json!({"sent": true})
                        }
                        _ => json!({}),
                    };
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new("v1"),
                        payload,
                        is_error: false,
                        observed_at: chrono::DateTime::parse_from_rfc3339("2026-05-12T10:00:00Z")
                            .unwrap()
                            .with_timezone(&chrono::Utc),
                        observed_mono: MonoTime::from_ms(100),
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }
            fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.prediction.min_joint_confidence = 0.40;
        cfg.speculation.transparent_beam = true;
        cfg.speculation.policy_profile = Some(crate::config::SpeculationPolicyProfile::Aggressive);
        cfg.speculation.dependent_prediction = DependentPrediction::Continuous;
        cfg.speculation.dependent_dispatch = DependentDispatch::Immediate;
        cfg.context.enabled = true;
        cfg.context.wait_for_evidence = false;

        let engine = SpecflowEngine::new(
            cfg.clone(),
            policy,
            Box::new(crate::predict::MicroPredictor::new(
                cfg.prediction.clone(),
                None,
            )),
            Arc::new(MultiHopExec(cw_clone)),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            Arc::new(ManualClock::new(
                MonoTime::from_ms(100),
                chrono::DateTime::parse_from_rfc3339("2026-05-12T10:00:00Z")
                    .unwrap()
                    .with_timezone(&chrono::Utc),
            )),
        )
        .unwrap();

        engine.register_tools(vec![
            ToolSpec {
                id: ToolId::new("contacts.search"),
                upstream: UpstreamId::new("mock"),
                name: "contacts.search".to_owned(),
                description: "Search contacts".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("contacts.get"),
                upstream: UpstreamId::new("mock"),
                name: "contacts.get".to_owned(),
                description: "Get contact".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"contact_id":{"type":"string"}},"required":["contact_id"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["contacts.read".to_owned()]),
            },
        ]);

        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["contacts.read".to_owned(), "email.send".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };

        let turn = TurnRef {
            session: SessionId::new("s-prep"),
            turn: 1,
            revision: 1,
        };
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: turn.clone(),
                    stable_prefix_bytes: 38,
                    text: "Pull up David Kim's full contact details".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: MonoTime::from_ms(100),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;

        let snap = engine
            .prepared_snapshot(&turn.session, 1, 1, None, &auth)
            .await;
        assert!(snap.reads.len() >= 2);
        assert_eq!(snap.reads[0].id, "p1");
        assert_eq!(snap.reads[0].tool.as_str(), "contacts.search");
        let get_op = snap
            .reads
            .iter()
            .find(|r| r.tool.as_str() == "contacts.get")
            .unwrap_or_else(|| {
                panic!(
                    "dependent contacts.get must be prepared; reads={:?}",
                    snap.reads
                )
            });
        let parent_id = get_op
            .parent_id
            .as_deref()
            .expect("contacts.get must have parent_id");
        assert!(
            snap.reads
                .iter()
                .any(|r| r.id == parent_id && r.tool.as_str() == "contacts.search"),
            "parent_id {parent_id} must reference a contacts.search read"
        );
        assert!(
            snap.bundles
                .iter()
                .any(|b| b.complete && b.op_ids.contains(&get_op.id))
        );
        assert!(
            snap.compiled_context
                .as_ref()
                .is_some_and(|c| c.complete && c.evidence.len() >= 2)
        );
        assert!(snap.deterministic_read_ids.contains(&"p1".to_owned()));
        assert!(snap.deterministic_read_ids.contains(&get_op.id));

        let outcomes = engine
            .select_prepared_ops(
                &turn.session,
                1,
                1,
                &["p1".to_owned(), get_op.id.clone(), "missing".to_owned()],
                &auth,
            )
            .await
            .unwrap();
        assert!(matches!(&outcomes[0], SelectedOpOutcome::Served { id, .. } if id == "p1"));
        assert!(matches!(&outcomes[1], SelectedOpOutcome::Served { id, .. } if id == &get_op.id));
        assert!(
            matches!(&outcomes[2], SelectedOpOutcome::FallbackRequired { id, .. } if id == "missing")
        );

        // Cross-principal selection must fall back
        let mut other_auth = auth.clone();
        other_auth.principal = PrincipalId::new("u2");
        let cross = engine
            .select_prepared_ops(&turn.session, 1, 1, &["p1".to_owned()], &other_auth)
            .await
            .unwrap();
        assert!(matches!(
            &cross[0],
            SelectedOpOutcome::FallbackRequired { .. }
        ));

        // Prepared write selection must require authorization and never commit
        let email_spec = ToolSpec {
            id: ToolId::new("email.send"),
            upstream: UpstreamId::new("mock"),
            name: "email.send".to_owned(),
            description: "Send email".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({"type":"object","properties":{"to":{"type":"string"},"subject":{"type":"string"},"body":{"type":"string"}},"required":["to","subject","body"]}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["email.send".to_owned()]),
        };
        let act_id = ActionId::new("act-w1");
        engine
            .prepare_write(PrepareRequest {
                action_id: act_id.clone(),
                tool: email_spec,
                args: json!({"to":"david@acme.example","subject":"Hi","body":"Test"}),
                source_versions: BTreeMap::new(),
                auth: auth.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();
        engine
            .sessions
            .lock()
            .unwrap()
            .get_mut(&turn.session)
            .unwrap()
            .prepared_actions
            .push(act_id);
        let snap_w = engine
            .prepared_snapshot(&turn.session, 1, 1, None, &auth)
            .await;
        assert_eq!(snap_w.writes.len(), 1);
        assert_eq!(snap_w.writes[0].id, "w1");
        assert!(snap_w.deterministic_read_ids.is_empty());

        let w_out = engine
            .select_prepared_ops(&turn.session, 1, 1, &["w1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &w_out[0],
            SelectedOpOutcome::WriteRequiresAuthorization { id, state: ActionState::Prepared, .. } if id == "w1"
        ));
        assert_eq!(*committed_writes.lock().unwrap(), 0);
    }

    #[tokio::test]
    async fn online_param_discovery_accelerates_unfamiliar_multihop_without_config() {
        let mut pol_map = BTreeMap::new();
        for name in ["tickets.list", "tickets.get", "tickets.audit"] {
            pol_map.insert(
                ToolId::new(name),
                ToolPolicy {
                    effect: crate::policy::EffectClass::Read,
                    speculate: true,
                    cache: true,
                    context_injection: true,
                    max_ttl_ms: 60_000,
                    max_parallel: 2,
                    max_result_bytes: 32_768,
                    requires: BTreeSet::from(["tickets.read".to_owned()]),
                    ..ToolPolicy::unknown_default()
                },
            );
        }
        pol_map.insert(
            ToolId::new("tickets.close"),
            ToolPolicy {
                effect: crate::policy::EffectClass::Write,
                speculate: false,
                cache: false,
                context_injection: false,
                requires: BTreeSet::from(["tickets.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), pol_map).unwrap());

        let clock = Arc::new(ManualClock::new(
            MonoTime::from_ms(100),
            chrono::DateTime::parse_from_rfc3339("2026-05-12T10:00:00Z")
                .unwrap()
                .with_timezone(&chrono::Utc),
        ));

        struct TicketExec(Arc<ManualClock>);
        impl ToolExecutor for TicketExec {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                let clk = Arc::clone(&self.0);
                Box::pin(async move {
                    clk.advance_ms(40);
                    let payload = match req.tool.as_str() {
                        "tickets.list" => {
                            let q = req
                                .args
                                .to_value()
                                .ok()
                                .and_then(|v| {
                                    v.get("project").and_then(Value::as_str).map(str::to_owned)
                                })
                                .unwrap_or_default();
                            json!({
                                "tickets": [{"ticket_id": format!("TCK-{q}-1"), "project": q}]
                            })
                        }
                        "tickets.get" => {
                            let tid = req
                                .args
                                .to_value()
                                .ok()
                                .and_then(|v| {
                                    v.get("ticket_id")
                                        .and_then(Value::as_str)
                                        .map(str::to_owned)
                                })
                                .unwrap_or_default();
                            json!({"ticket_id": tid, "owner_id": 42, "status": "open"})
                        }
                        "tickets.audit" => {
                            let oid = req
                                .args
                                .to_value()
                                .ok()
                                .and_then(|v| v.get("owner_id").and_then(Value::as_i64))
                                .unwrap_or_default();
                            json!({"owner_id": oid, "risk": "low"})
                        }
                        "tickets.close" => {
                            json!({"closed": true})
                        }
                        _ => json!({}),
                    };
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new("v1"),
                        payload,
                        is_error: false,
                        observed_at: clk.now_wall(),
                        observed_mono: clk.now_mono(),
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }
            fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Transparent;
        cfg.prediction.backend = "schema_only".to_owned();
        cfg.prediction.min_joint_confidence = 0.10;
        cfg.speculation.transparent_beam = true;
        cfg.speculation.policy_profile = Some(crate::config::SpeculationPolicyProfile::Aggressive);
        cfg.speculation.dependent_prediction = DependentPrediction::Continuous;
        cfg.speculation.dependent_dispatch = DependentDispatch::Immediate;

        let engine = SpecflowEngine::new(
            cfg.clone(),
            policy,
            Box::new(crate::predict::MicroPredictor::new(
                cfg.prediction.clone(),
                None,
            )),
            Arc::new(TicketExec(Arc::clone(&clock))),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            Arc::clone(&clock) as Arc<dyn Clock>,
        )
        .unwrap();

        engine.register_tools(vec![
            ToolSpec {
                id: ToolId::new("tickets.list"),
                upstream: UpstreamId::new("mock"),
                name: "tickets.list".to_owned(),
                description: "List tickets for a project".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"project":{"type":"string"}},"required":["project"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["tickets.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("tickets.get"),
                upstream: UpstreamId::new("mock"),
                name: "tickets.get".to_owned(),
                description: "Get ticket details by ticket_id".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"ticket_id":{"type":"string"}},"required":["ticket_id"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["tickets.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("tickets.audit"),
                upstream: UpstreamId::new("mock"),
                name: "tickets.audit".to_owned(),
                description: "Audit owner by owner_id".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"owner_id":{"type":"integer"}},"required":["owner_id"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["tickets.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("tickets.close"),
                upstream: UpstreamId::new("mock"),
                name: "tickets.close".to_owned(),
                description: "Close ticket by ticket_id".to_owned(),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({"type":"object","properties":{"ticket_id":{"type":"string"}},"required":["ticket_id"]}),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["tickets.read".to_owned()]),
            },
        ]);

        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["tickets.read".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };

        // Turn 1: Agent executes tickets.list -> tickets.get (engine learns the parameter-passing edge)
        let t1 = TurnRef {
            session: SessionId::new("s-learn"),
            turn: 1,
            revision: 1,
        };
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: t1.clone(),
                    stable_prefix_bytes: 20,
                    text: "tickets.list project=ALPHA".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: MonoTime::from_ms(100),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(30)).await;
        clock.advance_ms(1_000);
        let r_list1 = engine
            .call(ToolCallRequest {
                turn: Some(t1.clone()),
                auth: auth.clone(),
                tool: ToolId::new("tickets.list"),
                args: CanonicalArgs::from_value(&json!({"project": "ALPHA"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_list1.payload["tickets"][0]["ticket_id"], "TCK-ALPHA-1");

        let r_get1 = engine
            .call(ToolCallRequest {
                turn: Some(t1.clone()),
                auth: auth.clone(),
                tool: ToolId::new("tickets.get"),
                args: CanonicalArgs::from_value(&json!({"ticket_id": "TCK-ALPHA-1"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_get1.origin, ToolCallOrigin::Upstream);

        // Scalar integer field edge: tickets.get(owner_id=42) -> tickets.audit(owner_id=42)
        let r_audit1 = engine
            .call(ToolCallRequest {
                turn: Some(t1.clone()),
                auth: auth.clone(),
                tool: ToolId::new("tickets.audit"),
                args: CanonicalArgs::from_value(&json!({"owner_id": 42})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_audit1.origin, ToolCallOrigin::Upstream);

        // Write child must never be learned as a dependent edge
        let _ = engine
            .call(ToolCallRequest {
                turn: Some(t1),
                auth: auth.clone(),
                tool: ToolId::new("tickets.close"),
                args: CanonicalArgs::from_value(&json!({"ticket_id": "TCK-ALPHA-1"})).unwrap(),
                idempotency_key: Some("close-1".to_owned()),
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        {
            let map = engine.learned_param_edges.lock().unwrap();
            assert!(
                !map.values()
                    .flatten()
                    .any(|e| e.child_tool == ToolId::new("tickets.close"))
            );
        }

        // Turn 2: New project BETA -> engine speculates tickets.list AND auto-prefetches tickets.get(TCK-BETA-1)!
        clock.advance_ms(1000);
        let t2 = TurnRef {
            session: SessionId::new("s-learn"),
            turn: 2,
            revision: 1,
        };
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: t2.clone(),
                    stable_prefix_bytes: 20,
                    text: "tickets.list project=BETA".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: MonoTime::from_ms(1100),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(80)).await;

        let r_get2 = engine
            .call(ToolCallRequest {
                turn: Some(t2.clone()),
                auth: auth.clone(),
                tool: ToolId::new("tickets.get"),
                args: CanonicalArgs::from_value(&json!({"ticket_id": "TCK-BETA-1"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_get2.origin, ToolCallOrigin::CacheHit);
        assert_eq!(r_get2.payload["ticket_id"], "TCK-BETA-1");

        // Hop 3 scalar integer edge also auto-prefetched
        let r_audit2 = engine
            .call(ToolCallRequest {
                turn: Some(t2),
                auth: auth.clone(),
                tool: ToolId::new("tickets.audit"),
                args: CanonicalArgs::from_value(&json!({"owner_id": 42})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert!(matches!(
            r_audit2.origin,
            ToolCallOrigin::CacheHit | ToolCallOrigin::InFlightJoin
        ));

        // Different principal u2 must NOT inherit u1's learned edges
        let auth_u2 = AuthContext {
            principal: PrincipalId::new("u2"),
            ..auth
        };
        assert!(!engine.has_learned_param_edges_for(&auth_u2, &ToolId::new("tickets.list")));
        let t_u2 = TurnRef {
            session: SessionId::new("s-learn-u2"),
            turn: 1,
            revision: 1,
        };
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: t_u2.clone(),
                    stable_prefix_bytes: 20,
                    text: "tickets.list project=GAMMA".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: MonoTime::from_ms(2100),
                }),
                Some(auth_u2.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(80)).await;
        let r_get_u2 = engine
            .call(ToolCallRequest {
                turn: Some(t_u2),
                auth: auth_u2,
                tool: ToolId::new("tickets.get"),
                args: CanonicalArgs::from_value(&json!({"ticket_id": "TCK-GAMMA-1"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(r_get_u2.origin, ToolCallOrigin::Upstream);
    }

    #[tokio::test]
    async fn prepared_ops_enforce_session_replay_revocation_correction_ambiguity_and_write_invalidation()
     {
        let mut pol_map = BTreeMap::new();
        pol_map.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: crate::policy::EffectClass::Read,
                speculate: true,
                cache: true,
                context_injection: true,
                max_ttl_ms: 5_000,
                max_parallel: 2,
                max_result_bytes: 32_768,
                requires: BTreeSet::from(["weather.read".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        pol_map.insert(
            ToolId::new("calendar.create_event"),
            ToolPolicy {
                effect: crate::policy::EffectClass::Write,
                speculate: false,
                cache: false,
                context_injection: false,
                prepare_locally: true,
                requires: BTreeSet::from(["calendar.write".to_owned()]),
                ..ToolPolicy::unknown_default()
            },
        );
        let mut cfg = SpecflowConfig::default();
        cfg.engine.mode = OperationMode::Inject;
        cfg.context.enabled = true;
        cfg.prediction.backend = "rules_then_sparse".to_owned();
        cfg.prediction.min_joint_confidence = 0.40;
        cfg.speculation.transparent_beam = true;
        cfg.speculation.max_calls_per_turn = 6;

        let weather_version = Arc::new(AtomicU64::new(1));
        let writes_committed = Arc::new(AtomicUsize::new(0));

        struct AdversarialExecutor {
            weather_version: Arc<AtomicU64>,
            writes_committed: Arc<AtomicUsize>,
            clock: Arc<crate::clock::ManualClock>,
        }
        impl ToolExecutor for AdversarialExecutor {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                let weather_version = Arc::clone(&self.weather_version);
                let writes_committed = Arc::clone(&self.writes_committed);
                let clock = Arc::clone(&self.clock);
                Box::pin(async move {
                    if req.tool.as_str() == "calendar.create_event" {
                        writes_committed.fetch_add(1, Ordering::SeqCst);
                        weather_version.fetch_add(1, Ordering::SeqCst);
                        return Ok(ToolCallResponse {
                            tool: req.tool,
                            schema_version: SchemaVersion::new("1"),
                            source_version: SourceVersion::new("w1"),
                            payload: json!({"created": true}),
                            is_error: false,
                            observed_at: chrono::Utc::now(),
                            observed_mono: MonoTime::ZERO,
                            origin: ToolCallOrigin::Upstream,
                        });
                    }
                    clock.advance_ms(30);
                    let ver = weather_version.load(Ordering::SeqCst);
                    let args_val = req.args.to_value().unwrap_or_default();
                    let loc = args_val
                        .get("location")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown");
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new(format!("v{ver}")),
                        payload: json!({"location": loc, "version": ver}),
                        is_error: false,
                        observed_at: chrono::Utc::now(),
                        observed_mono: MonoTime::ZERO,
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }
            fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let clock = Arc::new(crate::clock::ManualClock::from_epoch_ms(1_700_000_000_000));
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), pol_map).unwrap());
        let engine = SpecflowEngine::new(
            cfg.clone(),
            policy,
            Box::new(crate::predict::MicroPredictor::new(cfg.prediction, None)),
            Arc::new(AdversarialExecutor {
                weather_version: Arc::clone(&weather_version),
                writes_committed: Arc::clone(&writes_committed),
                clock: Arc::clone(&clock),
            }),
            Arc::new(crate::actions::InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();

        let weather_spec = ToolSpec {
            id: ToolId::new("weather.forecast"),
            upstream: UpstreamId::new("mock"),
            name: "weather.forecast".to_owned(),
            description: "Weather forecast".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({"type":"object","properties":{"location":{"type":"string"},"date":{"type":"string"}},"required":["location"]}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["weather.read".to_owned()]),
        };
        let cal_write_spec = ToolSpec {
            id: ToolId::new("calendar.create_event"),
            upstream: UpstreamId::new("mock"),
            name: "calendar.create_event".to_owned(),
            description: "Create event".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({"type":"object","properties":{"title":{"type":"string"},"date":{"type":"string"},"start_time":{"type":"string"},"end_time":{"type":"string"}},"required":["title","date","start_time","end_time"]}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["calendar.write".to_owned()]),
        };
        engine.register_tools(vec![weather_spec, cal_write_spec.clone()]);

        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["weather.read".to_owned(), "calendar.write".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };

        // 1. Mid-turn correction ("Paris" -> "Madrid") invalidates rev 1 binding
        let s1 = SessionId::new("sess-adv-1");
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: s1.clone(),
                        turn: 1,
                        revision: 1,
                    },
                    stable_prefix_bytes: 28,
                    text: "Check weather in Paris today".to_owned(),
                    is_final: false,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;
        let snap_r1 = engine.prepared_snapshot(&s1, 1, 1, None, &auth).await;
        assert!(!snap_r1.reads.is_empty());

        clock.advance_ms(1_000);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: s1.clone(),
                        turn: 1,
                        revision: 2,
                    },
                    stable_prefix_bytes: 29,
                    text: "Check weather in Lisbon today".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(40)).await;

        // Stale rev 1 selection must fall back
        let stale_r1 = engine
            .select_prepared_ops(&s1, 1, 1, &["p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &stale_r1[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "session_closed_or_stale_turn"
        ));

        // 2. Cross-session selection must fail closed
        let other_session = SessionId::new("sess-adv-other");
        let cross_sess = engine
            .select_prepared_ops(&other_session, 1, 2, &["p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &cross_sess[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "no_prepared_binding"
        ));

        // 3. Fresh turn 2 snapshot, then test replay (single-use) & duplicate IDs
        clock.advance_ms(1_000);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: s1.clone(),
                        turn: 2,
                        revision: 1,
                    },
                    stable_prefix_bytes: 29,
                    text: "Check weather in Lisbon today".to_owned(),
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(60)).await;

        let snap_r2 = engine.prepared_snapshot(&s1, 2, 1, None, &auth).await;
        assert!(!snap_r2.reads.is_empty());
        // Parallel date-hypothesis alternatives make root intent ambiguous -> deterministic_read_ids must remain empty
        if snap_r2.reads.len() > 1 {
            assert!(snap_r2.deterministic_read_ids.is_empty());
        }
        // Cross-principal prepared_snapshot must return empty without overwriting session state
        let mut cross_principal = auth.clone();
        cross_principal.principal = PrincipalId::new("u2");
        let cross_snap = engine
            .prepared_snapshot(&s1, 2, 1, None, &cross_principal)
            .await;
        assert!(cross_snap.reads.is_empty() && cross_snap.writes.is_empty());
        let dup_sel = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned(), "p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(&dup_sel[0], SelectedOpOutcome::Served { .. }));
        assert!(matches!(
            &dup_sel[1],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "already_consumed_or_replayed"
        ));
        let replay_sel = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &replay_sel[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "already_consumed_or_replayed"
        ));

        // 4. Revoked scope & bumped policy_epoch fail closed on reads and writes
        let snap_r2_again = engine.prepared_snapshot(&s1, 2, 1, None, &auth).await;
        assert!(!snap_r2_again.reads.is_empty());
        let mut revoked_scope = auth.clone();
        revoked_scope.scopes.remove("weather.read");
        let revoked_out = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned()], &revoked_scope)
            .await
            .unwrap();
        assert!(matches!(
            &revoked_out[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "binding_stale_or_auth_changed"
        ));

        let mut bumped_epoch = auth.clone();
        bumped_epoch.policy_epoch = PolicyEpoch(2);
        let epoch_out = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned()], &bumped_epoch)
            .await
            .unwrap();
        assert!(matches!(
            &epoch_out[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "binding_stale_or_auth_changed"
        ));

        // 5. Concurrent write via call() invalidates prepared read binding and cache
        let _w_resp = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: s1.clone(),
                    turn: 2,
                    revision: 1,
                }),
                auth: auth.clone(),
                tool: ToolId::new("calendar.create_event"),
                args: CanonicalArgs::from_value(&json!({
                    "title": "Sync",
                    "date": "today",
                    "start_time": "10:00",
                    "end_time": "11:00"
                }))
                .unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(writes_committed.load(Ordering::SeqCst), 1);
        let post_write_sel = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &post_write_sel[0],
            SelectedOpOutcome::FallbackRequired { .. }
        ));
        // Ordinary fallback after write returns post-write version 2
        let fresh_after_write = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: s1.clone(),
                    turn: 2,
                    revision: 2,
                }),
                auth: auth.clone(),
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Lisbon", "date": "today"}))
                    .unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(fresh_after_write.origin, ToolCallOrigin::Upstream);
        assert_eq!(fresh_after_write.payload["version"], 2);

        // 6. Prepared write selection is strictly read-only, rejects expired/committed writes, and never commits
        let act_id = ActionId::new("adv-w1");
        let prep = engine
            .prepare_write(PrepareRequest {
                action_id: act_id.clone(),
                auth: auth.clone(),
                tool: cal_write_spec,
                args: json!({"title":"Review","date":"today","start_time":"14:00","end_time":"15:00"}),
                source_versions: BTreeMap::new(),
                ttl_ms: 1_000,
                human_preview: None,
            })
            .await
            .unwrap();
        assert!(engine.register_session_prepared_action(&s1, act_id.clone(), &auth));
        let snap_w = engine.prepared_snapshot(&s1, 2, 1, None, &auth).await;
        assert_eq!(snap_w.writes.len(), 1);
        let w_sel = engine
            .select_prepared_ops(&s1, 2, 1, &["w1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &w_sel[0],
            SelectedOpOutcome::WriteRequiresAuthorization {
                state: ActionState::Prepared,
                ..
            }
        ));
        assert_eq!(writes_committed.load(Ordering::SeqCst), 1);

        // Tampered plan_hash must fail authorize_write
        let mut bad_approval = Approval {
            action_id: act_id.clone(),
            plan_hash: "0000".to_owned(),
            principal: auth.principal.clone(),
            auth_context: auth.clone(),
            expires_at: clock.now_wall() + chrono::Duration::seconds(30),
        };
        assert!(
            engine
                .authorize_write(&bad_approval, &BTreeMap::new())
                .await
                .is_err()
        );

        // Expire TTL -> select_prepared_ops falls back
        clock.advance_ms(2_000);
        let expired_w = engine
            .select_prepared_ops(&s1, 2, 1, &["w1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &expired_w[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "prepared_write_expired"
        ));

        // verify_write_intent with changed args fails and transitions to Revised
        let act_id_2 = ActionId::new("adv-w2");
        let cal_spec_2 = ToolSpec {
            id: ToolId::new("calendar.create_event"),
            upstream: UpstreamId::new("mock"),
            name: "calendar.create_event".to_owned(),
            description: "Create event".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("1"),
                input_schema: json!({"type":"object","properties":{"title":{"type":"string"},"date":{"type":"string"},"start_time":{"type":"string"},"end_time":{"type":"string"}},"required":["title","date","start_time","end_time"]}),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["calendar.write".to_owned()]),
        };
        let prep_2 = engine
            .prepare_write(PrepareRequest {
                action_id: act_id_2.clone(),
                auth: auth.clone(),
                tool: cal_spec_2.clone(),
                args: json!({"title":"SyncA","date":"today","start_time":"14:00","end_time":"15:00"}),
                source_versions: BTreeMap::new(),
                ttl_ms: 10_000,
                human_preview: None,
            })
            .await
            .unwrap();
        assert!(
            engine
                .verify_write_intent(
                    &act_id_2,
                    &json!({"title":"SyncChanged","date":"today","start_time":"14:00","end_time":"15:00"}),
                    &BTreeMap::new(),
                    &auth,
                )
                .await
                .is_err()
        );
        let _ = prep_2;

        // Committed write cannot be re-selected via select_prepared_ops
        let act_id_3 = ActionId::new("adv-w3");
        let prep_3 = engine
            .prepare_write(PrepareRequest {
                action_id: act_id_3.clone(),
                auth: auth.clone(),
                tool: cal_spec_2,
                args: json!({"title":"SyncC","date":"today","start_time":"16:00","end_time":"17:00"}),
                source_versions: BTreeMap::new(),
                ttl_ms: 10_000,
                human_preview: None,
            })
            .await
            .unwrap();
        assert!(engine.register_session_prepared_action(&s1, act_id_3.clone(), &auth));
        let snap_w3 = engine.prepared_snapshot(&s1, 2, 1, None, &auth).await;
        assert!(snap_w3.writes.iter().any(|w| w.action_id == act_id_3));
        let w3_id = snap_w3
            .writes
            .iter()
            .find(|w| w.action_id == act_id_3)
            .unwrap()
            .id
            .clone();
        engine
            .verify_write_intent(
                &act_id_3,
                &json!({"title":"SyncC","date":"today","start_time":"16:00","end_time":"17:00"}),
                &BTreeMap::new(),
                &auth,
            )
            .await
            .unwrap();
        engine
            .authorize_write(
                &Approval {
                    action_id: act_id_3.clone(),
                    plan_hash: prep_3.plan_hash,
                    principal: auth.principal.clone(),
                    auth_context: auth.clone(),
                    expires_at: clock.now_wall() + chrono::Duration::seconds(30),
                },
                &BTreeMap::new(),
            )
            .await
            .unwrap();
        engine.commit_write(&act_id_3, &auth, None).await.unwrap();
        let re_w3 = engine
            .select_prepared_ops(&s1, 2, 1, &[w3_id], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &re_w3[0],
            SelectedOpOutcome::FallbackRequired { reason, .. }
                if reason == "no_prepared_binding" || reason == "prepared_write_not_pending"
        ));

        // 7. Closed session rejects snapshot & selection
        engine
            .process_event(
                Event::SessionClosed(crate::types::SessionClosed {
                    session: s1.clone(),
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        let closed_snap = engine.prepared_snapshot(&s1, 2, 1, None, &auth).await;
        assert!(closed_snap.reads.is_empty() && closed_snap.writes.is_empty());
        let closed_sel = engine
            .select_prepared_ops(&s1, 2, 1, &["p1".to_owned()], &auth)
            .await
            .unwrap();
        assert!(matches!(
            &closed_sel[0],
            SelectedOpOutcome::FallbackRequired { reason, .. } if reason == "session_closed_or_stale_turn"
        ));
        let _ = (prep, &mut bad_approval);
    }

    #[tokio::test]
    async fn session_auth_attenuates_direct_call_and_blocks_cache_leak() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mut tools = BTreeMap::new();
        tools.insert(
            ToolId::new("calendar.list_events"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                requires: BTreeSet::from(["calendar.read".to_owned()]),
                max_ttl_ms: 60_000,
                ..ToolPolicy::unknown_default()
            },
        );
        tools.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                requires: BTreeSet::from(["weather.read".to_owned()]),
                max_ttl_ms: 60_000,
                ..ToolPolicy::unknown_default()
            },
        );
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), tools).unwrap());

        struct EchoExec(AtomicUsize);
        impl ToolExecutor for EchoExec {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                self.0.fetch_add(1, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new("v1"),
                        payload: json!({"ok": true}),
                        is_error: false,
                        observed_at: chrono::Utc::now(),
                        observed_mono: MonoTime::from_ms(1_000),
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }
            fn cancel_hint(&self, _: &TurnRef, _: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let exec = Arc::new(EchoExec(AtomicUsize::new(0)));
        let engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            policy,
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: false,
            }),
            exec.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();

        let full_auth = test_auth("alice", &["weather.read", "calendar.read"]);
        let cal_args = CanonicalArgs::from_value(&json!({"date": "today"})).unwrap();
        let warm = engine
            .call(ToolCallRequest {
                turn: None,
                auth: full_auth.clone(),
                tool: ToolId::new("calendar.list_events"),
                args: cal_args.clone(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(warm.origin, ToolCallOrigin::Upstream);
        assert_eq!(exec.0.load(Ordering::SeqCst), 1);

        let attenuated_session = SessionId::new("s-attenuated");
        let attenuated_auth = test_auth("alice", &["weather.read"]);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: attenuated_session.clone(),
                        turn: 1,
                        revision: 1,
                    },
                    text: "List my calendar events today.".to_owned(),
                    stable_prefix_bytes: 30,
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(attenuated_auth),
            )
            .await;

        let err = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: attenuated_session.clone(),
                    turn: 1,
                    revision: 1,
                }),
                auth: full_auth.clone(),
                tool: ToolId::new("calendar.list_events"),
                args: cal_args.clone(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap_err();
        assert!(matches!(err, SpecflowError::Unauthorized(_)));
        assert_eq!(exec.0.load(Ordering::SeqCst), 1);

        let mut other_principal = full_auth;
        other_principal.principal = PrincipalId::new("other-user");
        let mismatch = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: attenuated_session,
                    turn: 1,
                    revision: 1,
                }),
                auth: other_principal,
                tool: ToolId::new("weather.forecast"),
                args: CanonicalArgs::from_value(&json!({"location": "Tokyo"})).unwrap(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap_err();
        assert!(matches!(mismatch, SpecflowError::Unauthorized(_)));
    }

    #[tokio::test]
    async fn failed_speculation_cannot_corrupt_ordinary_execution() {
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mut tools = BTreeMap::new();
        tools.insert(
            ToolId::new("weather.forecast"),
            ToolPolicy {
                effect: EffectClass::Read,
                speculate: true,
                cache: true,
                requires: BTreeSet::from(["weather.read".to_owned()]),
                max_ttl_ms: 60_000,
                negative_cache_ttl_ms: 60_000,
                ..ToolPolicy::unknown_default()
            },
        );
        let policy = Arc::new(PolicyEngine::new(PolicyEpoch(1), tools).unwrap());

        struct FlakySpecExec {
            fail_spec: std::sync::atomic::AtomicBool,
            return_is_error_spec: std::sync::atomic::AtomicBool,
        }
        impl ToolExecutor for FlakySpecExec {
            fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
                Box::pin(async { Ok(Vec::new()) })
            }
            fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
                let fail = req.speculative && self.fail_spec.load(Ordering::SeqCst);
                let is_err = req.speculative && self.return_is_error_spec.load(Ordering::SeqCst);
                Box::pin(async move {
                    if fail {
                        return Err(SpecflowError::Unavailable("spec failed".to_owned()));
                    }
                    Ok(ToolCallResponse {
                        tool: req.tool,
                        schema_version: SchemaVersion::new("1"),
                        source_version: SourceVersion::new("v1"),
                        payload: if is_err {
                            json!({"error": "spec error"})
                        } else {
                            json!({"temp": 22})
                        },
                        is_error: is_err,
                        observed_at: chrono::Utc::now(),
                        observed_mono: MonoTime::from_ms(1_000),
                        origin: ToolCallOrigin::Upstream,
                    })
                })
            }
            fn cancel_hint(&self, _: &TurnRef, _: &ToolId) -> BoxFuture<'_, ()> {
                Box::pin(async {})
            }
            fn health(&self) -> BoxFuture<'_, Result<()>> {
                Box::pin(async { Ok(()) })
            }
        }

        let auth = test_auth("alice", &["weather.read"]);
        let args = CanonicalArgs::from_value(&json!({"location": "Tokyo"})).unwrap();

        // (a) Predictor panic does not corrupt ordinary execution
        let panic_engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            Arc::clone(&policy),
            Box::new(StaticPredictor {
                candidates: Vec::new(),
                panic_on_update: true,
            }),
            Arc::new(FlakySpecExec {
                fail_spec: false.into(),
                return_is_error_spec: false.into(),
            }),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();
        let panic_resp = panic_engine
            .call(ToolCallRequest {
                turn: None,
                auth: auth.clone(),
                tool: ToolId::new("weather.forecast"),
                args: args.clone(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(panic_resp.payload, json!({"temp": 22}));

        // (b) Speculative Err and (c) speculative is_error=true never enter cache
        let exec = Arc::new(FlakySpecExec {
            fail_spec: true.into(),
            return_is_error_spec: false.into(),
        });
        let cand = Candidate {
            turn: TurnRef {
                session: SessionId::new("s-fail-spec"),
                turn: 1,
                revision: 1,
            },
            tool: ToolId::new("weather.forecast"),
            args: args.clone(),
            arg_states: BTreeMap::new(),
            p_tool: 0.99,
            p_args_given_tool: 1.0,
            p_stable_given_args: 1.0,
            ready: true,
            predicted_remaining_ms: 500,
            deadline: clock.now_mono().saturating_add_ms(5_000),
        };
        let engine = SpecflowEngine::new(
            SpecflowConfig::default(),
            policy,
            Box::new(StaticPredictor {
                candidates: vec![cand],
                panic_on_update: false,
            }),
            exec.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            clock.clone(),
        )
        .unwrap();

        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: SessionId::new("s-fail-spec"),
                        turn: 1,
                        revision: 1,
                    },
                    text: "weather in Tokyo".to_owned(),
                    stable_prefix_bytes: 16,
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(engine.cache().is_empty());

        let ord_after_err = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: SessionId::new("s-fail-spec"),
                    turn: 1,
                    revision: 1,
                }),
                auth: auth.clone(),
                tool: ToolId::new("weather.forecast"),
                args: args.clone(),
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(ord_after_err.payload, json!({"temp": 22}));
        assert!(!ord_after_err.is_error);

        engine.cache().clear();
        exec.fail_spec.store(false, Ordering::SeqCst);
        exec.return_is_error_spec.store(true, Ordering::SeqCst);
        engine
            .process_event(
                Event::TranscriptDelta(TranscriptDelta {
                    turn: TurnRef {
                        session: SessionId::new("s-fail-spec"),
                        turn: 2,
                        revision: 1,
                    },
                    text: "weather in Tokyo".to_owned(),
                    stable_prefix_bytes: 16,
                    is_final: true,
                    audio_end_sample: 0,
                    observed_at: clock.now_mono(),
                }),
                Some(auth.clone()),
            )
            .await;
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(engine.cache().is_empty());

        let ord_after_is_err = engine
            .call(ToolCallRequest {
                turn: Some(TurnRef {
                    session: SessionId::new("s-fail-spec"),
                    turn: 2,
                    revision: 1,
                }),
                auth,
                tool: ToolId::new("weather.forecast"),
                args,
                idempotency_key: None,
                deadline: None,
                speculative: false,
            })
            .await
            .unwrap();
        assert_eq!(ord_after_is_err.payload, json!({"temp": 22}));
        assert!(!ord_after_is_err.is_error);
    }

    #[test]
    fn config_rejects_non_loopback_http_even_with_token() {
        let mut cfg = SpecflowConfig::default();
        cfg.mcp.transport = crate::config::McpTransport::StreamableHttp;
        cfg.mcp.bind_addr = "0.0.0.0:8787".to_owned();
        cfg.mcp.auth_token = Some("secret-token".to_owned());
        assert!(matches!(
            cfg.validate(),
            Err(SpecflowError::InvalidConfig(_))
        ));
    }
}
