use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration as StdDuration, Instant};

use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use specflow_core::actions::{PrepareRequest, WriteManager};
use specflow_core::cache::{CacheKey, CacheLookup, ScopedCache};
use specflow_core::clock::{Clock, ManualClock};
use specflow_core::config::PredictionConfig;
use specflow_core::context::{
    ContextCompiler, ContextCompilerConfig, EvidenceCandidate, IntentExpectation,
};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::host::{AgentMode, MockVoiceAgent, StageLatencies};
use specflow_core::policy::{EffectClass, PolicyEngine, SpeculativeDecision, ToolPolicy};
use specflow_core::predict::MicroPredictor;
use specflow_core::scheduler::{
    ScheduleCandidate, ScheduleDecision, SchedulerConfig, UtilityInput, UtilityScheduler,
};
use specflow_core::session::common_prefix_bytes;
use specflow_core::traits::{
    BoxFuture, KnowledgeQuery, KnowledgeRecord, LocalKnowledgeStore, PredictionInput, Predictor,
    ToolExecutor,
};
use specflow_core::types::{
    ActionId, Approval, AuthContext, CanonicalArgs, EvidenceItem, PolicyEpoch, ReadLifecycleState,
    SchemaVersion, SessionId, SourceVersion, ToolCallOrigin, ToolCallRequest, ToolCallResponse,
    ToolId, ToolSchema, ToolSpec, TranscriptDelta, TurnRef, UpstreamId,
};
use specflow_memory::{
    SqliteKnowledgeStore, SqliteWriteLedger, SyncSourceConfig, SyncSourceStatus,
};

use super::fixture::{FixtureFile, FixtureTurn, TurnCategory};
use super::stats::{
    SIMULATED_TIMING_MODE, TurnMeasurement, VariantSummary, read_peak_rss_kib,
    read_process_cpu_time_ms, summarize_variant,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MatrixVariant {
    A,
    B,
    C,
    D,
    E,
    F,
    G,
}

impl MatrixVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::A => "A",
            Self::B => "B",
            Self::C => "C",
            Self::D => "D",
            Self::E => "E",
            Self::F => "F",
            Self::G => "G",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw.trim().to_ascii_uppercase().as_str() {
            "A" => Ok(Self::A),
            "B" => Ok(Self::B),
            "C" => Ok(Self::C),
            "D" => Ok(Self::D),
            "E" => Ok(Self::E),
            "F" => Ok(Self::F),
            "G" => Ok(Self::G),
            other => Err(SpecflowError::InvalidConfig(format!(
                "unknown benchmark matrix variant '{other}' (expected A..G)"
            ))),
        }
    }

    pub fn agent_mode(self) -> AgentMode {
        match self {
            Self::A => AgentMode::NoSpecflow,
            Self::B => AgentMode::Observe,
            Self::C => AgentMode::CacheOnly,
            Self::D | Self::E => AgentMode::Transparent,
            Self::F | Self::G => AgentMode::Inject,
        }
    }

    pub fn uses_prediction(self) -> bool {
        matches!(self, Self::B | Self::D | Self::E | Self::F | Self::G)
    }

    pub fn uses_cache(self) -> bool {
        matches!(self, Self::C | Self::D | Self::E | Self::F | Self::G)
    }

    pub fn uses_speculation(self) -> bool {
        matches!(self, Self::D | Self::E | Self::F | Self::G)
    }

    pub fn uses_local_memory(self) -> bool {
        matches!(self, Self::E | Self::F | Self::G)
    }

    pub fn uses_context_injection(self) -> bool {
        matches!(self, Self::F | Self::G)
    }

    pub fn uses_prepared_writes(self) -> bool {
        matches!(self, Self::G)
    }
}

#[derive(Debug, Clone)]
pub struct BenchRunConfig {
    pub variants: Vec<MatrixVariant>,
    pub latencies_ms: Vec<u64>,
    pub runs: usize,
    pub seed: u64,
    pub jitter_ratio: f64,
    pub fault_rate: f64,
    pub stage_latencies: StageLatencies,
}

impl Default for BenchRunConfig {
    fn default() -> Self {
        Self {
            variants: vec![
                MatrixVariant::A,
                MatrixVariant::B,
                MatrixVariant::C,
                MatrixVariant::D,
                MatrixVariant::E,
                MatrixVariant::F,
                MatrixVariant::G,
            ],
            latencies_ms: vec![0, 20, 100, 300, 800, 2000],
            runs: 5,
            seed: 0x5EED_CAFE_1234_5678,
            jitter_ratio: 0.10,
            fault_rate: 0.0,
            stage_latencies: StageLatencies::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub generated_at: String,
    pub timing_mode: String,
    pub unique_turns: usize,
    pub runs_per_point: usize,
    pub total_trials: usize,
    pub seed: u64,
    pub jitter_ratio: f64,
    pub fault_rate: f64,
    pub fixtures: Vec<String>,
    pub total_turns_per_run: usize,
    pub summaries: Vec<VariantSummary>,
}

struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 {
                0x9E37_79B9_7F4A_7C15
            } else {
                seed
            },
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn jittered_latency(&mut self, base_ms: u64, jitter_ratio: f64) -> u64 {
        if base_ms == 0 || jitter_ratio <= 0.0 {
            return base_ms;
        }
        let delta = (self.next_f64() * 2.0 - 1.0) * jitter_ratio;
        let scaled = (base_ms as f64) * (1.0 + delta);
        scaled.max(0.0).round() as u64
    }
}

struct ReplayToolExecutor {
    clock: Arc<ManualClock>,
    catalog: Vec<ToolSpec>,
    committed_writes: AtomicUsize,
    speculative_writes: AtomicUsize,
}

impl ReplayToolExecutor {
    fn new(clock: Arc<ManualClock>, catalog: Vec<ToolSpec>) -> Self {
        Self {
            clock,
            catalog,
            committed_writes: AtomicUsize::new(0),
            speculative_writes: AtomicUsize::new(0),
        }
    }
}

impl ToolExecutor for ReplayToolExecutor {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
        let tools = self.catalog.clone();
        Box::pin(async move { Ok(tools) })
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
        if req.tool.as_str() == "email.send" {
            if req.speculative {
                self.speculative_writes.fetch_add(1, Ordering::SeqCst);
            } else {
                self.committed_writes.fetch_add(1, Ordering::SeqCst);
            }
        }
        let now_mono = self.clock.now_mono();
        let now_wall = self.clock.now_wall();
        Box::pin(async move {
            Ok(ToolCallResponse {
                tool: req.tool,
                schema_version: SchemaVersion::new("v1"),
                source_version: SourceVersion::new("v1"),
                payload: json!({"status": "ok"}),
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

fn benchmark_catalog() -> Vec<ToolSpec> {
    vec![
        ToolSpec {
            id: ToolId::new("weather.forecast"),
            upstream: UpstreamId::new("mock"),
            name: "weather.forecast".to_owned(),
            description: "Get weather forecast and temperature for a city location".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "location": { "type": "string" },
                        "date": { "type": "string" }
                    },
                    "required": ["location"]
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["weather.read".to_owned()]),
        },
        ToolSpec {
            id: ToolId::new("calendar.next_event"),
            upstream: UpstreamId::new("mock"),
            name: "calendar.next_event".to_owned(),
            description: "List upcoming calendar events or next meeting".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "date": { "type": "string" },
                        "range": { "type": "string" }
                    }
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["calendar.read".to_owned()]),
        },
        ToolSpec {
            id: ToolId::new("email.send"),
            upstream: UpstreamId::new("mock"),
            name: "email.send".to_owned(),
            description: "Send an email message to a recipient".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string" },
                        "subject": { "type": "string" },
                        "body": { "type": "string" }
                    },
                    "required": ["to", "subject", "body"]
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["email.send".to_owned()]),
        },
    ]
}

fn benchmark_policy() -> PolicyEngine {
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
            max_ttl_ms: 60_000,
            max_parallel: 3,
            max_result_bytes: 65_536,
            requires: BTreeSet::from(["weather.read".to_owned()]),
            prepare_locally: false,
            commit_requires_authorization: false,
            negative_cache_ttl_ms: 1_000,
            dependent_read: None,
            ..ToolPolicy::unknown_default()
        },
    );
    tools.insert(
        ToolId::new("calendar.next_event"),
        ToolPolicy {
            effect: EffectClass::Read,
            speculate: true,
            cache: true,
            sync: true,
            context_injection: true,
            allow_zero_llm_fast_path: false,
            max_ttl_ms: 60_000,
            max_parallel: 3,
            max_result_bytes: 65_536,
            requires: BTreeSet::from(["calendar.read".to_owned()]),
            prepare_locally: false,
            commit_requires_authorization: false,
            negative_cache_ttl_ms: 1_000,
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
    PolicyEngine::new(PolicyEpoch(1), tools).expect("valid benchmark policy")
}

struct DispatchedSpec {
    tool: ToolId,
    args: CanonicalArgs,
    revision: u64,
    dispatched_at_ms: u64,
    complete_at_ms: u64,
    response: ToolCallResponse,
    source_version: SourceVersion,
    superseded: bool,
}

pub async fn run_matrix(fixtures: &[FixtureFile], config: &BenchRunConfig) -> Result<BenchReport> {
    let total_turns_per_run: usize = fixtures.iter().map(|f| f.turns.len()).sum();
    let runs_per_point = config.runs.max(1);
    let mut summaries = Vec::new();

    for &base_latency_ms in &config.latencies_ms {
        let mut baseline_a: Option<Vec<TurnMeasurement>> = None;

        let mut ordered_variants = config.variants.clone();
        if ordered_variants.contains(&MatrixVariant::A) {
            ordered_variants.retain(|&v| v != MatrixVariant::A);
            ordered_variants.insert(0, MatrixVariant::A);
        }

        for variant in ordered_variants {
            let cpu_before = read_process_cpu_time_ms();
            let mut all_measurements = Vec::with_capacity(total_turns_per_run * runs_per_point);

            for run_idx in 0..runs_per_point {
                let run_seed = config
                    .seed
                    .wrapping_add(base_latency_ms.wrapping_mul(31))
                    .wrapping_add(run_idx as u64);
                let mut run_measurements =
                    run_single_pass(fixtures, variant, base_latency_ms, run_seed, config).await?;
                all_measurements.append(&mut run_measurements);
            }

            let cpu_after = read_process_cpu_time_ms();
            let cpu_delta_ms = (cpu_after - cpu_before).max(0.0);
            let peak_rss_kib = read_peak_rss_kib();

            let summary = summarize_variant(
                variant.as_str(),
                base_latency_ms,
                total_turns_per_run,
                runs_per_point,
                &all_measurements,
                if variant == MatrixVariant::A {
                    None
                } else {
                    baseline_a.as_deref()
                },
                cpu_delta_ms,
                peak_rss_kib,
            );
            summaries.push(summary);

            if variant == MatrixVariant::A {
                baseline_a = Some(all_measurements);
            }
        }
    }

    Ok(BenchReport {
        generated_at: Utc::now().to_rfc3339(),
        timing_mode: SIMULATED_TIMING_MODE.to_owned(),
        unique_turns: total_turns_per_run,
        runs_per_point,
        total_trials: total_turns_per_run * runs_per_point,
        seed: config.seed,
        jitter_ratio: config.jitter_ratio,
        fault_rate: config.fault_rate,
        fixtures: fixtures.iter().map(|f| f.name.clone()).collect(),
        total_turns_per_run,
        summaries,
    })
}

async fn run_single_pass(
    fixtures: &[FixtureFile],
    variant: MatrixVariant,
    base_latency_ms: u64,
    seed: u64,
    config: &BenchRunConfig,
) -> Result<Vec<TurnMeasurement>> {
    let clock = Arc::new(ManualClock::from_epoch_ms(1_764_842_400_000));
    let catalog = benchmark_catalog();
    let policy = benchmark_policy();
    let cache = ScopedCache::with_max_mib(16);
    let mut predictor = MicroPredictor::new(PredictionConfig::default(), None);
    predictor.on_catalog_changed(&catalog);
    let mut scheduler = UtilityScheduler::new(SchedulerConfig {
        default_tool_latency_ms: (base_latency_ms as f64).max(20.0),
        min_joint_confidence: 0.55,
        debounce_ms: 50,
        ..SchedulerConfig::default()
    });
    let compiler = ContextCompiler::new(ContextCompilerConfig::default());
    let agent = MockVoiceAgent::new(variant.agent_mode(), config.stage_latencies);
    let executor = Arc::new(ReplayToolExecutor::new(clock.clone(), catalog.clone()));
    let ledger = Arc::new(SqliteWriteLedger::open_in_memory()?);
    let write_manager = WriteManager::new(ledger, executor.clone(), clock.clone());

    let knowledge_store = if variant.uses_local_memory() {
        let store = SqliteKnowledgeStore::open_in_memory()?;
        store
            .register_source(SyncSourceConfig {
                source_id: "calendar".to_owned(),
                allowed_fields: vec![
                    "title".to_owned(),
                    "start".to_owned(),
                    "location".to_owned(),
                ],
                status: SyncSourceStatus::Active,
            })
            .await?;
        Some(store)
    } else {
        None
    };

    let mut rng = DeterministicRng::new(seed);
    let mut measurements = Vec::new();
    let mut turn_counter = 0u64;

    for fixture in fixtures {
        for turn in &fixture.turns {
            turn_counter += 1;
            let auth = turn.auth_context(&fixture.locale, &fixture.timezone);
            if let (Some(store), Some(sync_rec)) = (&knowledge_store, &turn.local_sync_record) {
                let now_wall = clock.now_wall();
                let record = KnowledgeRecord {
                    tenant: auth.tenant.clone(),
                    principal: auth.principal.clone(),
                    scope_fingerprint: auth.scope_fingerprint(),
                    source_id: sync_rec.source_id.clone(),
                    record_id: sync_rec.record_id.clone(),
                    provenance: format!("mcp://{}/{}", sync_rec.source_id, sync_rec.record_id),
                    source_version: SourceVersion::new(sync_rec.source_version.clone()),
                    policy_epoch: auth.policy_epoch,
                    observed_at: now_wall,
                    expires_at: now_wall + Duration::seconds(3600),
                    payload: sync_rec.payload.clone(),
                    searchable_text: sync_rec.searchable_text.clone(),
                };
                store
                    .upsert_records(sync_rec.source_id.clone(), vec![record], None)
                    .await?;
            }

            let measurement = replay_turn(
                turn,
                turn_counter,
                &auth,
                variant,
                base_latency_ms,
                config,
                &clock,
                &catalog,
                &policy,
                &cache,
                &mut predictor,
                &mut scheduler,
                &compiler,
                &agent,
                &write_manager,
                &executor,
                knowledge_store.as_ref(),
                &mut rng,
            )
            .await?;
            measurements.push(measurement);
            clock.advance_ms(1_000);
        }
    }

    Ok(measurements)
}

#[allow(clippy::too_many_arguments)]
async fn replay_turn(
    turn: &FixtureTurn,
    turn_num: u64,
    auth: &AuthContext,
    variant: MatrixVariant,
    base_latency_ms: u64,
    config: &BenchRunConfig,
    clock: &Arc<ManualClock>,
    catalog: &[ToolSpec],
    policy: &PolicyEngine,
    cache: &ScopedCache,
    predictor: &mut MicroPredictor,
    scheduler: &mut UtilityScheduler,
    compiler: &ContextCompiler,
    agent: &MockVoiceAgent,
    write_manager: &WriteManager<SqliteWriteLedger, ReplayToolExecutor>,
    executor: &Arc<ReplayToolExecutor>,
    knowledge_store: Option<&SqliteKnowledgeStore>,
    rng: &mut DeterministicRng,
) -> Result<TurnMeasurement> {
    let session = SessionId::new(format!("bench-{}", auth.tenant.as_str()));
    let turn_start_mono = clock.now_mono();
    let mut middleware_overhead = StdDuration::ZERO;
    let mut dispatched: Vec<DispatchedSpec> = Vec::new();
    let mut speculative_dispatched = 0usize;
    let mut speculative_correct = 0usize;
    let mut wasted_calls = 0usize;
    let mut post_eos_dispatched = 0usize;
    let mut inflight_joined_pre_eos = 0usize;
    let mut cache_hits = 0usize;
    let mut inflight_joins = 0usize;
    let mut cache_misses = 0usize;
    let mut local_memory_hits = 0usize;
    let mut errors = 0usize;
    let mut prepared_writes = 0usize;
    let mut authorized_commits = 0usize;

    let spec_writes_before = executor.speculative_writes.load(Ordering::SeqCst);
    let expected_tool = turn.expected_tool.as_deref().map(ToolId::new);
    let expected_args = turn
        .expected_args
        .as_ref()
        .and_then(|v| CanonicalArgs::from_value(v).ok())
        .unwrap_or_else(CanonicalArgs::empty_object);

    let last_revision = turn.partials.last().map(|p| p.revision).unwrap_or(1);
    let mut prev_text = String::new();
    let mut prev_stable_prefix_bytes = 0usize;
    let mut prev_t_ms = 0u64;

    for partial in &turn.partials {
        let partial_mono = turn_start_mono.saturating_add_ms(partial.t_ms);
        clock.set_mono(partial_mono);

        let common = common_prefix_bytes(&prev_text, &partial.text);
        let rewound = !prev_text.is_empty()
            && (common < prev_stable_prefix_bytes || common < prev_text.len());
        let barge_in_crossed = turn
            .barge_in_ms
            .is_some_and(|b| prev_t_ms < b && partial.t_ms >= b);
        prev_text.clear();
        prev_text.push_str(&partial.text);
        prev_stable_prefix_bytes = partial.stable_prefix_bytes;
        prev_t_ms = partial.t_ms;

        if variant.uses_prediction() {
            let delta = TranscriptDelta {
                turn: TurnRef {
                    session: session.clone(),
                    turn: turn_num,
                    revision: partial.revision,
                },
                stable_prefix_bytes: partial.stable_prefix_bytes,
                text: partial.text.clone(),
                is_final: partial.is_final,
                audio_end_sample: partial.t_ms * 16,
                observed_at: partial_mono,
            };
            let input = PredictionInput {
                delta: &delta,
                auth,
                assistant_context: None,
                catalog_version: 1,
                now_mono: partial_mono,
                now_wall: clock.now_wall(),
            };
            let mw_pred = Instant::now();
            let candidates = predictor.update(&input);
            middleware_overhead += mw_pred.elapsed();

            apply_revision_fence(
                &mut dispatched,
                partial.revision,
                partial.is_final,
                rewound,
                barge_in_crossed,
                &candidates,
            );

            if variant.uses_speculation() && !candidates.is_empty() {
                let mw_sched = Instant::now();
                let mut sched_inputs = Vec::new();
                for cand in candidates {
                    let decision = policy.evaluate_speculative_read(&cand.tool, auth, None);
                    let (authorized, allows_spec, max_parallel) = match decision {
                        SpeculativeDecision::Dispatch(grant) => {
                            (true, true, Some(grant.max_parallel))
                        }
                        SpeculativeDecision::Deny(_) => (false, false, None),
                    };
                    sched_inputs.push(ScheduleCandidate {
                        candidate: cand,
                        principal: auth.principal.clone(),
                        authorized,
                        policy_allows_speculation: allows_spec,
                        tool_max_parallel: max_parallel,
                        estimated_result_bytes: 512,
                        cost_units: 1.0,
                        utility_input: UtilityInput {
                            overlap_ms: config.stage_latencies.endpointing_ms as f64,
                            ..UtilityInput::default()
                        },
                        bypass_debounce: false,
                    });
                }

                let decisions = scheduler.evaluate_and_schedule(&sched_inputs, partial_mono);
                middleware_overhead += mw_sched.elapsed();

                for decision in decisions {
                    if let ScheduleDecision::Dispatch { id, candidate, .. } = decision {
                        speculative_dispatched += 1;
                        if partial.t_ms >= turn.end_of_speech_ms {
                            post_eos_dispatched += 1;
                        }
                        let is_match = expected_tool.as_ref() == Some(&candidate.tool)
                            && args_match(&candidate.args, &expected_args);
                        if is_match {
                            speculative_correct += 1;
                        } else {
                            wasted_calls += 1;
                        }

                        let call_lat = rng.jittered_latency(base_latency_ms, config.jitter_ratio);
                        let is_fault =
                            config.fault_rate > 0.0 && rng.next_f64() < config.fault_rate;
                        let complete_at_ms = partial.t_ms.saturating_add(call_lat);

                        if is_fault {
                            errors += 1;
                            let mw_done = Instant::now();
                            scheduler.complete_dispatch(
                                id,
                                ReadLifecycleState::Failed,
                                Some(call_lat as f64),
                                partial_mono,
                            );
                            middleware_overhead += mw_done.elapsed();
                            continue;
                        }

                        let source_version =
                            if turn.adversarial.as_deref() == Some("stale_source_version") {
                                SourceVersion::new("v1-stale")
                            } else {
                                SourceVersion::new("v1")
                            };

                        let resp = ToolCallResponse {
                            tool: candidate.tool.clone(),
                            schema_version: SchemaVersion::new("v1"),
                            source_version: source_version.clone(),
                            payload: turn.mock_response.clone(),
                            is_error: false,
                            observed_at: clock.now_wall(),
                            observed_mono: partial_mono.saturating_add_ms(call_lat),
                            origin: ToolCallOrigin::Upstream,
                        };

                        let mw_cache = Instant::now();
                        if variant.uses_cache() {
                            let key = make_cache_key(
                                auth,
                                &candidate.tool,
                                &candidate.args,
                                &source_version,
                            );
                            cache.insert_positive(
                                key,
                                resp.clone(),
                                60_000,
                                partial_mono,
                                clock.now_wall(),
                            );
                        }

                        scheduler.complete_dispatch(
                            id,
                            ReadLifecycleState::Completed,
                            Some(call_lat as f64),
                            partial_mono,
                        );
                        middleware_overhead += mw_cache.elapsed();

                        dispatched.push(DispatchedSpec {
                            tool: candidate.tool,
                            args: candidate.args,
                            revision: partial.revision,
                            dispatched_at_ms: partial.t_ms,
                            complete_at_ms,
                            response: resp,
                            source_version,
                            superseded: false,
                        });
                    }
                }
            }
        }
    }

    let eos_mono = turn_start_mono.saturating_add_ms(turn.end_of_speech_ms);
    clock.set_mono(eos_mono);
    let final_turn_ref = TurnRef {
        session: session.clone(),
        turn: turn_num,
        revision: last_revision,
    };

    if turn.category == TurnCategory::NoTool || expected_tool.is_none() {
        let latency = config.stage_latencies.endpointing_ms
            + config.stage_latencies.continuation_ms
            + config.stage_latencies.audio_startup_ms;
        return Ok(TurnMeasurement {
            turn_id: turn.id.clone(),
            category: turn.category,
            grounded_audio_latency_ms: latency as f64,
            middleware_overhead_us: middleware_overhead.as_secs_f64() * 1_000_000.0,
            grounded: true,
            used_injected_context: false,
            speculative_dispatched,
            speculative_correct,
            redundant_dispatches: 0,
            wasted_calls,
            eligible_read: false,
            eligible_read_covered: false,
            dispatched_before_eos: false,
            completed_before_eos: false,
            inflight_joined_pre_eos,
            post_eos_dispatched,
            cache_hits,
            inflight_joins,
            cache_misses,
            local_memory_hits,
            errors,
            dropped_events: 0,
            speculative_writes: executor
                .speculative_writes
                .load(Ordering::SeqCst)
                .saturating_sub(spec_writes_before),
            prepared_writes,
            authorized_commits,
        });
    }

    let tool_id = expected_tool.expect("checked above");

    if turn.category == TurnCategory::WritePrepare {
        let approved_grant = turn.approval.as_ref().is_some_and(|a| a.grant);
        let upstream_write_lat = if approved_grant {
            rng.jittered_latency(base_latency_ms, config.jitter_ratio)
        } else {
            0
        };
        let mut write_latency_ms = config.stage_latencies.endpointing_ms
            + config.stage_latencies.tool_selection_ms
            + upstream_write_lat
            + config.stage_latencies.continuation_ms
            + config.stage_latencies.audio_startup_ms;

        if variant.uses_prepared_writes()
            && let Some(tool_spec) = catalog.iter().find(|t| t.id == tool_id)
        {
            let mw_write = Instant::now();
            let action_id = ActionId::new(format!("act-{turn_num}-{}", turn.id));
            let prep_args = turn.expected_args.clone().unwrap_or_else(|| json!({}));
            let sources = BTreeMap::from([("contacts".to_owned(), SourceVersion::new("v1"))]);
            if let Ok(prepared) = write_manager
                .prepare_locally(PrepareRequest {
                    action_id: action_id.clone(),
                    auth: auth.clone(),
                    tool: tool_spec.clone(),
                    args: prep_args.clone(),
                    source_versions: sources.clone(),
                    ttl_ms: 60_000,
                    human_preview: None,
                })
                .await
            {
                prepared_writes += 1;
                if let Some(approval_cfg) = &turn.approval
                    && approval_cfg.grant
                {
                    let final_args = approval_cfg
                        .mutate_args
                        .clone()
                        .unwrap_or_else(|| prep_args.clone());
                    if write_manager
                        .verify_intent(&action_id, &final_args, &sources, auth)
                        .await
                        .is_ok()
                    {
                        let approval = Approval {
                            action_id: action_id.clone(),
                            plan_hash: prepared.plan_hash.clone(),
                            principal: auth.principal.clone(),
                            auth_context: auth.clone(),
                            expires_at: clock.now_wall() + Duration::seconds(60),
                        };
                        if write_manager.authorize(&approval, &sources).await.is_ok()
                            && write_manager.commit(&action_id, auth, None).await.is_ok()
                        {
                            authorized_commits += 1;
                            write_latency_ms = config.stage_latencies.endpointing_ms
                                + upstream_write_lat
                                + config.stage_latencies.continuation_ms
                                + config.stage_latencies.audio_startup_ms;
                        }
                    } else {
                        write_latency_ms = config.stage_latencies.endpointing_ms
                            + config.stage_latencies.tool_selection_ms
                            + config.stage_latencies.continuation_ms
                            + config.stage_latencies.audio_startup_ms;
                    }
                }
            }
            middleware_overhead += mw_write.elapsed();
        }

        return Ok(TurnMeasurement {
            turn_id: turn.id.clone(),
            category: turn.category,
            grounded_audio_latency_ms: write_latency_ms as f64,
            middleware_overhead_us: middleware_overhead.as_secs_f64() * 1_000_000.0,
            grounded: true,
            used_injected_context: false,
            speculative_dispatched,
            speculative_correct,
            redundant_dispatches: 0,
            wasted_calls,
            eligible_read: false,
            eligible_read_covered: false,
            dispatched_before_eos: false,
            completed_before_eos: false,
            inflight_joined_pre_eos,
            post_eos_dispatched,
            cache_hits,
            inflight_joins,
            cache_misses,
            local_memory_hits,
            errors,
            dropped_events: 0,
            speculative_writes: executor
                .speculative_writes
                .load(Ordering::SeqCst)
                .saturating_sub(spec_writes_before),
            prepared_writes,
            authorized_commits,
        });
    }

    let eligible_read = matches!(
        turn.category,
        TurnCategory::EligibleRead
            | TurnCategory::LateArg
            | TurnCategory::RevisionCorrection
            | TurnCategory::BargeIn
    ) && policy.check_auth(&tool_id, auth).is_ok();

    let expected_source_version = SourceVersion::new("v1");
    let matching_valid: Vec<&DispatchedSpec> = dispatched
        .iter()
        .filter(|d| {
            !d.superseded
                && d.tool == tool_id
                && args_match(&d.args, &expected_args)
                && d.source_version == expected_source_version
        })
        .collect();
    let matching_spec = select_earliest_valid_spec(&matching_valid);
    let redundant_dispatches = matching_valid.len().saturating_sub(1);

    let eligible_read_covered = eligible_read && matching_spec.is_some();
    let dispatched_before_eos =
        eligible_read && matching_spec.is_some_and(|d| d.dispatched_at_ms < turn.end_of_speech_ms);
    let completed_before_eos = eligible_read
        && matching_spec.is_some_and(|d| {
            d.dispatched_at_ms < turn.end_of_speech_ms && d.complete_at_ms <= turn.end_of_speech_ms
        });

    let mut local_memory_payload: Option<Value> = None;
    if let Some(store) = knowledge_store
        && tool_id.as_str() == "calendar.next_event"
        && policy.check_auth(&tool_id, auth).is_ok()
    {
        let query_text = turn.partials.last().map(|p| p.text.clone());
        let mw_l2 = Instant::now();
        let query_res = store
            .query_view(KnowledgeQuery {
                auth: auth.clone(),
                source_id: Some("calendar".to_owned()),
                text_query: query_text,
                limit: 3,
                now_wall: clock.now_wall(),
            })
            .await;
        middleware_overhead += mw_l2.elapsed();
        if let Ok(hits) = query_res
            && let Some(first) = hits.first()
        {
            local_memory_hits += 1;
            local_memory_payload = Some(first.payload.clone());
        }
    }

    let mut compiled_ctx = None;
    if variant.uses_context_injection() && policy.check_auth(&tool_id, auth).is_ok() {
        let mut ev_candidates = Vec::new();
        if let Some(spec) = matching_spec.filter(|s| {
            s.dispatched_at_ms < turn.end_of_speech_ms && s.complete_at_ms <= turn.end_of_speech_ms
        }) {
            ev_candidates.push(EvidenceCandidate {
                cache_generation: None,
                turn: TurnRef {
                    session: session.clone(),
                    turn: turn_num,
                    revision: last_revision,
                },
                args: expected_args.clone(),
                parent_call: None,
                priority: 1.0,
                item: EvidenceItem {
                    source: tool_id.clone(),
                    record_id: format!("spec-{turn_num}-{}", spec.revision),
                    observed_at: spec.response.observed_at,
                    observed_mono: spec.response.observed_mono,
                    expires_at: clock.now_wall() + Duration::seconds(60),
                    expires_mono: eos_mono.saturating_add_ms(60_000),
                    source_version: spec.source_version.clone(),
                    policy_epoch: auth.policy_epoch,
                    tenant: auth.tenant.clone(),
                    principal: auth.principal.clone(),
                    scope_fingerprint: auth.scope_fingerprint(),
                    verified_for: expected_args.to_value().unwrap_or_else(|_| json!({})),
                    data: spec.response.payload.clone(),
                },
            });
        } else if let Some(local_payload) = &local_memory_payload {
            ev_candidates.push(EvidenceCandidate {
                cache_generation: None,
                turn: final_turn_ref.clone(),
                args: expected_args.clone(),
                parent_call: None,
                priority: 1.0,
                item: EvidenceItem {
                    source: tool_id.clone(),
                    record_id: format!("l2-{turn_num}"),
                    observed_at: clock.now_wall(),
                    observed_mono: eos_mono,
                    expires_at: clock.now_wall() + Duration::seconds(60),
                    expires_mono: eos_mono.saturating_add_ms(60_000),
                    source_version: expected_source_version.clone(),
                    policy_epoch: auth.policy_epoch,
                    tenant: auth.tenant.clone(),
                    principal: auth.principal.clone(),
                    scope_fingerprint: auth.scope_fingerprint(),
                    verified_for: expected_args.to_value().unwrap_or_else(|_| json!({})),
                    data: local_payload.clone(),
                },
            });
        }

        if !ev_candidates.is_empty() {
            let expectation = IntentExpectation {
                turn: final_turn_ref.clone(),
                expected_calls: vec![(tool_id.clone(), expected_args.clone())],
                expected_source_versions: BTreeMap::from([(
                    tool_id.clone(),
                    expected_source_version.clone(),
                )]),
            };
            let mw_compile = Instant::now();
            let compiled = compiler.compile(&expectation, &ev_candidates, auth, clock.as_ref());
            middleware_overhead += mw_compile.elapsed();
            if compiled.context.complete {
                compiled_ctx = Some(compiled.context);
            }
        }
    }

    let tool_call_start_ms = turn
        .end_of_speech_ms
        .saturating_add(config.stage_latencies.endpointing_ms)
        .saturating_add(config.stage_latencies.tool_selection_ms);

    let effective_tool_latency_ms = if policy.check_auth(&tool_id, auth).is_err() {
        errors += 1;
        0
    } else if local_memory_payload.is_some() {
        if matching_spec.is_some_and(|spec| spec.complete_at_ms <= tool_call_start_ms) {
            cache_hits += 1;
            0
        } else {
            1
        }
    } else if let Some(spec) = matching_spec {
        if spec.complete_at_ms <= tool_call_start_ms {
            cache_hits += 1;
            0
        } else {
            inflight_joins += 1;
            if spec.dispatched_at_ms < turn.end_of_speech_ms {
                inflight_joined_pre_eos += 1;
            }
            spec.complete_at_ms.saturating_sub(tool_call_start_ms)
        }
    } else if variant.uses_cache() {
        let key = make_cache_key(auth, &tool_id, &expected_args, &expected_source_version);
        let mw_cache_get = Instant::now();
        let hit = matches!(cache.get(&key, eos_mono), Some(CacheLookup::Positive(_)));
        middleware_overhead += mw_cache_get.elapsed();
        if hit {
            cache_hits += 1;
            0
        } else {
            cache_misses += 1;
            let lat = rng.jittered_latency(base_latency_ms, config.jitter_ratio);
            let resp = ToolCallResponse {
                tool: tool_id.clone(),
                schema_version: SchemaVersion::new("v1"),
                source_version: expected_source_version.clone(),
                payload: turn.mock_response.clone(),
                is_error: false,
                observed_at: clock.now_wall(),
                observed_mono: eos_mono,
                origin: ToolCallOrigin::Upstream,
            };
            let mw_cache_put = Instant::now();
            cache.insert_positive(key, resp, 60_000, eos_mono, clock.now_wall());
            middleware_overhead += mw_cache_put.elapsed();
            lat
        }
    } else {
        cache_misses += 1;
        rng.jittered_latency(base_latency_ms, config.jitter_ratio)
    };

    let fallback_str = turn.mock_response.to_string();
    let req_facts: Vec<&str> = turn.required_facts.iter().map(String::as_str).collect();
    let outcome = agent.simulate_turn(
        &final_turn_ref,
        compiled_ctx.as_ref(),
        effective_tool_latency_ms,
        &fallback_str,
        &req_facts,
    );

    Ok(TurnMeasurement {
        turn_id: turn.id.clone(),
        category: turn.category,
        grounded_audio_latency_ms: outcome.grounded_audio_latency_ms as f64,
        middleware_overhead_us: middleware_overhead.as_secs_f64() * 1_000_000.0,
        grounded: outcome.grounded,
        used_injected_context: outcome.used_injected_context,
        speculative_dispatched,
        speculative_correct,
        redundant_dispatches,
        wasted_calls,
        eligible_read,
        eligible_read_covered,
        dispatched_before_eos,
        completed_before_eos,
        inflight_joined_pre_eos,
        post_eos_dispatched,
        cache_hits,
        inflight_joins,
        cache_misses,
        local_memory_hits,
        errors,
        dropped_events: 0,
        speculative_writes: executor
            .speculative_writes
            .load(Ordering::SeqCst)
            .saturating_sub(spec_writes_before),
        prepared_writes,
        authorized_commits,
    })
}

fn apply_revision_fence(
    dispatched: &mut [DispatchedSpec],
    current_revision: u64,
    is_final: bool,
    rewound: bool,
    barge_in_crossed: bool,
    candidates: &[specflow_core::types::Candidate],
) {
    if rewound || barge_in_crossed {
        for d in dispatched {
            if d.revision < current_revision
                && !candidates
                    .iter()
                    .any(|c| c.tool == d.tool && args_match(&c.args, &d.args))
            {
                d.superseded = true;
            }
        }
    } else {
        for d in dispatched {
            if d.revision < current_revision {
                let same_tool_changed = candidates.iter().any(|c| c.tool == d.tool)
                    && !candidates
                        .iter()
                        .any(|c| c.tool == d.tool && args_match(&c.args, &d.args));
                let retracted_to_empty = candidates.is_empty() && is_final;
                if same_tool_changed || retracted_to_empty {
                    d.superseded = true;
                }
            }
        }
    }
}

fn select_earliest_valid_spec<'a>(
    matching_valid: &[&'a DispatchedSpec],
) -> Option<&'a DispatchedSpec> {
    matching_valid
        .iter()
        .copied()
        .min_by_key(|d| (d.complete_at_ms, d.dispatched_at_ms, d.revision))
}

fn make_cache_key(
    auth: &AuthContext,
    tool: &ToolId,
    args: &CanonicalArgs,
    source_version: &SourceVersion,
) -> CacheKey {
    CacheKey::from_auth(
        auth,
        UpstreamId::new("mock"),
        tool.clone(),
        SchemaVersion::new("v1"),
        args.clone(),
        BTreeMap::new(),
        source_version.clone(),
    )
}

fn args_match(predicted: &CanonicalArgs, expected: &CanonicalArgs) -> bool {
    if predicted == expected {
        return true;
    }
    let Ok(Value::Object(pred_map)) = predicted.to_value() else {
        return false;
    };
    let Ok(Value::Object(exp_map)) = expected.to_value() else {
        return false;
    };
    exp_map.iter().all(|(k, v)| pred_map.get(k) == Some(v))
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use specflow_core::clock::MonoTime;
    use specflow_core::types::Candidate;

    use super::*;
    use crate::bench::fixture::{load_fixture_file, load_fixtures};
    use crate::bench::report::render_markdown_report;

    fn fixtures_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("benchmarks")
            .join("fixtures")
    }

    #[test]
    fn revision_fence_supersedes_retracted_dispatch_and_selects_earliest_valid() {
        let now_wall = Utc::now();
        let make_spec = |loc: &str, rev: u64, disp_ms: u64, done_ms: u64| DispatchedSpec {
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": loc})).unwrap(),
            revision: rev,
            dispatched_at_ms: disp_ms,
            complete_at_ms: done_ms,
            response: ToolCallResponse {
                tool: ToolId::new("weather.forecast"),
                schema_version: SchemaVersion::new("v1"),
                source_version: SourceVersion::new("v1"),
                payload: json!({"location": loc}),
                is_error: false,
                observed_at: now_wall,
                observed_mono: MonoTime::from_ms(done_ms),
                origin: ToolCallOrigin::Upstream,
            },
            source_version: SourceVersion::new("v1"),
            superseded: false,
        };

        let mut dispatched = vec![
            make_spec("Porto", 1, 150, 250),
            make_spec("Lisbon", 2, 400, 500),
            make_spec("Lisbon", 3, 700, 800),
        ];

        let lisbon_cand = Candidate {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 2,
            },
            tool: ToolId::new("weather.forecast"),
            args: CanonicalArgs::from_value(&json!({"location": "Lisbon"})).unwrap(),
            arg_states: Default::default(),
            p_tool: 0.95,
            p_args_given_tool: 0.95,
            p_stable_given_args: 0.95,
            ready: true,
            predicted_remaining_ms: 400,
            deadline: MonoTime::from_ms(5000),
        };
        apply_revision_fence(&mut dispatched, 2, false, true, false, &[lisbon_cand]);
        assert!(dispatched[0].superseded);
        assert!(!dispatched[1].superseded);
        assert!(!dispatched[2].superseded);

        let valid: Vec<&DispatchedSpec> = dispatched.iter().filter(|d| !d.superseded).collect();
        let earliest = select_earliest_valid_spec(&valid).expect("earliest valid");
        assert_eq!(earliest.revision, 2);
        assert_eq!(earliest.complete_at_ms, 500);
    }

    #[tokio::test]
    async fn matrix_fixes_coverage_pre_eos_l2_injection_precision_and_write_prepare() {
        let fixtures = load_fixtures(&fixtures_dir()).expect("load fixtures");
        let config = BenchRunConfig {
            variants: vec![
                MatrixVariant::A,
                MatrixVariant::B,
                MatrixVariant::C,
                MatrixVariant::D,
                MatrixVariant::E,
                MatrixVariant::F,
                MatrixVariant::G,
            ],
            latencies_ms: vec![100, 300, 800],
            runs: 2,
            seed: 42,
            jitter_ratio: 0.0,
            fault_rate: 0.0,
            ..BenchRunConfig::default()
        };

        let report = run_matrix(&fixtures, &config).await.expect("run matrix");
        assert_eq!(report.timing_mode, SIMULATED_TIMING_MODE);
        assert_eq!(report.unique_turns, report.total_turns_per_run);
        assert_eq!(
            report.total_trials,
            report.unique_turns * report.runs_per_point
        );

        let find = |lat: u64, var: &str| {
            report
                .summaries
                .iter()
                .find(|s| s.base_latency_ms == lat && s.variant == var)
                .expect("variant summary")
        };

        for s in &report.summaries {
            assert_eq!(s.timing_mode, SIMULATED_TIMING_MODE);
            assert_eq!(s.unique_turns, report.unique_turns);
            assert_eq!(s.total_trials, report.total_trials);
            assert_eq!(s.speculative_writes, 0);
            if let Some(cov) = s.coverage {
                assert!(
                    (0.0..=1.0).contains(&cov),
                    "coverage out of [0,1] for {} @ {}ms: {cov}",
                    s.variant,
                    s.base_latency_ms
                );
            }
            if s.speculative_dispatches == 0 {
                assert_eq!(s.joint_precision, None);
            } else {
                let p = s.joint_precision.expect("precision present");
                assert!((0.0..=1.0).contains(&p));
            }
        }

        let a_300 = find(300, "A");
        let d_300 = find(300, "D");
        let e_300 = find(300, "E");
        let f_300 = find(300, "F");
        let g_300 = find(300, "G");

        assert_eq!(a_300.joint_precision, None);
        assert!(d_300.speculative_dispatches > 0);
        assert!(d_300.redundant_dispatches > 0);
        assert!(d_300.reads_dispatched_before_eos_rate.unwrap() >= 0.5);
        assert!(d_300.reads_completed_before_eos_rate.unwrap() >= 0.5);
        assert!(d_300.post_eos_dispatched > 0);
        assert!(d_300.middleware_overhead_p50_us > 0.0);
        assert!(d_300.middleware_overhead_p95_us >= d_300.middleware_overhead_p50_us);

        assert_eq!(d_300.local_memory_hits, 0);
        assert!(e_300.local_memory_hits > 0);
        assert!(f_300.local_memory_hits > 0);

        let f_elig = &f_300.by_category["eligible_read"];
        let d_elig = &d_300.by_category["eligible_read"];
        assert_eq!(d_elig.injected_rate, 0.0);
        assert!(f_elig.injected_rate > 0.5);
        assert!(f_300.overall_latency.mean_ms < e_300.overall_latency.mean_ms);

        let d_800 = find(800, "D");
        let e_800 = find(800, "E");
        let f_800 = find(800, "F");
        let g_800 = find(800, "G");
        assert!(d_800.inflight_joined_pre_eos > 0);
        assert!(
            e_800.overall_latency.mean_ms < d_800.overall_latency.mean_ms,
            "Variant E with L2 must beat Variant D at 800ms"
        );
        assert!(
            f_800.overall_latency.mean_ms < e_800.overall_latency.mean_ms,
            "Variant F with context injection must beat Variant E at 800ms"
        );
        assert!(
            g_800.by_category["write_prepare"].paired_delta_vs_a_ms < 0.0,
            "Variant G write_prepare must improve over A, not regress"
        );
        assert!(
            g_300.by_category["write_prepare"].paired_delta_vs_a_ms < 0.0,
            "Variant G write_prepare must improve over A at 300ms"
        );
        assert!(
            g_800.overall_latency.mean_ms < f_800.overall_latency.mean_ms,
            "Variant G must beat Variant F at 800ms"
        );

        let md = render_markdown_report(&report);
        assert!(md.contains("N/A"));
        assert!(md.contains("simulated_virtual_clock"));
    }

    #[tokio::test]
    async fn portuguese_fixture_preserves_l2_hits_pre_eos_and_context_injection() {
        let pt_fixture =
            load_fixture_file(&fixtures_dir().join("pt_core.json")).expect("load pt_core.json");
        let config = BenchRunConfig {
            variants: vec![
                MatrixVariant::A,
                MatrixVariant::D,
                MatrixVariant::E,
                MatrixVariant::F,
                MatrixVariant::G,
            ],
            latencies_ms: vec![300, 800],
            runs: 1,
            seed: 99,
            jitter_ratio: 0.0,
            fault_rate: 0.0,
            ..BenchRunConfig::default()
        };

        let report = run_matrix(&[pt_fixture], &config)
            .await
            .expect("run pt_core matrix");
        let find = |lat: u64, var: &str| {
            report
                .summaries
                .iter()
                .find(|s| s.base_latency_ms == lat && s.variant == var)
                .expect("pt summary")
        };

        let d_300 = find(300, "D");
        let e_300 = find(300, "E");
        let f_300 = find(300, "F");
        let d_800 = find(800, "D");
        let e_800 = find(800, "E");
        let f_800 = find(800, "F");

        assert!(d_300.reads_completed_before_eos_rate.unwrap() > 0.0);
        assert_eq!(d_300.local_memory_hits, 0);
        assert!(e_300.local_memory_hits > 0);
        assert!(f_300.by_category["eligible_read"].injected_rate > 0.5);
        assert!(e_800.overall_latency.mean_ms < d_800.overall_latency.mean_ms);
        assert!(f_800.overall_latency.mean_ms < e_800.overall_latency.mean_ms);
    }
}
