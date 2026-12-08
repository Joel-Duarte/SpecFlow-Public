use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::watch;

use crate::clock::MonoTime;
use crate::config::SpeculationPolicyProfile;
use crate::types::{
    Candidate, CanonicalArgs, PrincipalId, ReadLifecycleState, SessionId, ToolId, TurnRef,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DispatchId(pub u64);

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_parallel_tools: usize,
    pub max_calls_per_turn: usize,
    pub max_bytes_per_turn: usize,
    pub max_cost_units_per_turn: f64,
    pub min_joint_confidence: f32,
    pub default_tool_latency_ms: f64,
    pub latency_window_size: usize,
    pub dispatch_overhead_ms: f64,
    pub debounce_ms: u64,
    pub parallel_alternatives: bool,
    pub adaptive_mode: bool,
    pub negative_backoff_ms: u64,
    pub min_cancel_benefit_ms: f64,
    pub tool_bucket_capacity: f64,
    pub tool_bucket_refill_per_sec: f64,
    pub principal_bucket_capacity: f64,
    pub principal_bucket_refill_per_sec: f64,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            max_parallel_tools: 3,
            max_calls_per_turn: 4,
            max_bytes_per_turn: 256 * 1024,
            max_cost_units_per_turn: 10.0,
            min_joint_confidence: 0.85,
            default_tool_latency_ms: 250.0,
            latency_window_size: 64,
            dispatch_overhead_ms: 15.0,
            debounce_ms: 120,
            parallel_alternatives: false,
            adaptive_mode: false,
            negative_backoff_ms: 5_000,
            min_cancel_benefit_ms: 50.0,
            tool_bucket_capacity: 6.0,
            tool_bucket_refill_per_sec: 2.0,
            principal_bucket_capacity: 12.0,
            principal_bucket_refill_per_sec: 4.0,
        }
    }
}

impl SchedulerConfig {
    pub fn apply_profile(&mut self, profile: SpeculationPolicyProfile) {
        match profile {
            SpeculationPolicyProfile::Conservative => {
                self.max_calls_per_turn = 2;
                self.max_cost_units_per_turn = 4.0;
                self.debounce_ms = 150;
                self.min_joint_confidence = 0.75;
                self.parallel_alternatives = false;
                self.adaptive_mode = false;
            }
            SpeculationPolicyProfile::Balanced => {
                self.max_calls_per_turn = 4;
                self.max_cost_units_per_turn = 10.0;
                self.debounce_ms = 120;
                self.min_joint_confidence = 0.45;
                self.parallel_alternatives = true;
                self.adaptive_mode = false;
            }
            SpeculationPolicyProfile::Aggressive => {
                self.max_calls_per_turn = 12;
                self.max_cost_units_per_turn = 24.0;
                self.debounce_ms = 60;
                self.min_joint_confidence = 0.35;
                self.parallel_alternatives = true;
                self.adaptive_mode = false;
            }
            SpeculationPolicyProfile::Adaptive => {
                self.max_calls_per_turn = 10;
                self.max_cost_units_per_turn = 18.0;
                self.debounce_ms = 80;
                self.min_joint_confidence = 0.40;
                self.parallel_alternatives = true;
                self.adaptive_mode = true;
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UtilityInput {
    pub overlap_ms: f64,
    pub miss_cost_ms_equiv: f64,
    pub exec_cost_ms_equiv: f64,
    pub resource_penalty_ms_equiv: f64,
}

impl Default for UtilityInput {
    fn default() -> Self {
        Self {
            overlap_ms: 0.0,
            miss_cost_ms_equiv: 40.0,
            exec_cost_ms_equiv: 10.0,
            resource_penalty_ms_equiv: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UtilityScore {
    pub headroom_ms: f64,
    pub expected_latency_ms: f64,
    pub hidden_ms: f64,
    pub utility_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LatencySnapshot {
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub sample_count: usize,
}

#[derive(Debug, Clone)]
pub struct LatencyWindow {
    samples: VecDeque<f64>,
    capacity: usize,
}

impl LatencyWindow {
    pub fn new(capacity: usize) -> Self {
        Self {
            samples: VecDeque::with_capacity(capacity.max(1)),
            capacity: capacity.max(1),
        }
    }

    pub fn record(&mut self, latency_ms: f64) {
        if !latency_ms.is_finite() || latency_ms < 0.0 {
            return;
        }
        if self.samples.len() == self.capacity {
            self.samples.pop_front();
        }
        self.samples.push_back(latency_ms);
    }

    pub fn snapshot(&self) -> Option<LatencySnapshot> {
        if self.samples.is_empty() {
            return None;
        }
        let mut sorted: Vec<f64> = self.samples.iter().copied().collect();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let p50_ms = percentile(&sorted, 0.50);
        let p95_ms = percentile(&sorted, 0.95);
        Some(LatencySnapshot {
            p50_ms,
            p95_ms,
            sample_count: sorted.len(),
        })
    }
}

fn percentile(sorted: &[f64], q: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[derive(Debug, Clone)]
pub struct TokenBucket {
    capacity: f64,
    tokens: f64,
    refill_per_sec: f64,
    last_refill: MonoTime,
}

impl TokenBucket {
    pub fn new(capacity: f64, refill_per_sec: f64, now: MonoTime) -> Self {
        Self {
            capacity: capacity.max(0.0),
            tokens: capacity.max(0.0),
            refill_per_sec: refill_per_sec.max(0.0),
            last_refill: now,
        }
    }

    pub fn refill(&mut self, now: MonoTime) {
        let elapsed_ns = now.saturating_sub_ns(self.last_refill);
        if elapsed_ns == 0 {
            return;
        }
        let elapsed_secs = elapsed_ns as f64 / 1_000_000_000.0;
        self.tokens = (self.tokens + elapsed_secs * self.refill_per_sec).min(self.capacity);
        self.last_refill = now;
    }

    pub fn try_acquire(&mut self, cost: f64, now: MonoTime) -> bool {
        self.refill(now);
        if self.tokens + f64::EPSILON >= cost {
            self.tokens = (self.tokens - cost).max(0.0);
            true
        } else {
            false
        }
    }

    pub fn available(&mut self, now: MonoTime) -> f64 {
        self.refill(now);
        self.tokens
    }
}

#[derive(Debug, Clone)]
pub struct CancelHandle {
    flag: Arc<AtomicBool>,
    tx: Arc<watch::Sender<bool>>,
}

#[derive(Debug, Clone)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
    rx: watch::Receiver<bool>,
}

impl CancelHandle {
    pub fn new() -> (Self, CancelToken) {
        let flag = Arc::new(AtomicBool::new(false));
        let (tx, rx) = watch::channel(false);
        (
            Self {
                flag: Arc::clone(&flag),
                tx: Arc::new(tx),
            },
            CancelToken { flag, rx },
        )
    }

    pub fn cancel(&self) {
        if !self.flag.swap(true, Ordering::SeqCst) {
            let _ = self.tx.send(true);
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }
}

impl CancelToken {
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::SeqCst)
    }

    pub async fn cancelled(&mut self) {
        if self.is_cancelled() {
            return;
        }
        let _ = self.rx.wait_for(|&v| v).await;
    }
}

#[derive(Debug, Clone)]
pub struct ScheduleCandidate {
    pub candidate: Candidate,
    pub principal: PrincipalId,
    pub authorized: bool,
    pub policy_allows_speculation: bool,
    pub tool_max_parallel: Option<usize>,
    pub estimated_result_bytes: usize,
    pub cost_units: f64,
    pub utility_input: UtilityInput,
    pub bypass_debounce: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SkipReason {
    Unauthorized,
    PolicyDisallowed,
    ArgumentsNotReady,
    LowConfidence,
    DeadlinePassed,
    NegativeUtility,
    Debounced,
    DuplicateInTurn,
    NegativeCacheBackoff,
    GlobalParallelLimit,
    ToolParallelLimit,
    TurnCallLimit,
    TurnByteBudget,
    TurnCostBudget,
    ToolRateLimited,
    PrincipalRateLimited,
}

#[derive(Debug, Clone)]
pub enum ScheduleDecision {
    Dispatch {
        id: DispatchId,
        candidate: Candidate,
        utility: UtilityScore,
        cancel_token: CancelToken,
    },
    Skip {
        candidate: Candidate,
        reason: SkipReason,
        state: ReadLifecycleState,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct TurnKey {
    session: SessionId,
    turn: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DedupKey {
    session: SessionId,
    turn: u64,
    tool: ToolId,
    args: CanonicalArgs,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DispatchEvidence {
    Hypothesis,
    ConfirmedParent,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct DebounceKey {
    session: SessionId,
    turn: u64,
    tool: ToolId,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct NegativeCacheKey {
    tool: ToolId,
    args: CanonicalArgs,
}

#[derive(Debug, Default, Clone)]
struct TurnBudgetUsage {
    calls: usize,
    bytes: usize,
    cost_units: f64,
}

#[derive(Debug, Clone)]
struct TrackedDispatch {
    turn: TurnRef,
    tool: ToolId,
    args: CanonicalArgs,
    state: ReadLifecycleState,
    started_at: MonoTime,
    expected_latency_ms: f64,
    cancel_handle: CancelHandle,
}

#[derive(Debug)]
pub struct UtilityScheduler {
    config: SchedulerConfig,
    next_id: u64,
    latencies: HashMap<ToolId, LatencyWindow>,
    tool_buckets: HashMap<ToolId, TokenBucket>,
    principal_buckets: HashMap<PrincipalId, TokenBucket>,
    dispatches: HashMap<DispatchId, TrackedDispatch>,
    turn_usage: HashMap<TurnKey, TurnBudgetUsage>,
    turn_dedup: HashMap<DedupKey, DispatchEvidence>,
    debounce_times: HashMap<DebounceKey, MonoTime>,
    negative_cache: HashMap<NegativeCacheKey, MonoTime>,
    observed_overlap_ms: LatencyWindow,
    adaptive_hit_ewma: f64,
}

impl UtilityScheduler {
    pub fn new(config: SchedulerConfig) -> Self {
        Self {
            config,
            next_id: 1,
            latencies: HashMap::new(),
            tool_buckets: HashMap::new(),
            principal_buckets: HashMap::new(),
            dispatches: HashMap::new(),
            turn_usage: HashMap::new(),
            turn_dedup: HashMap::new(),
            debounce_times: HashMap::new(),
            negative_cache: HashMap::new(),
            observed_overlap_ms: LatencyWindow::new(32),
            adaptive_hit_ewma: 0.65,
        }
    }

    pub fn record_cache_outcome(&mut self, hit: bool) {
        let sample = if hit { 1.0 } else { 0.0 };
        self.adaptive_hit_ewma = 0.85 * self.adaptive_hit_ewma + 0.15 * sample;
    }

    pub fn effective_limits(&self) -> (usize, f64) {
        if !self.config.adaptive_mode {
            return (
                self.config.max_calls_per_turn,
                self.config.max_cost_units_per_turn,
            );
        }
        let scale = if self.adaptive_hit_ewma >= 0.70 {
            1.2
        } else if self.adaptive_hit_ewma <= 0.35 {
            0.5
        } else {
            1.0
        };
        let calls = ((self.config.max_calls_per_turn as f64 * scale).round() as usize).max(2);
        let cost = (self.config.max_cost_units_per_turn * scale).max(4.0);
        (calls, cost)
    }

    pub fn record_demand_overlap_ms(&mut self, overlap_ms: f64) {
        if overlap_ms.is_finite() && overlap_ms >= 0.0 {
            self.observed_overlap_ms
                .record(overlap_ms.clamp(50.0, 600.0));
        }
    }

    pub fn estimated_overlap_ms(&self) -> f64 {
        match self.observed_overlap_ms.snapshot() {
            Some(snap) if snap.sample_count >= 3 => snap.p50_ms.clamp(50.0, 600.0),
            _ => 250.0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn record_latency(&mut self, tool: &ToolId, latency_ms: f64) {
        let cap = self.config.latency_window_size;
        self.latencies
            .entry(tool.clone())
            .or_insert_with(|| LatencyWindow::new(cap))
            .record(latency_ms);
    }

    pub fn latency_stats(&self, tool: &ToolId) -> Option<LatencySnapshot> {
        self.latencies.get(tool).and_then(LatencyWindow::snapshot)
    }

    pub fn expected_latency_ms(&self, tool: &ToolId) -> f64 {
        self.latency_stats(tool)
            .map(|s| s.p50_ms)
            .unwrap_or(self.config.default_tool_latency_ms)
    }

    pub(crate) fn freshness_delay_ms(
        &self,
        candidate: &Candidate,
        ttl_ms: u64,
        now: MonoTime,
    ) -> u64 {
        let lead_ms = u64::from(candidate.predicted_remaining_ms);
        let Some(latency) = self.latency_stats(&candidate.tool) else {
            return 0;
        };
        if candidate.joint_confidence() < self.config.min_joint_confidence
            || latency.sample_count < 3
            || ttl_ms == 0
            || now.saturating_add_ms(lead_ms) >= candidate.deadline
            || lead_ms < (latency.p50_ms + ttl_ms as f64).ceil() as u64
        {
            return 0;
        }
        let variability_ms = latency.p95_ms - latency.p50_ms;
        let startup_ms = self.config.dispatch_overhead_ms;
        let execution_ms =
            (latency.p95_ms + startup_ms + variability_ms.min(ttl_ms as f64 / 2.0)).ceil() as u64;
        lead_ms.saturating_sub(execution_ms)
    }

    pub fn compute_utility(&self, candidate: &Candidate, input: &UtilityInput) -> UtilityScore {
        let p = f64::from(candidate.joint_confidence());
        let expected_latency_ms = self.expected_latency_ms(&candidate.tool);
        let headroom_ms = f64::from(candidate.predicted_remaining_ms) + input.overlap_ms
            - self.config.dispatch_overhead_ms;
        let hidden_ms = expected_latency_ms.min(headroom_ms.max(0.0));
        let utility_ms = p * hidden_ms
            - (1.0 - p) * input.miss_cost_ms_equiv
            - input.exec_cost_ms_equiv
            - input.resource_penalty_ms_equiv;
        UtilityScore {
            headroom_ms,
            expected_latency_ms,
            hidden_ms,
            utility_ms,
        }
    }

    pub fn evaluate_and_schedule(
        &mut self,
        candidates: &[ScheduleCandidate],
        now: MonoTime,
    ) -> Vec<ScheduleDecision> {
        self.schedule(candidates, now, DispatchEvidence::Hypothesis)
    }

    pub(crate) fn schedule_from_confirmed_parent(
        &mut self,
        candidate: ScheduleCandidate,
        now: MonoTime,
    ) -> Option<ScheduleDecision> {
        self.schedule(&[candidate], now, DispatchEvidence::ConfirmedParent)
            .pop()
    }

    fn schedule(
        &mut self,
        candidates: &[ScheduleCandidate],
        now: MonoTime,
        evidence: DispatchEvidence,
    ) -> Vec<ScheduleDecision> {
        self.prune_negative_cache(now);

        let mut scored: Vec<(usize, UtilityScore)> = candidates
            .iter()
            .enumerate()
            .map(|(idx, item)| {
                (
                    idx,
                    self.compute_utility(&item.candidate, &item.utility_input),
                )
            })
            .collect();

        scored.sort_by(|(idx_a, score_a), (idx_b, score_b)| {
            score_b
                .utility_ms
                .total_cmp(&score_a.utility_ms)
                .then_with(|| idx_a.cmp(idx_b))
        });

        let mut decisions = Vec::with_capacity(candidates.len());
        let mut started_this_pass = HashSet::new();

        for (idx, score) in scored {
            let item = &candidates[idx];
            if !item.authorized {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::Unauthorized,
                    state: ReadLifecycleState::Rejected,
                });
                continue;
            }
            if !item.policy_allows_speculation {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::PolicyDisallowed,
                    state: ReadLifecycleState::Rejected,
                });
                continue;
            }
            if !item.candidate.ready {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::ArgumentsNotReady,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }
            if item.candidate.joint_confidence() < self.config.min_joint_confidence {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::LowConfidence,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }
            if item.candidate.deadline <= now {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::DeadlinePassed,
                    state: ReadLifecycleState::Stale,
                });
                continue;
            }
            if score.utility_ms <= 0.0 {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::NegativeUtility,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let dedup_key = DedupKey {
                session: item.candidate.turn.session.clone(),
                turn: item.candidate.turn.turn,
                tool: item.candidate.tool.clone(),
                args: item.candidate.args.clone(),
            };
            if self.turn_dedup.get(&dedup_key).is_some_and(|previous| {
                *previous == DispatchEvidence::ConfirmedParent
                    || evidence == DispatchEvidence::Hypothesis
            }) {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::DuplicateInTurn,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let neg_key = NegativeCacheKey {
                tool: item.candidate.tool.clone(),
                args: item.candidate.args.clone(),
            };
            if self
                .negative_cache
                .get(&neg_key)
                .is_some_and(|&until| until > now)
            {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::NegativeCacheBackoff,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let debounce_key = DebounceKey {
                session: item.candidate.turn.session.clone(),
                turn: item.candidate.turn.turn,
                tool: item.candidate.tool.clone(),
            };
            if !item.bypass_debounce
                && !(self.config.parallel_alternatives && started_this_pass.contains(&debounce_key))
                && let Some(&last_ts) = self.debounce_times.get(&debounce_key)
                && now.saturating_sub_ms(last_ts) < self.config.debounce_ms
            {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::Debounced,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let (eff_max_calls, eff_max_cost) = self.effective_limits();
            let spec_parallel_cap =
                if self.config.adaptive_mode && self.config.max_parallel_tools >= 4 {
                    self.config.max_parallel_tools - 1
                } else {
                    self.config.max_parallel_tools
                };
            if self.in_flight_count() >= spec_parallel_cap {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::GlobalParallelLimit,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            if let Some(tool_cap) = item.tool_max_parallel
                && self.in_flight_for_tool(&item.candidate.tool) >= tool_cap
            {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::ToolParallelLimit,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let turn_key = TurnKey {
                session: item.candidate.turn.session.clone(),
                turn: item.candidate.turn.turn,
            };
            let usage = self.turn_usage.entry(turn_key).or_default();
            if usage.calls >= eff_max_calls {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::TurnCallLimit,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }
            if usage.bytes.saturating_add(item.estimated_result_bytes)
                > self.config.max_bytes_per_turn
            {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::TurnByteBudget,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }
            if usage.cost_units + item.cost_units > eff_max_cost {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::TurnCostBudget,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let tool_bucket = self
                .tool_buckets
                .entry(item.candidate.tool.clone())
                .or_insert_with(|| {
                    TokenBucket::new(
                        self.config.tool_bucket_capacity,
                        self.config.tool_bucket_refill_per_sec,
                        now,
                    )
                });
            if tool_bucket.available(now) + f64::EPSILON < 1.0 {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::ToolRateLimited,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let principal_bucket = self
                .principal_buckets
                .entry(item.principal.clone())
                .or_insert_with(|| {
                    TokenBucket::new(
                        self.config.principal_bucket_capacity,
                        self.config.principal_bucket_refill_per_sec,
                        now,
                    )
                });
            if !principal_bucket.try_acquire(1.0, now) {
                decisions.push(ScheduleDecision::Skip {
                    candidate: item.candidate.clone(),
                    reason: SkipReason::PrincipalRateLimited,
                    state: ReadLifecycleState::Abstained,
                });
                continue;
            }

            let _ = self
                .tool_buckets
                .get_mut(&item.candidate.tool)
                .map(|b| b.try_acquire(1.0, now));

            usage.calls += 1;
            usage.bytes = usage.bytes.saturating_add(item.estimated_result_bytes);
            usage.cost_units += item.cost_units;

            self.turn_dedup.insert(dedup_key, evidence);
            if self.config.parallel_alternatives {
                started_this_pass.insert(debounce_key.clone());
            }
            self.debounce_times.insert(debounce_key, now);

            let id = DispatchId(self.next_id);
            self.next_id += 1;
            let (cancel_handle, cancel_token) = CancelHandle::new();

            self.dispatches.insert(
                id,
                TrackedDispatch {
                    turn: item.candidate.turn.clone(),
                    tool: item.candidate.tool.clone(),
                    args: item.candidate.args.clone(),
                    state: ReadLifecycleState::InFlight,
                    started_at: now,
                    expected_latency_ms: score.expected_latency_ms,
                    cancel_handle,
                },
            );

            decisions.push(ScheduleDecision::Dispatch {
                id,
                candidate: item.candidate.clone(),
                utility: score,
                cancel_token,
            });
        }

        decisions
    }

    pub fn cancel_handle(&self, id: DispatchId) -> Option<CancelHandle> {
        self.dispatches.get(&id).map(|d| d.cancel_handle.clone())
    }

    pub fn transition_state(&mut self, id: DispatchId, next: ReadLifecycleState) -> bool {
        let Some(entry) = self.dispatches.get_mut(&id) else {
            return false;
        };
        if !is_valid_transition(entry.state, next) {
            return false;
        }
        if next == ReadLifecycleState::Cancelled {
            entry.cancel_handle.cancel();
        }
        entry.state = next;
        true
    }

    pub fn complete_dispatch(
        &mut self,
        id: DispatchId,
        final_state: ReadLifecycleState,
        actual_latency_ms: Option<f64>,
        now: MonoTime,
    ) -> bool {
        let Some(entry) = self.dispatches.get_mut(&id) else {
            return false;
        };
        let tool = entry.tool.clone();
        let args = entry.args.clone();
        entry.state = final_state;
        if final_state == ReadLifecycleState::Cancelled {
            entry.cancel_handle.cancel();
        }
        if let Some(ms) = actual_latency_ms {
            self.record_latency(&tool, ms);
        }
        if final_state == ReadLifecycleState::Failed {
            self.record_failure(&tool, &args, now);
        }
        true
    }

    pub fn record_failure(&mut self, tool: &ToolId, args: &CanonicalArgs, now: MonoTime) {
        let until = now.saturating_add_ms(self.config.negative_backoff_ms);
        self.negative_cache.insert(
            NegativeCacheKey {
                tool: tool.clone(),
                args: args.clone(),
            },
            until,
        );
    }

    pub fn retire_obsolete_for_turn(
        &mut self,
        current_turn: &TurnRef,
        keep_keys: &[(ToolId, CanonicalArgs)],
        now: MonoTime,
    ) -> Vec<DispatchId> {
        let mut cancelled = Vec::new();
        for (&id, entry) in &mut self.dispatches {
            if entry.state != ReadLifecycleState::InFlight {
                continue;
            }
            if entry.turn.session != current_turn.session || entry.turn.turn != current_turn.turn {
                continue;
            }
            if entry.turn.revision >= current_turn.revision {
                continue;
            }
            let still_needed = keep_keys
                .iter()
                .any(|(tool, args)| tool == &entry.tool && args == &entry.args);
            if still_needed {
                continue;
            }
            let elapsed_ms = now.saturating_sub_ms(entry.started_at) as f64;
            let remaining_ms = entry.expected_latency_ms - elapsed_ms;
            if remaining_ms >= self.config.min_cancel_benefit_ms {
                entry.cancel_handle.cancel();
                entry.state = ReadLifecycleState::Cancelled;
                cancelled.push(id);
            } else {
                entry.state = ReadLifecycleState::Stale;
            }
        }
        cancelled
    }

    pub fn adaptive_join_deadline_ms(
        &self,
        session: &SessionId,
        turn: u64,
        now: MonoTime,
        llm_roundtrip_cost_ms: f64,
    ) -> u64 {
        let mut max_remaining: Option<f64> = None;
        for entry in self.dispatches.values() {
            if entry.state != ReadLifecycleState::InFlight {
                continue;
            }
            if entry.turn.session != *session || entry.turn.turn != turn {
                continue;
            }
            let elapsed = now.saturating_sub_ms(entry.started_at) as f64;
            let remaining = (entry.expected_latency_ms - elapsed).max(0.0);
            max_remaining = Some(max_remaining.map_or(remaining, |cur| cur.max(remaining)));
        }
        let Some(remaining) = max_remaining else {
            return 0;
        };
        let threshold = (llm_roundtrip_cost_ms * 1.6).max(350.0);
        if remaining <= threshold {
            (remaining * 1.25 + 40.0).clamp(80.0, 750.0).round() as u64
        } else {
            120
        }
    }

    pub fn cancel_session(&mut self, session: &SessionId) -> Vec<DispatchId> {
        let mut cancelled = Vec::new();
        for (&id, entry) in &mut self.dispatches {
            if entry.turn.session == *session && entry.state == ReadLifecycleState::InFlight {
                entry.cancel_handle.cancel();
                entry.state = ReadLifecycleState::Cancelled;
                cancelled.push(id);
            }
        }
        self.turn_usage.retain(|k, _| k.session != *session);
        self.turn_dedup.retain(|k, _| k.session != *session);
        self.debounce_times.retain(|k, _| k.session != *session);
        cancelled
    }

    pub fn state_of(&self, id: DispatchId) -> Option<ReadLifecycleState> {
        self.dispatches.get(&id).map(|d| d.state)
    }

    pub fn in_flight_count(&self) -> usize {
        self.dispatches
            .values()
            .filter(|d| d.state == ReadLifecycleState::InFlight)
            .count()
    }

    pub fn in_flight_for_tool(&self, tool: &ToolId) -> usize {
        self.dispatches
            .values()
            .filter(|d| d.state == ReadLifecycleState::InFlight && &d.tool == tool)
            .count()
    }

    fn prune_negative_cache(&mut self, now: MonoTime) {
        self.negative_cache.retain(|_, &mut until| until > now);
    }
}

fn is_valid_transition(from: ReadLifecycleState, to: ReadLifecycleState) -> bool {
    use ReadLifecycleState as S;
    matches!(
        (from, to),
        (S::Observed, S::Candidate | S::Abstained | S::Discarded)
            | (
                S::Candidate,
                S::PolicyChecked | S::Abstained | S::Rejected | S::Stale
            )
            | (S::PolicyChecked, S::InFlight | S::Rejected | S::Abstained)
            | (
                S::InFlight,
                S::Completed | S::Cancelled | S::Failed | S::Stale
            )
            | (S::Completed, S::Verified | S::Stale | S::Discarded)
            | (
                S::Verified,
                S::Served | S::Injected | S::Stale | S::Discarded
            )
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn make_candidate(
        tool: &str,
        args: serde_json::Value,
        revision: u64,
        p_tool: f32,
        remaining_ms: u32,
        now: MonoTime,
    ) -> ScheduleCandidate {
        ScheduleCandidate {
            candidate: Candidate {
                turn: TurnRef {
                    session: SessionId::from("s1"),
                    turn: 1,
                    revision,
                },
                tool: ToolId::from(tool),
                args: CanonicalArgs::from_value(&args).unwrap(),
                arg_states: Default::default(),
                p_tool,
                p_args_given_tool: 1.0,
                p_stable_given_args: 1.0,
                ready: true,
                predicted_remaining_ms: remaining_ms,
                deadline: now.saturating_add_ms(1_000),
            },
            principal: PrincipalId::from("u1"),
            authorized: true,
            policy_allows_speculation: true,
            tool_max_parallel: None,
            estimated_result_bytes: 1024,
            cost_units: 1.0,
            utility_input: UtilityInput::default(),
            bypass_debounce: false,
        }
    }

    #[test]
    fn utility_ranking_orders_by_expected_hidden_latency() {
        let mut sched = UtilityScheduler::new(SchedulerConfig::default());
        sched.record_latency(&ToolId::from("fast.tool"), 80.0);
        sched.record_latency(&ToolId::from("slow.tool"), 400.0);

        let now = MonoTime::from_ms(1_000);
        let c_fast = make_candidate("fast.tool", json!({"q": "a"}), 1, 0.95, 500, now);
        let c_slow = make_candidate("slow.tool", json!({"q": "b"}), 1, 0.95, 500, now);

        let decisions = sched.evaluate_and_schedule(&[c_fast, c_slow], now);
        assert_eq!(decisions.len(), 2);
        match &decisions[0] {
            ScheduleDecision::Dispatch {
                candidate, utility, ..
            } => {
                assert_eq!(candidate.tool, ToolId::from("slow.tool"));
                assert!(utility.hidden_ms >= 399.0);
            }
            other => panic!("expected dispatch for slow.tool, got {other:?}"),
        }
        match &decisions[1] {
            ScheduleDecision::Dispatch { candidate, .. } => {
                assert_eq!(candidate.tool, ToolId::from("fast.tool"));
            }
            other => panic!("expected dispatch for fast.tool, got {other:?}"),
        }
    }

    #[test]
    fn concurrency_and_token_bucket_caps_are_enforced() {
        let cfg = SchedulerConfig {
            max_parallel_tools: 2,
            max_calls_per_turn: 10,
            tool_bucket_capacity: 2.0,
            tool_bucket_refill_per_sec: 1.0,
            debounce_ms: 0,
            ..SchedulerConfig::default()
        };
        let mut sched = UtilityScheduler::new(cfg);
        let now = MonoTime::from_ms(1_000);

        let c1 = make_candidate(
            "weather.forecast",
            json!({"city": "Porto"}),
            1,
            0.95,
            600,
            now,
        );
        let c2 = make_candidate(
            "weather.forecast",
            json!({"city": "Lisbon"}),
            1,
            0.95,
            600,
            now,
        );
        let c3 = make_candidate(
            "weather.forecast",
            json!({"city": "Madrid"}),
            1,
            0.95,
            600,
            now,
        );

        let d = sched.evaluate_and_schedule(&[c1, c2, c3], now);
        assert!(matches!(d[0], ScheduleDecision::Dispatch { .. }));
        assert!(matches!(d[1], ScheduleDecision::Dispatch { .. }));
        assert!(matches!(
            d[2],
            ScheduleDecision::Skip {
                reason: SkipReason::GlobalParallelLimit,
                ..
            }
        ));

        if let ScheduleDecision::Dispatch { id, .. } = d[0] {
            sched.complete_dispatch(id, ReadLifecycleState::Completed, Some(120.0), now);
        }

        let c4 = make_candidate(
            "weather.forecast",
            json!({"city": "Paris"}),
            2,
            0.95,
            600,
            now,
        );
        let d2 = sched.evaluate_and_schedule(&[c4], now);
        assert!(matches!(
            d2[0],
            ScheduleDecision::Skip {
                reason: SkipReason::ToolRateLimited,
                ..
            }
        ));

        let later = now.saturating_add_ms(1_500);
        let c5 = make_candidate(
            "weather.forecast",
            json!({"city": "Paris"}),
            3,
            0.95,
            600,
            later,
        );
        let d3 = sched.evaluate_and_schedule(&[c5], later);
        assert!(matches!(d3[0], ScheduleDecision::Dispatch { .. }));
    }

    #[test]
    fn debouncing_and_revision_dedup_prevent_redundant_dispatches() {
        let cfg = SchedulerConfig {
            debounce_ms: 200,
            ..SchedulerConfig::default()
        };
        let mut sched = UtilityScheduler::new(cfg);
        let t0 = MonoTime::from_ms(1_000);

        let c1 = make_candidate(
            "weather.forecast",
            json!({"city": "Porto"}),
            1,
            0.95,
            600,
            t0,
        );
        let d1 = sched.evaluate_and_schedule(&[c1], t0);
        assert!(matches!(d1[0], ScheduleDecision::Dispatch { .. }));

        let t1 = t0.saturating_add_ms(50);
        let c_dup = make_candidate(
            "weather.forecast",
            json!({"city": "Porto"}),
            2,
            0.95,
            600,
            t1,
        );
        let d_dup = sched.evaluate_and_schedule(&[c_dup], t1);
        assert!(matches!(
            d_dup[0],
            ScheduleDecision::Skip {
                reason: SkipReason::DuplicateInTurn,
                ..
            }
        ));

        let c_rapid = make_candidate(
            "weather.forecast",
            json!({"city": "Lisbon"}),
            2,
            0.95,
            600,
            t1,
        );
        let d_rapid = sched.evaluate_and_schedule(&[c_rapid], t1);
        assert!(matches!(
            d_rapid[0],
            ScheduleDecision::Skip {
                reason: SkipReason::Debounced,
                ..
            }
        ));

        let t2 = t0.saturating_add_ms(250);
        let c_after = make_candidate(
            "weather.forecast",
            json!({"city": "Lisbon"}),
            3,
            0.95,
            600,
            t2,
        );
        let d_after = sched.evaluate_and_schedule(&[c_after], t2);
        assert!(matches!(d_after[0], ScheduleDecision::Dispatch { .. }));
    }

    #[test]
    fn negative_cache_backoff_and_obsolete_cancellation_work() {
        let cfg = SchedulerConfig {
            debounce_ms: 0,
            negative_backoff_ms: 2_000,
            min_cancel_benefit_ms: 50.0,
            default_tool_latency_ms: 300.0,
            ..SchedulerConfig::default()
        };
        let mut sched = UtilityScheduler::new(cfg);
        let t0 = MonoTime::from_ms(1_000);

        let c1 = make_candidate(
            "weather.forecast",
            json!({"city": "Porto"}),
            1,
            0.95,
            600,
            t0,
        );
        let d1 = sched.evaluate_and_schedule(&[c1], t0);
        let (id1, token1) = match &d1[0] {
            ScheduleDecision::Dispatch {
                id, cancel_token, ..
            } => (*id, cancel_token.clone()),
            other => panic!("expected dispatch, got {other:?}"),
        };

        let t1 = t0.saturating_add_ms(50);
        let new_turn = TurnRef {
            session: SessionId::from("s1"),
            turn: 1,
            revision: 2,
        };
        let cancelled = sched.retire_obsolete_for_turn(&new_turn, &[], t1);
        assert_eq!(cancelled, vec![id1]);
        assert!(token1.is_cancelled());
        assert_eq!(sched.state_of(id1), Some(ReadLifecycleState::Cancelled));

        let args_fail = CanonicalArgs::from_value(&json!({"city": "Broken"})).unwrap();
        sched.record_failure(&ToolId::from("weather.forecast"), &args_fail, t1);
        let c_fail = make_candidate(
            "weather.forecast",
            json!({"city": "Broken"}),
            2,
            0.95,
            600,
            t1,
        );
        let d_fail = sched.evaluate_and_schedule(&[c_fail], t1);
        assert!(matches!(
            d_fail[0],
            ScheduleDecision::Skip {
                reason: SkipReason::NegativeCacheBackoff,
                ..
            }
        ));
    }

    #[test]
    fn latency_window_computes_p50_and_p95() {
        let mut window = LatencyWindow::new(5);
        for v in [10.0, 20.0, 30.0, 40.0, 100.0] {
            window.record(v);
        }
        let snap = window.snapshot().unwrap();
        assert_eq!(snap.sample_count, 5);
        assert_eq!(snap.p50_ms, 30.0);
        assert_eq!(snap.p95_ms, 100.0);
    }

    #[test]
    fn adaptive_overlap_defaults_to_250_and_tracks_median() {
        let mut sched = UtilityScheduler::new(SchedulerConfig::default());
        assert_eq!(sched.estimated_overlap_ms(), 250.0);
        sched.record_demand_overlap_ms(80.0);
        sched.record_demand_overlap_ms(90.0);
        assert_eq!(sched.estimated_overlap_ms(), 250.0);
        sched.record_demand_overlap_ms(100.0);
        assert_eq!(sched.estimated_overlap_ms(), 90.0);
        for _ in 0..5 {
            sched.record_demand_overlap_ms(900.0);
        }
        assert_eq!(sched.estimated_overlap_ms(), 600.0);
    }
}
