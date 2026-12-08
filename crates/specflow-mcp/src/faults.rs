use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FaultCallKey {
    pub seed: u64,
    pub scenario_id: String,
    pub tool: String,
    pub canonical_args: String,
    pub attempt: u32,
}

impl FaultCallKey {
    pub fn new(
        seed: u64,
        scenario_id: impl Into<String>,
        tool: impl Into<String>,
        canonical_args: impl Into<String>,
        attempt: u32,
    ) -> Self {
        Self {
            seed,
            scenario_id: scenario_id.into(),
            tool: tool.into(),
            canonical_args: canonical_args.into(),
            attempt,
        }
    }

    pub fn derive_seed(&self) -> u64 {
        let mut hasher = Sha256::new();
        hasher.update(self.seed.to_le_bytes());
        hasher.update([0u8]);
        hasher.update(self.scenario_id.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.tool.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.canonical_args.as_bytes());
        hasher.update([0u8]);
        hasher.update(self.attempt.to_le_bytes());
        digest_to_u64(&hasher.finalize())
    }

    pub fn derive_group_seed(seed: u64, scenario_id: &str, group_id: &str, attempt: u32) -> u64 {
        let mut hasher = Sha256::new();
        hasher.update(b"group");
        hasher.update([0u8]);
        hasher.update(seed.to_le_bytes());
        hasher.update([0u8]);
        hasher.update(scenario_id.as_bytes());
        hasher.update([0u8]);
        hasher.update(group_id.as_bytes());
        hasher.update([0u8]);
        hasher.update(attempt.to_le_bytes());
        digest_to_u64(&hasher.finalize())
    }
}

fn digest_to_u64(digest: &[u8]) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&digest[..8]);
    let raw = u64::from_le_bytes(bytes);
    if raw == 0 { 1 } else { raw }
}

#[derive(Debug, Clone)]
pub struct DeterministicRng {
    state: u64,
}

impl DeterministicRng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 1 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_unit_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    pub fn range_u64(&mut self, min_inclusive: u64, max_inclusive: u64) -> u64 {
        if max_inclusive <= min_inclusive {
            return min_inclusive;
        }
        let span = max_inclusive - min_inclusive;
        if span == u64::MAX {
            return self.next_u64();
        }
        min_inclusive + (self.next_u64() % (span + 1))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LatencyProfile {
    #[default]
    Zero,
    Instant,
    Fast,
    Normal,
    Slow,
    HeavyTailed,
    Fixed {
        ms: u64,
    },
    Range {
        min_ms: u64,
        max_ms: u64,
    },
}

impl LatencyProfile {
    pub fn sample_ms(&self, rng: &mut DeterministicRng) -> u64 {
        match *self {
            Self::Zero => 0,
            Self::Instant => rng.range_u64(0, 20),
            Self::Fast => rng.range_u64(50, 150),
            Self::Normal => rng.range_u64(100, 800),
            Self::Slow => rng.range_u64(800, 3_000),
            Self::HeavyTailed => {
                if rng.next_unit_f64() < 0.10 {
                    rng.range_u64(1_500, 4_000)
                } else {
                    150
                }
            }
            Self::Fixed { ms } => ms,
            Self::Range { min_ms, max_ms } => rng.range_u64(min_ms, max_ms),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FaultKind {
    Timeout {
        #[serde(default)]
        delay_ms: Option<u64>,
    },
    TransientError {
        fail_first_attempts: u32,
        #[serde(default)]
        message: Option<String>,
    },
    PermanentError {
        #[serde(default)]
        message: Option<String>,
    },
    HttpError {
        status_code: u16,
        #[serde(default)]
        message: Option<String>,
    },
    McpError {
        code: i32,
        #[serde(default)]
        message: Option<String>,
    },
    RateLimit {
        retry_after_ms: u64,
        #[serde(default)]
        message: Option<String>,
    },
    MalformedResponse {
        #[serde(default)]
        raw_payload: Option<String>,
    },
    PartialResponse {
        #[serde(default = "default_truncate_ratio")]
        truncate_ratio: f64,
    },
    StaleData {
        #[serde(default = "default_version_lag")]
        version_lag: u64,
    },
    PermissionRevoked {
        #[serde(default)]
        principal: Option<String>,
    },
    AuthFailure {
        #[serde(default)]
        reason: Option<String>,
    },
    DuplicateResponse,
    OutOfOrderCompletion {
        extra_delay_ms: u64,
    },
    CacheInvalidationMidFlight {
        #[serde(default = "default_version_lag")]
        bump_version_by: u64,
    },
    CancellationRace {
        delay_ms: u64,
    },
    UnknownWriteOutcome {
        #[serde(default)]
        delay_ms: Option<u64>,
        #[serde(default)]
        error_message: Option<String>,
    },
}

fn default_truncate_ratio() -> f64 {
    0.5
}

fn default_version_lag() -> u64 {
    1
}

impl FaultKind {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Timeout { .. } => "timeout",
            Self::TransientError { .. } => "transient_error",
            Self::PermanentError { .. } => "permanent_error",
            Self::HttpError { .. } => "http_error",
            Self::McpError { .. } => "mcp_error",
            Self::RateLimit { .. } => "rate_limit",
            Self::MalformedResponse { .. } => "malformed_response",
            Self::PartialResponse { .. } => "partial_response",
            Self::StaleData { .. } => "stale_data",
            Self::PermissionRevoked { .. } => "permission_revoked",
            Self::AuthFailure { .. } => "auth_failure",
            Self::DuplicateResponse => "duplicate_response",
            Self::OutOfOrderCompletion { .. } => "out_of_order_completion",
            Self::CacheInvalidationMidFlight { .. } => "cache_invalidation_mid_flight",
            Self::CancellationRace { .. } => "cancellation_race",
            Self::UnknownWriteOutcome { .. } => "unknown_write_outcome",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaultRule {
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default = "default_probability")]
    pub probability: f64,
    #[serde(default)]
    pub only_attempts: Option<Vec<u32>>,
    pub kind: FaultKind,
}

fn default_probability() -> f64 {
    1.0
}

impl FaultRule {
    pub fn matches_tool(&self, tool: &str) -> bool {
        tool_matches_patterns(&self.tools, tool)
    }

    pub fn matches_attempt(&self, attempt: u32) -> bool {
        match &self.only_attempts {
            None => true,
            Some(attempts) => attempts.contains(&attempt),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CorrelatedFaultGroup {
    pub group_id: String,
    #[serde(default)]
    pub tools: Vec<String>,
    #[serde(default = "default_probability")]
    pub probability: f64,
    #[serde(default)]
    pub only_attempts: Option<Vec<u32>>,
    pub kind: FaultKind,
}

impl CorrelatedFaultGroup {
    pub fn matches_tool(&self, tool: &str) -> bool {
        tool_matches_patterns(&self.tools, tool)
    }

    pub fn matches_attempt(&self, attempt: u32) -> bool {
        match &self.only_attempts {
            None => true,
            Some(attempts) => attempts.contains(&attempt),
        }
    }
}

fn tool_matches_patterns(patterns: &[String], tool: &str) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns.iter().any(|pattern| {
        if pattern == "*" {
            true
        } else if let Some(prefix) = pattern.strip_suffix('*') {
            tool.starts_with(prefix)
        } else {
            pattern == tool
        }
    })
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FaultProfile {
    pub default_latency: LatencyProfile,
    pub tool_latencies: BTreeMap<String, LatencyProfile>,
    pub max_concurrency: Option<usize>,
    pub queue_delay_per_inflight_ms: u64,
    pub timeout_default_ms: u64,
    pub rules: Vec<FaultRule>,
    pub correlated_groups: Vec<CorrelatedFaultGroup>,
}

impl Default for FaultProfile {
    fn default() -> Self {
        Self {
            default_latency: LatencyProfile::Zero,
            tool_latencies: BTreeMap::new(),
            max_concurrency: None,
            queue_delay_per_inflight_ms: 0,
            timeout_default_ms: 5_000,
            rules: Vec::new(),
            correlated_groups: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatencyDecision {
    pub base_delay_ms: u64,
    pub queue_delay_ms: u64,
    pub total_delay_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaultDecision {
    pub latency: LatencyDecision,
    pub fault: Option<FaultKind>,
    pub fault_label: Option<String>,
    pub correlated_group: Option<String>,
}

impl FaultProfile {
    pub fn compute_delay(
        &self,
        key: &FaultCallKey,
        inflight_before_call: usize,
    ) -> LatencyDecision {
        let mut rng = DeterministicRng::new(key.derive_seed());
        let profile = self
            .tool_latencies
            .get(&key.tool)
            .unwrap_or(&self.default_latency);
        let base_delay_ms = profile.sample_ms(&mut rng);
        let queue_depth = match self.max_concurrency {
            Some(limit) if limit > 0 => {
                inflight_before_call.saturating_sub(limit.saturating_sub(1))
            }
            _ => inflight_before_call,
        };
        let queue_delay_ms = (queue_depth as u64).saturating_mul(self.queue_delay_per_inflight_ms);
        LatencyDecision {
            base_delay_ms,
            queue_delay_ms,
            total_delay_ms: base_delay_ms.saturating_add(queue_delay_ms),
        }
    }

    pub fn evaluate(&self, key: &FaultCallKey, inflight_before_call: usize) -> FaultDecision {
        let mut latency = self.compute_delay(key, inflight_before_call);

        for group in &self.correlated_groups {
            if !group.matches_tool(&key.tool) || !group.matches_attempt(key.attempt) {
                continue;
            }
            let mut group_rng = DeterministicRng::new(FaultCallKey::derive_group_seed(
                key.seed,
                &key.scenario_id,
                &group.group_id,
                key.attempt,
            ));
            if should_trigger(&group.kind, group.probability, key.attempt, &mut group_rng) {
                apply_fault_delay_adjustments(&group.kind, self.timeout_default_ms, &mut latency);
                return FaultDecision {
                    latency,
                    fault_label: Some(group.kind.label().to_owned()),
                    fault: Some(group.kind.clone()),
                    correlated_group: Some(group.group_id.clone()),
                };
            }
        }

        let mut rule_rng = DeterministicRng::new(key.derive_seed() ^ 0xa5a5_5a5a_f0f0_0f0f);
        for rule in &self.rules {
            if !rule.matches_tool(&key.tool) || !rule.matches_attempt(key.attempt) {
                continue;
            }
            if should_trigger(&rule.kind, rule.probability, key.attempt, &mut rule_rng) {
                apply_fault_delay_adjustments(&rule.kind, self.timeout_default_ms, &mut latency);
                return FaultDecision {
                    latency,
                    fault_label: Some(rule.kind.label().to_owned()),
                    fault: Some(rule.kind.clone()),
                    correlated_group: None,
                };
            }
        }

        FaultDecision {
            latency,
            fault: None,
            fault_label: None,
            correlated_group: None,
        }
    }
}

fn should_trigger(
    kind: &FaultKind,
    probability: f64,
    attempt: u32,
    rng: &mut DeterministicRng,
) -> bool {
    let prob = probability.clamp(0.0, 1.0);
    if prob <= 0.0 {
        return false;
    }
    if let FaultKind::TransientError {
        fail_first_attempts,
        ..
    } = kind
        && attempt > *fail_first_attempts
    {
        return false;
    }
    if prob >= 1.0 {
        return true;
    }
    rng.next_unit_f64() < prob
}

fn apply_fault_delay_adjustments(
    kind: &FaultKind,
    timeout_default_ms: u64,
    latency: &mut LatencyDecision,
) {
    match kind {
        FaultKind::Timeout { delay_ms } => {
            let timeout = delay_ms.unwrap_or(timeout_default_ms);
            latency.base_delay_ms = timeout;
            latency.total_delay_ms = timeout.saturating_add(latency.queue_delay_ms);
        }
        FaultKind::OutOfOrderCompletion { extra_delay_ms } => {
            latency.base_delay_ms = latency.base_delay_ms.saturating_add(*extra_delay_ms);
            latency.total_delay_ms = latency.total_delay_ms.saturating_add(*extra_delay_ms);
        }
        FaultKind::CancellationRace { delay_ms } => {
            latency.base_delay_ms = latency.base_delay_ms.saturating_add(*delay_ms);
            latency.total_delay_ms = latency.total_delay_ms.saturating_add(*delay_ms);
        }
        FaultKind::UnknownWriteOutcome {
            delay_ms: Some(extra),
            ..
        } => {
            latency.base_delay_ms = latency.base_delay_ms.saturating_add(*extra);
            latency.total_delay_ms = latency.total_delay_ms.saturating_add(*extra);
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn key_determinism_is_order_independent() {
        let profile = FaultProfile {
            default_latency: LatencyProfile::HeavyTailed,
            rules: vec![FaultRule {
                tools: vec![
                    "weather.forecast".to_owned(),
                    "calendar.next_event".to_owned(),
                ],
                probability: 0.4,
                only_attempts: None,
                kind: FaultKind::HttpError {
                    status_code: 503,
                    message: Some("upstream overloaded".to_owned()),
                },
            }],
            ..FaultProfile::default()
        };

        let weather_key = FaultCallKey::new(
            42,
            "scen-1",
            "weather.forecast",
            "{\"location\":\"Porto\"}",
            1,
        );
        let cal_key = FaultCallKey::new(
            42,
            "scen-1",
            "calendar.next_event",
            "{\"range\":\"today\"}",
            1,
        );

        let a1 = profile.evaluate(&weather_key, 0);
        let a2 = profile.evaluate(&cal_key, 0);

        let b2 = profile.evaluate(&cal_key, 0);
        let b1 = profile.evaluate(&weather_key, 0);

        assert_eq!(a1, b1);
        assert_eq!(a2, b2);
    }

    #[test]
    fn transient_error_recovers_after_configured_attempts() {
        let profile = FaultProfile {
            rules: vec![FaultRule {
                tools: vec!["email.search".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::TransientError {
                    fail_first_attempts: 2,
                    message: Some("try again".to_owned()),
                },
            }],
            ..FaultProfile::default()
        };

        for attempt in 1..=2 {
            let key = FaultCallKey::new(9, "scen-t", "email.search", "{}", attempt);
            let decision = profile.evaluate(&key, 0);
            assert_eq!(decision.fault_label.as_deref(), Some("transient_error"));
        }

        let key3 = FaultCallKey::new(9, "scen-t", "email.search", "{}", 3);
        assert!(profile.evaluate(&key3, 0).fault.is_none());
    }

    #[test]
    fn correlated_group_fails_all_member_tools_together() {
        let profile = FaultProfile {
            correlated_groups: vec![CorrelatedFaultGroup {
                group_id: "calendar_outage".to_owned(),
                tools: vec!["calendar.*".to_owned()],
                probability: 0.5,
                only_attempts: None,
                kind: FaultKind::HttpError {
                    status_code: 502,
                    message: Some("calendar backend down".to_owned()),
                },
            }],
            ..FaultProfile::default()
        };

        for seed in 1..=20 {
            let k1 = FaultCallKey::new(seed, "scen-c", "calendar.list_events", "{}", 1);
            let k2 = FaultCallKey::new(
                seed,
                "scen-c",
                "calendar.next_event",
                "{\"date\":\"2026-05-12\"}",
                1,
            );
            let d1 = profile.evaluate(&k1, 0);
            let d2 = profile.evaluate(&k2, 0);
            assert_eq!(d1.fault, d2.fault);
            assert_eq!(d1.correlated_group, d2.correlated_group);
        }
    }

    #[test]
    fn latency_profiles_respect_bounds_and_queueing() {
        let mut profile = FaultProfile {
            default_latency: LatencyProfile::Instant,
            max_concurrency: Some(2),
            queue_delay_per_inflight_ms: 25,
            ..FaultProfile::default()
        };
        profile
            .tool_latencies
            .insert("slow.tool".to_owned(), LatencyProfile::Slow);

        for seed in 1..=50 {
            let k = FaultCallKey::new(seed, "s", "weather.forecast", "{}", 1);
            let d = profile.compute_delay(&k, 0);
            assert!(d.base_delay_ms <= 20);
            assert_eq!(d.queue_delay_ms, 0);

            let queued = profile.compute_delay(&k, 3);
            assert_eq!(queued.queue_delay_ms, 50);

            let ks = FaultCallKey::new(seed, "s", "slow.tool", "{}", 1);
            let ds = profile.compute_delay(&ks, 0);
            assert!((800..=3_000).contains(&ds.base_delay_ms));
        }
    }
}
