use std::sync::RwLock;

use serde::{Deserialize, Serialize};

use crate::types::{CompiledContext, TurnRef};

pub use crate::traits::{HostAdapter, HostCapabilities};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AgentMode {
    NoSpecflow,
    Observe,
    CacheOnly,
    Transparent,
    Inject,
}

impl AgentMode {
    pub fn default_capabilities(self) -> HostCapabilities {
        match self {
            Self::NoSpecflow => HostCapabilities {
                mcp_only: true,
                pre_response_hook: false,
                streaming_context_updates: false,
                observe_partials: false,
            },
            Self::Observe => HostCapabilities {
                mcp_only: true,
                pre_response_hook: false,
                streaming_context_updates: false,
                observe_partials: true,
            },
            Self::CacheOnly => HostCapabilities {
                mcp_only: true,
                pre_response_hook: false,
                streaming_context_updates: false,
                observe_partials: false,
            },
            Self::Transparent => HostCapabilities {
                mcp_only: true,
                pre_response_hook: false,
                streaming_context_updates: false,
                observe_partials: true,
            },
            Self::Inject => HostCapabilities {
                mcp_only: false,
                pre_response_hook: true,
                streaming_context_updates: false,
                observe_partials: true,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageLatencies {
    pub endpointing_ms: u64,
    pub tool_selection_ms: u64,
    pub continuation_ms: u64,
    pub audio_startup_ms: u64,
}

impl Default for StageLatencies {
    fn default() -> Self {
        Self {
            endpointing_ms: 150,
            tool_selection_ms: 180,
            continuation_ms: 220,
            audio_startup_ms: 120,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockTurnOutcome {
    pub mode: AgentMode,
    pub grounded_audio_latency_ms: u64,
    pub used_injected_context: bool,
    pub tool_call_dispatched: bool,
    pub answer: String,
    pub grounded: bool,
}

#[derive(Debug)]
pub struct MockVoiceAgent {
    mode: AgentMode,
    capabilities: HostCapabilities,
    latencies: StageLatencies,
    evidence_events: RwLock<Vec<CompiledContext>>,
    pre_response_log: RwLock<Vec<(TurnRef, Option<CompiledContext>)>>,
}

impl MockVoiceAgent {
    pub fn new(mode: AgentMode, latencies: StageLatencies) -> Self {
        Self {
            mode,
            capabilities: mode.default_capabilities(),
            latencies,
            evidence_events: RwLock::new(Vec::new()),
            pre_response_log: RwLock::new(Vec::new()),
        }
    }

    pub fn with_capabilities(
        mode: AgentMode,
        capabilities: HostCapabilities,
        latencies: StageLatencies,
    ) -> Self {
        Self {
            mode,
            capabilities,
            latencies,
            evidence_events: RwLock::new(Vec::new()),
            pre_response_log: RwLock::new(Vec::new()),
        }
    }

    pub fn mode(&self) -> AgentMode {
        self.mode
    }

    pub fn latencies(&self) -> StageLatencies {
        self.latencies
    }

    pub fn recorded_evidence(&self) -> Vec<CompiledContext> {
        self.evidence_events
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn recorded_pre_responses(&self) -> Vec<(TurnRef, Option<CompiledContext>)> {
        self.pre_response_log
            .read()
            .map(|g| g.clone())
            .unwrap_or_default()
    }

    pub fn simulate_turn(
        &self,
        turn: &TurnRef,
        context: Option<&CompiledContext>,
        tool_latency_ms: u64,
        fallback_evidence: &str,
        required_facts: &[&str],
    ) -> MockTurnOutcome {
        let can_inject = self.mode == AgentMode::Inject && self.capabilities.pre_response_hook;
        if can_inject {
            self.before_response(turn, context);
        }

        let usable_context = if can_inject {
            context.filter(|ctx| ctx.turn == *turn && ctx.complete && !ctx.evidence.is_empty())
        } else {
            None
        };

        let (grounded_audio_latency_ms, used_injected_context, tool_call_dispatched, answer) =
            if let Some(ctx) = usable_context {
                let latency = self.latencies.endpointing_ms
                    + self.latencies.continuation_ms
                    + self.latencies.audio_startup_ms;
                let rendered = render_evidence_answer(ctx);
                (latency, true, false, rendered)
            } else {
                let latency = self.latencies.endpointing_ms
                    + self.latencies.tool_selection_ms
                    + tool_latency_ms
                    + self.latencies.continuation_ms
                    + self.latencies.audio_startup_ms;
                (latency, false, true, fallback_evidence.to_owned())
            };

        let grounded = verify_grounded(&answer, required_facts);
        MockTurnOutcome {
            mode: self.mode,
            grounded_audio_latency_ms,
            used_injected_context,
            tool_call_dispatched,
            answer,
            grounded,
        }
    }
}

impl HostAdapter for MockVoiceAgent {
    fn capabilities(&self) -> HostCapabilities {
        self.capabilities
    }

    fn on_evidence_ready(&self, context: &CompiledContext) {
        if let Ok(mut guard) = self.evidence_events.write() {
            guard.push(context.clone());
        }
    }

    fn before_response(&self, turn: &TurnRef, context: Option<&CompiledContext>) {
        if let Ok(mut guard) = self.pre_response_log.write() {
            guard.push((turn.clone(), context.cloned()));
        }
    }
}

fn render_evidence_answer(ctx: &CompiledContext) -> String {
    ctx.evidence
        .iter()
        .map(|item| item.data.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn verify_grounded(answer: &str, required_facts: &[&str]) -> bool {
    let lower = answer.to_ascii_lowercase();
    required_facts
        .iter()
        .all(|fact| lower.contains(&fact.to_ascii_lowercase()))
}

#[cfg(test)]
mod tests {
    use chrono::Utc;
    use serde_json::json;

    use super::*;
    use crate::clock::MonoTime;
    use crate::types::{
        EvidenceItem, PolicyEpoch, PrincipalId, SessionId, SourceVersion, TenantId, ToolId,
    };

    fn sample_turn() -> TurnRef {
        TurnRef {
            session: SessionId::new("sess-1"),
            turn: 1,
            revision: 2,
        }
    }

    fn sample_context(turn: TurnRef, complete: bool) -> CompiledContext {
        let now = Utc::now();
        CompiledContext {
            turn,
            evidence: vec![EvidenceItem {
                source: ToolId::new("weather.forecast"),
                record_id: "rec-1".to_owned(),
                observed_at: now,
                observed_mono: MonoTime::from_ms(100),
                expires_at: now + chrono::Duration::seconds(60),
                expires_mono: MonoTime::from_ms(60_100),
                source_version: SourceVersion::new("v1"),
                policy_epoch: PolicyEpoch(1),
                tenant: TenantId::new("t1"),
                principal: PrincipalId::new("u1"),
                scope_fingerprint: "abc".to_owned(),
                verified_for: json!({"location": "Porto"}),
                data: json!({"location": "Porto", "temp_c": 19, "condition": "sunny"}),
            }],
            complete,
            estimated_tokens: 32,
            untrusted_boundary: true,
        }
    }

    #[test]
    fn modes_expose_expected_capabilities() {
        assert!(AgentMode::NoSpecflow.default_capabilities().mcp_only);
        assert!(
            !AgentMode::NoSpecflow
                .default_capabilities()
                .observe_partials
        );
        assert!(AgentMode::Observe.default_capabilities().observe_partials);
        assert!(AgentMode::CacheOnly.default_capabilities().mcp_only);
        assert!(
            AgentMode::Transparent
                .default_capabilities()
                .observe_partials
        );
        assert!(
            !AgentMode::Transparent
                .default_capabilities()
                .pre_response_hook
        );
        assert!(AgentMode::Inject.default_capabilities().pre_response_hook);
        assert!(!AgentMode::Inject.default_capabilities().mcp_only);
    }

    #[test]
    fn inject_mode_skips_tool_selection_and_verifies_grounding() {
        let latencies = StageLatencies {
            endpointing_ms: 100,
            tool_selection_ms: 200,
            continuation_ms: 150,
            audio_startup_ms: 50,
        };
        let turn = sample_turn();
        let ctx = sample_context(turn.clone(), true);

        let baseline = MockVoiceAgent::new(AgentMode::NoSpecflow, latencies);
        let base_out = baseline.simulate_turn(
            &turn,
            Some(&ctx),
            300,
            "Porto is 19C and sunny",
            &["Porto", "19", "sunny"],
        );
        assert!(!base_out.used_injected_context);
        assert!(base_out.tool_call_dispatched);
        assert_eq!(base_out.grounded_audio_latency_ms, 800);
        assert!(base_out.grounded);

        let inject = MockVoiceAgent::new(AgentMode::Inject, latencies);
        inject.on_evidence_ready(&ctx);
        let inj_out = inject.simulate_turn(
            &turn,
            Some(&ctx),
            300,
            "Porto is 19C and sunny",
            &["Porto", "19", "sunny"],
        );
        assert!(inj_out.used_injected_context);
        assert!(!inj_out.tool_call_dispatched);
        assert_eq!(inj_out.grounded_audio_latency_ms, 300);
        assert!(inj_out.grounded);
        assert_eq!(inject.recorded_evidence().len(), 1);
        assert_eq!(inject.recorded_pre_responses().len(), 1);
    }

    #[test]
    fn incomplete_context_falls_back_to_normal_tool_call() {
        let latencies = StageLatencies::default();
        let turn = sample_turn();
        let incomplete = sample_context(turn.clone(), false);

        let inject = MockVoiceAgent::new(AgentMode::Inject, latencies);
        let out = inject.simulate_turn(
            &turn,
            Some(&incomplete),
            250,
            "Porto is 19C and sunny",
            &["Porto", "sunny"],
        );
        assert!(!out.used_injected_context);
        assert!(out.tool_call_dispatched);
        assert!(out.grounded);
    }

    #[test]
    fn transparent_mode_uses_tool_path_even_when_context_supplied() {
        let latencies = StageLatencies::default();
        let turn = sample_turn();
        let ctx = sample_context(turn.clone(), true);

        let transparent = MockVoiceAgent::new(AgentMode::Transparent, latencies);
        let out = transparent.simulate_turn(
            &turn,
            Some(&ctx),
            10,
            "Porto is 19C and sunny",
            &["Porto", "19"],
        );
        assert!(!out.used_injected_context);
        assert!(out.tool_call_dispatched);
        assert!(out.grounded);
        assert_eq!(
            out.grounded_audio_latency_ms,
            latencies.endpointing_ms
                + latencies.tool_selection_ms
                + 10
                + latencies.continuation_ms
                + latencies.audio_startup_ms
        );
    }
}
