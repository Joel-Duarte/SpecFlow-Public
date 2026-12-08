use std::collections::HashMap;
use std::time::Instant;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clock::MonoTime;
use crate::policy::PolicyEngine;
use crate::types::{AuthContext, CanonicalArgs, CompiledContext, EvidenceItem, ToolId, TurnRef};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FastPathFallbackReason {
    HostDisabled,
    PolicyDisallowed,
    NotReadOnly,
    ContextIncomplete,
    MultipleExpectedCalls,
    EmptyEvidence,
    AuthOrScopeMismatch,
    StaleOrExpired,
    RevisionMismatch,
    IntentMismatch,
    NoRendererRegistered,
    RendererDeclined,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FastPathOutput {
    pub text: String,
    pub tool: ToolId,
    pub evidence_record_ids: Vec<String>,
    pub render_us: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "snake_case")]
pub enum FastPathDecision {
    Render(FastPathOutput),
    Fallback { reason: FastPathFallbackReason },
}

pub trait FastPathRenderer: Send + Sync {
    fn tool_name(&self) -> &str;
    fn allows_turn_text(&self, _final_text: Option<&str>) -> bool {
        true
    }
    fn try_render(&self, item: &EvidenceItem, verified_args: &Value) -> Option<String>;
}

pub struct FastPathRequest<'a> {
    pub turn: &'a TurnRef,
    pub auth: &'a AuthContext,
    pub policy: &'a PolicyEngine,
    pub compiled_context: &'a CompiledContext,
    pub expected_calls: &'a [(ToolId, CanonicalArgs)],
    pub final_text: Option<&'a str>,
    pub host_opted_in: bool,
    pub now_mono: MonoTime,
    pub now_wall: DateTime<Utc>,
}

#[derive(Default)]
pub struct FastPathRegistry {
    renderers: HashMap<String, Box<dyn FastPathRenderer>>,
}

impl FastPathRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, renderer: Box<dyn FastPathRenderer>) {
        self.renderers
            .insert(renderer.tool_name().to_owned(), renderer);
    }

    pub fn is_empty(&self) -> bool {
        self.renderers.is_empty()
    }

    pub fn evaluate(&self, req: &FastPathRequest<'_>) -> FastPathDecision {
        if !req.host_opted_in {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::HostDisabled,
            };
        }
        if !req.auth.is_identified() {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::AuthOrScopeMismatch,
            };
        }
        if !req.compiled_context.complete {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::ContextIncomplete,
            };
        }
        if req.compiled_context.turn != *req.turn {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::RevisionMismatch,
            };
        }
        if req.expected_calls.len() != 1 {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::MultipleExpectedCalls,
            };
        }
        if req.compiled_context.evidence.len() != 1 {
            return FastPathDecision::Fallback {
                reason: if req.compiled_context.evidence.is_empty() {
                    FastPathFallbackReason::EmptyEvidence
                } else {
                    FastPathFallbackReason::MultipleExpectedCalls
                },
            };
        }

        let item = &req.compiled_context.evidence[0];
        let (expected_tool, _) = &req.expected_calls[0];
        if item.source != *expected_tool {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::IntentMismatch,
            };
        }

        if !req.policy.is_known(&item.source) {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::PolicyDisallowed,
            };
        }
        let tool_policy = req.policy.policy_for(&item.source);
        if !tool_policy.effect.is_read_only() {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::NotReadOnly,
            };
        }
        if !tool_policy.allow_zero_llm_fast_path {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::PolicyDisallowed,
            };
        }
        if req.policy.check_auth(&item.source, req.auth).is_err() {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::AuthOrScopeMismatch,
            };
        }

        let scope_fp = req.auth.scope_fingerprint();
        if item.tenant != req.auth.tenant
            || item.principal != req.auth.principal
            || item.scope_fingerprint != scope_fp
            || item.policy_epoch != req.auth.policy_epoch
        {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::AuthOrScopeMismatch,
            };
        }
        if req.now_mono >= item.expires_mono || req.now_wall >= item.expires_at {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::StaleOrExpired,
            };
        }

        if item.data.get("ambiguous").and_then(Value::as_bool) == Some(true) {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::IntentMismatch,
            };
        }

        let base_name = item
            .source
            .as_str()
            .rsplit_once('/')
            .map(|(_, r)| r)
            .unwrap_or(item.source.as_str());
        let Some(renderer) = self
            .renderers
            .get(item.source.as_str())
            .or_else(|| self.renderers.get(base_name))
        else {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::NoRendererRegistered,
            };
        };

        if !renderer.allows_turn_text(req.final_text) {
            return FastPathDecision::Fallback {
                reason: FastPathFallbackReason::RendererDeclined,
            };
        }

        let started = Instant::now();
        match renderer.try_render(item, &item.verified_for) {
            Some(text) if !text.trim().is_empty() => FastPathDecision::Render(FastPathOutput {
                text,
                tool: item.source.clone(),
                evidence_record_ids: vec![item.record_id.clone()],
                render_us: started.elapsed().as_micros() as u64,
            }),
            _ => FastPathDecision::Fallback {
                reason: FastPathFallbackReason::RendererDeclined,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use chrono::Duration;
    use serde_json::json;

    use super::*;
    use crate::policy::{EffectClass, ToolPolicy};
    use crate::types::{PolicyEpoch, PrincipalId, SessionId, SourceVersion, TenantId};

    struct CalcRenderer;
    impl FastPathRenderer for CalcRenderer {
        fn tool_name(&self) -> &str {
            "calc.evaluate"
        }

        fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
            let expr = item.data.get("expression")?.as_str()?;
            let result = item.data.get("result")?;
            Some(format!("{expr} equals {result}."))
        }
    }

    #[test]
    fn fast_path_enforces_opt_in_policy_freshness_and_renders() {
        let mut tools = BTreeMap::new();
        tools.insert(
            ToolId::new("calc.evaluate"),
            ToolPolicy {
                effect: EffectClass::Pure,
                speculate: true,
                cache: true,
                context_injection: true,
                allow_zero_llm_fast_path: true,
                max_ttl_ms: 60_000,
                requires: BTreeSet::from(["calc.read".to_owned()]),
                ..ToolPolicy::default()
            },
        );
        let policy = PolicyEngine::new(PolicyEpoch(1), tools).unwrap();
        let auth = AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["calc.read".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        };
        let now_wall = Utc::now();
        let now_mono = MonoTime::from_ms(1000);
        let turn = TurnRef {
            session: SessionId::new("s1"),
            turn: 1,
            revision: 2,
        };
        let args = CanonicalArgs::from_value(&json!({"expression": "47*19"})).unwrap();
        let ctx = CompiledContext {
            turn: turn.clone(),
            evidence: vec![EvidenceItem {
                source: ToolId::new("calc.evaluate"),
                record_id: "r1".to_owned(),
                observed_at: now_wall,
                observed_mono: now_mono,
                expires_at: now_wall + Duration::seconds(60),
                expires_mono: MonoTime::from_ms(61_000),
                source_version: SourceVersion::new("v1"),
                policy_epoch: PolicyEpoch(1),
                tenant: auth.tenant.clone(),
                principal: auth.principal.clone(),
                scope_fingerprint: auth.scope_fingerprint(),
                verified_for: json!({"expression": "47*19"}),
                data: json!({"expression": "47*19", "result": 893}),
            }],
            complete: true,
            estimated_tokens: 24,
            untrusted_boundary: true,
        };

        let mut reg = FastPathRegistry::new();
        reg.register(Box::new(CalcRenderer));
        let expected = vec![(ToolId::new("calc.evaluate"), args)];

        let disabled = reg.evaluate(&FastPathRequest {
            turn: &turn,
            auth: &auth,
            policy: &policy,
            compiled_context: &ctx,
            expected_calls: &expected,
            final_text: None,
            host_opted_in: false,
            now_mono,
            now_wall,
        });
        assert_eq!(
            disabled,
            FastPathDecision::Fallback {
                reason: FastPathFallbackReason::HostDisabled
            }
        );

        let rendered = reg.evaluate(&FastPathRequest {
            turn: &turn,
            auth: &auth,
            policy: &policy,
            compiled_context: &ctx,
            expected_calls: &expected,
            final_text: None,
            host_opted_in: true,
            now_mono,
            now_wall,
        });
        match rendered {
            FastPathDecision::Render(out) => assert_eq!(out.text, "47*19 equals 893."),
            other => panic!("expected render, got {other:?}"),
        }

        let mut ambig_ctx = ctx.clone();
        ambig_ctx.evidence[0].data = json!({"ambiguous": true, "matches": []});
        let ambig = reg.evaluate(&FastPathRequest {
            turn: &turn,
            auth: &auth,
            policy: &policy,
            compiled_context: &ambig_ctx,
            expected_calls: &expected,
            final_text: None,
            host_opted_in: true,
            now_mono,
            now_wall,
        });
        assert_eq!(
            ambig,
            FastPathDecision::Fallback {
                reason: FastPathFallbackReason::IntentMismatch
            }
        );
    }
}
