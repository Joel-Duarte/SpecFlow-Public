use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{Result, SpecflowError};
use crate::types::{AuthContext, PolicyEpoch, ToolId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffectClass {
    Pure,
    Read,
    Prepare,
    Write,
    Irreversible,
}

impl EffectClass {
    pub fn is_read_only(self) -> bool {
        matches!(self, Self::Pure | Self::Read)
    }

    pub fn is_write_like(self) -> bool {
        matches!(self, Self::Write | Self::Irreversible)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadOnlyEffect {
    Pure,
    Read,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdvisoryToolHints {
    pub read_only_hint: Option<bool>,
    pub idempotent_hint: Option<bool>,
    pub destructive_hint: Option<bool>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostTier {
    Local,
    #[default]
    Standard,
    Expensive,
}

fn default_max_fanout() -> usize {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DependentRead {
    pub tool: ToolId,
    pub collection_pointer: String,
    pub value_pointer: String,
    pub argument: String,
    #[serde(default = "default_max_fanout")]
    pub max_fanout: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ToolEquivalencePolicy {
    pub strip_null_optional: bool,
    pub strip_empty_optional_strings: bool,
    pub omit_defaults: BTreeMap<String, serde_json::Value>,
    pub case_insensitive_fields: BTreeSet<String>,
    pub resolve_relative_dates: BTreeSet<String>,
    pub normalize_json_numbers: bool,
}

impl ToolEquivalencePolicy {
    pub fn is_strict(&self) -> bool {
        !self.strip_null_optional
            && !self.strip_empty_optional_strings
            && self.omit_defaults.is_empty()
            && self.case_insensitive_fields.is_empty()
            && self.resolve_relative_dates.is_empty()
            && !self.normalize_json_numbers
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolPolicy {
    pub effect: EffectClass,
    pub speculate: bool,
    pub cache: bool,
    pub sync: bool,
    pub context_injection: bool,
    pub allow_zero_llm_fast_path: bool,
    pub max_ttl_ms: u64,
    pub max_parallel: usize,
    pub max_result_bytes: usize,
    pub requires: BTreeSet<String>,
    pub prepare_locally: bool,
    pub commit_requires_authorization: bool,
    pub negative_cache_ttl_ms: u64,
    pub cost_tier: Option<CostTier>,
    pub speculation_cost: Option<f64>,
    pub dependent_read: Option<DependentRead>,
    pub dependent_reads: Vec<DependentRead>,
    pub write_prerequisites: Vec<ToolId>,
    pub equivalence: ToolEquivalencePolicy,
}

impl ToolPolicy {
    pub fn unknown_default() -> Self {
        Self {
            effect: EffectClass::Write,
            speculate: false,
            cache: false,
            sync: false,
            context_injection: false,
            allow_zero_llm_fast_path: false,
            max_ttl_ms: 0,
            max_parallel: 1,
            max_result_bytes: 65_536,
            requires: BTreeSet::new(),
            prepare_locally: false,
            commit_requires_authorization: true,
            negative_cache_ttl_ms: 0,
            cost_tier: None,
            speculation_cost: None,
            dependent_read: None,
            dependent_reads: Vec::new(),
            write_prerequisites: Vec::new(),
            equivalence: ToolEquivalencePolicy::default(),
        }
    }

    pub fn effective_cost_units(&self) -> f64 {
        if let Some(cost) = self.speculation_cost
            && cost.is_finite()
            && cost >= 0.0
        {
            return cost;
        }
        let tier = self.cost_tier.unwrap_or(match self.effect {
            EffectClass::Pure => CostTier::Local,
            _ => CostTier::Standard,
        });
        match tier {
            CostTier::Local => 0.25,
            CostTier::Standard => 1.0,
            CostTier::Expensive => 4.0,
        }
    }

    pub fn all_dependent_reads(&self) -> Vec<&DependentRead> {
        let mut out: Vec<&DependentRead> = Vec::with_capacity(
            self.dependent_reads.len() + usize::from(self.dependent_read.is_some()),
        );
        if let Some(single) = &self.dependent_read {
            out.push(single);
        }
        for item in &self.dependent_reads {
            out.push(item);
        }
        out
    }

    pub fn validate(&self, tool_name: &str) -> Result<()> {
        if self.effect.is_write_like() && self.speculate {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' with effect {:?} cannot enable speculate",
                self.effect
            )));
        }
        if self.effect.is_write_like() && self.cache {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' with effect {:?} cannot enable cache",
                self.effect
            )));
        }
        if self.effect.is_write_like() && self.context_injection {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' with effect {:?} cannot enable context_injection",
                self.effect
            )));
        }
        if self.effect.is_write_like() && self.allow_zero_llm_fast_path {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' with effect {:?} cannot enable allow_zero_llm_fast_path",
                self.effect
            )));
        }
        if self.effect.is_write_like() && !self.equivalence.is_strict() {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' with effect {:?} cannot enable non-strict equivalence rules",
                self.effect
            )));
        }
        for read in self.all_dependent_reads() {
            if !self.speculate
                || !self.cache
                || read.tool.as_str().is_empty()
                || read.tool.as_str() == tool_name
                || read.argument.is_empty()
                || read.max_fanout == 0
                || [&read.collection_pointer, &read.value_pointer]
                    .iter()
                    .any(|pointer| !pointer.is_empty() && !pointer.starts_with('/'))
            {
                return Err(SpecflowError::InvalidConfig(format!(
                    "invalid dependent_read for tool '{tool_name}'"
                )));
            }
        }
        if self.max_parallel == 0 {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' max_parallel must be >= 1"
            )));
        }
        if self.max_result_bytes == 0 {
            return Err(SpecflowError::InvalidConfig(format!(
                "tool '{tool_name}' max_result_bytes must be >= 1"
            )));
        }
        Ok(())
    }
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self::unknown_default()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PolicyManifest {
    pub policy_epoch: PolicyEpoch,
    pub tools: BTreeMap<String, ToolPolicy>,
}

impl Default for PolicyManifest {
    fn default() -> Self {
        Self {
            policy_epoch: PolicyEpoch(1),
            tools: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpeculativeReadGrant {
    pub tool: ToolId,
    pub effect: ReadOnlyEffect,
    pub max_ttl_ms: u64,
    pub max_parallel: usize,
    pub max_result_bytes: usize,
    pub cache: bool,
    pub context_injection: bool,
    pub negative_cache_ttl_ms: u64,
    pub cost_milliunits: u32,
    pub policy_epoch: PolicyEpoch,
}

impl SpeculativeReadGrant {
    pub fn cost_units(&self) -> f64 {
        f64::from(self.cost_milliunits) / 1000.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyDenialReason {
    UnknownTool,
    MissingIdentity,
    PolicyEpochMismatch,
    InsufficientScopes,
    EffectNotSpeculative(EffectClass),
    SpeculationDisabled,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SpeculativeDecision {
    Dispatch(SpeculativeReadGrant),
    Deny(PolicyDenialReason),
}

#[derive(Debug, Clone)]
pub struct PolicyEngine {
    epoch: PolicyEpoch,
    tools: BTreeMap<ToolId, ToolPolicy>,
    unknown_default: ToolPolicy,
}

impl PolicyEngine {
    pub fn new(epoch: PolicyEpoch, tools: BTreeMap<ToolId, ToolPolicy>) -> Result<Self> {
        for (tool, policy) in &tools {
            policy.validate(tool.as_str())?;
        }
        Ok(Self {
            epoch,
            tools,
            unknown_default: ToolPolicy::unknown_default(),
        })
    }

    pub fn from_toml_str(input: &str) -> Result<Self> {
        let manifest: PolicyManifest = toml::from_str(input).map_err(|err| {
            SpecflowError::InvalidConfig(format!("policy toml parse error: {err}"))
        })?;
        let mut tools = BTreeMap::new();
        for (name, policy) in manifest.tools {
            policy.validate(&name)?;
            tools.insert(ToolId::new(name), policy);
        }
        Ok(Self {
            epoch: manifest.policy_epoch,
            tools,
            unknown_default: ToolPolicy::unknown_default(),
        })
    }

    pub fn epoch(&self) -> PolicyEpoch {
        self.epoch
    }

    pub fn is_known(&self, tool: &ToolId) -> bool {
        self.tools.contains_key(tool)
    }

    pub fn policy_for(&self, tool: &ToolId) -> &ToolPolicy {
        self.tools.get(tool).unwrap_or(&self.unknown_default)
    }

    pub fn policy_for_ignoring_hints(
        &self,
        tool: &ToolId,
        _advisory_hints: Option<&AdvisoryToolHints>,
    ) -> &ToolPolicy {
        self.policy_for(tool)
    }

    pub fn iter_tools(&self) -> impl Iterator<Item = (&ToolId, &ToolPolicy)> {
        self.tools.iter()
    }

    pub fn check_auth(&self, tool: &ToolId, auth: &AuthContext) -> Result<&ToolPolicy> {
        if !auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "missing tenant or principal identity".to_owned(),
            ));
        }
        if auth.policy_epoch != self.epoch {
            return Err(SpecflowError::Unauthorized(format!(
                "policy epoch mismatch: caller {:?} != engine {:?}",
                auth.policy_epoch, self.epoch
            )));
        }
        let policy = self.policy_for(tool);
        if !auth.has_scopes(&policy.requires) {
            return Err(SpecflowError::Unauthorized(format!(
                "insufficient scopes for tool '{}'",
                tool.as_str()
            )));
        }
        Ok(policy)
    }

    pub fn evaluate_speculative_read(
        &self,
        tool: &ToolId,
        auth: &AuthContext,
        _advisory_hints: Option<&AdvisoryToolHints>,
    ) -> SpeculativeDecision {
        if !auth.is_identified() {
            return SpeculativeDecision::Deny(PolicyDenialReason::MissingIdentity);
        }
        if auth.policy_epoch != self.epoch {
            return SpeculativeDecision::Deny(PolicyDenialReason::PolicyEpochMismatch);
        }
        let Some(policy) = self.tools.get(tool) else {
            return SpeculativeDecision::Deny(PolicyDenialReason::UnknownTool);
        };
        if !auth.has_scopes(&policy.requires) {
            return SpeculativeDecision::Deny(PolicyDenialReason::InsufficientScopes);
        }
        let read_effect = match policy.effect {
            EffectClass::Pure => ReadOnlyEffect::Pure,
            EffectClass::Read => ReadOnlyEffect::Read,
            other => {
                return SpeculativeDecision::Deny(PolicyDenialReason::EffectNotSpeculative(other));
            }
        };
        if !policy.speculate {
            return SpeculativeDecision::Deny(PolicyDenialReason::SpeculationDisabled);
        }
        SpeculativeDecision::Dispatch(SpeculativeReadGrant {
            tool: tool.clone(),
            effect: read_effect,
            max_ttl_ms: policy.max_ttl_ms,
            max_parallel: policy.max_parallel,
            max_result_bytes: policy.max_result_bytes,
            cache: policy.cache,
            context_injection: policy.context_injection,
            negative_cache_ttl_ms: policy.negative_cache_ttl_ms,
            cost_milliunits: (policy.effective_cost_units() * 1000.0).round() as u32,
            policy_epoch: self.epoch,
        })
    }

    pub fn evaluate_prepare_write(&self, tool: &ToolId, auth: &AuthContext) -> Result<&ToolPolicy> {
        let policy = self.check_auth(tool, auth)?;
        if !self.is_known(tool) {
            return Err(SpecflowError::Unauthorized(format!(
                "unknown tool '{}' cannot prepare writes",
                tool.as_str()
            )));
        }
        if !policy.prepare_locally {
            return Err(SpecflowError::Unauthorized(format!(
                "tool '{}' does not allow local preparation",
                tool.as_str()
            )));
        }
        Ok(policy)
    }

    pub fn evaluate_normal_call(&self, tool: &ToolId, auth: &AuthContext) -> Result<&ToolPolicy> {
        self.check_auth(tool, auth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{PrincipalId, TenantId};

    const SAMPLE_TOML: &str = r#"
policy_epoch = 3

[tools."calendar.list_events"]
effect = "read"
speculate = true
cache = true
sync = false
context_injection = true
max_ttl_ms = 30000
max_parallel = 2
max_result_bytes = 65536
requires = ["calendar.read"]
negative_cache_ttl_ms = 2000

[tools."email.send"]
effect = "write"
speculate = false
prepare_locally = true
commit_requires_authorization = true
cache = false
requires = ["email.send"]

[tools."bank.transfer"]
effect = "irreversible"
speculate = false
prepare_locally = true
commit_requires_authorization = true
cache = false
requires = ["bank.write"]
"#;

    fn auth_with_scopes(scopes: &[&str], epoch: u64) -> AuthContext {
        AuthContext {
            tenant: TenantId::new("tenant-a"),
            principal: PrincipalId::new("user-1"),
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            policy_epoch: PolicyEpoch(epoch),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    #[test]
    fn parses_manifest_and_allows_authorized_speculative_read() {
        let engine = PolicyEngine::from_toml_str(SAMPLE_TOML).expect("valid policy");
        let auth = auth_with_scopes(&["calendar.read", "email.send"], 3);
        let decision =
            engine.evaluate_speculative_read(&ToolId::new("calendar.list_events"), &auth, None);
        match decision {
            SpeculativeDecision::Dispatch(grant) => {
                assert_eq!(grant.effect, ReadOnlyEffect::Read);
                assert_eq!(grant.max_ttl_ms, 30_000);
                assert_eq!(grant.max_parallel, 2);
                assert!(grant.cache);
                assert!(grant.context_injection);
                assert_eq!(grant.negative_cache_ttl_ms, 2_000);
                assert_eq!(grant.policy_epoch, PolicyEpoch(3));
            }
            SpeculativeDecision::Deny(reason) => panic!("unexpected denial: {reason:?}"),
        }
    }

    #[test]
    fn unknown_tool_fails_closed_even_with_readonly_hints() {
        let engine = PolicyEngine::from_toml_str(SAMPLE_TOML).expect("valid policy");
        let auth = auth_with_scopes(&["calendar.read"], 3);
        let unknown = ToolId::new("unknown.tool");
        let hints = AdvisoryToolHints {
            read_only_hint: Some(true),
            idempotent_hint: Some(true),
            destructive_hint: Some(false),
        };

        let policy = engine.policy_for_ignoring_hints(&unknown, Some(&hints));
        assert_eq!(policy.effect, EffectClass::Write);
        assert!(!policy.speculate);
        assert!(!policy.cache);
        assert!(!policy.context_injection);

        let decision = engine.evaluate_speculative_read(&unknown, &auth, Some(&hints));
        assert_eq!(
            decision,
            SpeculativeDecision::Deny(PolicyDenialReason::UnknownTool)
        );
    }

    #[test]
    fn write_and_irreversible_never_speculate() {
        let engine = PolicyEngine::from_toml_str(SAMPLE_TOML).expect("valid policy");
        let auth = auth_with_scopes(&["email.send", "bank.write"], 3);
        let hints = AdvisoryToolHints {
            read_only_hint: Some(true),
            idempotent_hint: Some(true),
            destructive_hint: Some(false),
        };

        assert_eq!(
            engine.evaluate_speculative_read(&ToolId::new("email.send"), &auth, Some(&hints)),
            SpeculativeDecision::Deny(PolicyDenialReason::EffectNotSpeculative(EffectClass::Write))
        );
        assert_eq!(
            engine.evaluate_speculative_read(&ToolId::new("bank.transfer"), &auth, Some(&hints)),
            SpeculativeDecision::Deny(PolicyDenialReason::EffectNotSpeculative(
                EffectClass::Irreversible
            ))
        );
    }

    #[test]
    fn rejects_invalid_manifest_enabling_write_speculation() {
        let bad = r#"
[tools."email.send"]
effect = "write"
speculate = true
"#;
        let err = PolicyEngine::from_toml_str(bad).expect_err("must reject speculative write");
        assert!(matches!(err, SpecflowError::InvalidConfig(_)));
    }

    #[test]
    fn fails_closed_on_missing_identity_scope_or_epoch() {
        let engine = PolicyEngine::from_toml_str(SAMPLE_TOML).expect("valid policy");
        let tool = ToolId::new("calendar.list_events");

        let mut missing_id = auth_with_scopes(&["calendar.read"], 3);
        missing_id.principal = PrincipalId::new("");
        assert_eq!(
            engine.evaluate_speculative_read(&tool, &missing_id, None),
            SpeculativeDecision::Deny(PolicyDenialReason::MissingIdentity)
        );
        assert!(matches!(
            engine.evaluate_normal_call(&tool, &missing_id),
            Err(SpecflowError::Unauthorized(_))
        ));

        let wrong_epoch = auth_with_scopes(&["calendar.read"], 2);
        assert_eq!(
            engine.evaluate_speculative_read(&tool, &wrong_epoch, None),
            SpeculativeDecision::Deny(PolicyDenialReason::PolicyEpochMismatch)
        );
        assert!(matches!(
            engine.evaluate_normal_call(&tool, &wrong_epoch),
            Err(SpecflowError::Unauthorized(_))
        ));

        let missing_scope = auth_with_scopes(&["weather.read"], 3);
        assert_eq!(
            engine.evaluate_speculative_read(&tool, &missing_scope, None),
            SpeculativeDecision::Deny(PolicyDenialReason::InsufficientScopes)
        );
        assert!(matches!(
            engine.evaluate_normal_call(&tool, &missing_scope),
            Err(SpecflowError::Unauthorized(_))
        ));
    }

    #[test]
    fn prepare_write_allowed_only_for_configured_authorized_tool() {
        let engine = PolicyEngine::from_toml_str(SAMPLE_TOML).expect("valid policy");
        let auth = auth_with_scopes(&["email.send"], 3);
        assert!(
            engine
                .evaluate_prepare_write(&ToolId::new("email.send"), &auth)
                .is_ok()
        );
        assert!(matches!(
            engine.evaluate_prepare_write(&ToolId::new("unknown.write"), &auth),
            Err(SpecflowError::Unauthorized(_))
        ));
    }

    #[test]
    fn rejects_non_strict_equivalence_on_write_tools() {
        let bad = r#"
[tools."email.send"]
effect = "write"
prepare_locally = true
commit_requires_authorization = true
[tools."email.send".equivalence]
case_insensitive_fields = ["to"]
"#;
        let err = PolicyEngine::from_toml_str(bad)
            .expect_err("must reject non-strict equivalence on write tools");
        assert!(matches!(err, SpecflowError::InvalidConfig(_)));
    }
}
