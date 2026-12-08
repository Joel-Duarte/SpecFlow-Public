use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hash::{Hash, Hasher};

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::predict::slots::ArgValueState;
use sha2::{Digest, Sha256};

use crate::clock::MonoTime;
use crate::error::{Result, SpecflowError};

macro_rules! string_id {
    ($name:ident) => {
        #[derive(
            Debug, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
        )]
        #[serde(transparent)]
        pub struct $name(pub String);

        impl $name {
            pub fn new(value: impl Into<String>) -> Self {
                Self(value.into())
            }

            pub fn as_str(&self) -> &str {
                &self.0
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }
    };
}

string_id!(SessionId);
string_id!(PrincipalId);
string_id!(TenantId);
string_id!(ToolId);
string_id!(UpstreamId);
string_id!(SchemaVersion);
string_id!(SourceVersion);
string_id!(ActionId);

#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct PolicyEpoch(pub u64);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct TurnRef {
    pub session: SessionId,
    pub turn: u64,
    pub revision: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct AuthContext {
    pub tenant: TenantId,
    pub principal: PrincipalId,
    pub scopes: BTreeSet<String>,
    pub policy_epoch: PolicyEpoch,
    pub locale: String,
    pub timezone: String,
}

impl AuthContext {
    pub fn scope_fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        for scope in &self.scopes {
            hasher.update(scope.as_bytes());
            hasher.update([0u8]);
        }
        hex_encode(&hasher.finalize())
    }

    pub fn has_scopes(&self, required: &BTreeSet<String>) -> bool {
        required.is_subset(&self.scopes)
    }

    pub fn is_identified(&self) -> bool {
        !self.tenant.as_str().is_empty() && !self.principal.as_str().is_empty()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CanonicalArgs {
    raw: String,
}

impl CanonicalArgs {
    pub fn from_value(value: &Value) -> Result<Self> {
        let mut out = String::new();
        write_canonical_json(value, &mut out)?;
        Ok(Self { raw: out })
    }

    pub fn empty_object() -> Self {
        Self {
            raw: "{}".to_owned(),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.raw
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.raw.as_bytes()
    }

    pub fn to_value(&self) -> Result<Value> {
        serde_json::from_str(&self.raw)
            .map_err(|err| SpecflowError::InvalidSchema(format!("invalid canonical json: {err}")))
    }
}

impl Default for CanonicalArgs {
    fn default() -> Self {
        Self::empty_object()
    }
}

impl PartialEq for CanonicalArgs {
    fn eq(&self, other: &Self) -> bool {
        self.raw.as_bytes() == other.raw.as_bytes()
    }
}

impl Eq for CanonicalArgs {}

impl Hash for CanonicalArgs {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.raw.as_bytes().hash(state);
    }
}

fn write_canonical_json(value: &Value, out: &mut String) -> Result<()> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(num) => {
            if let Some(i) = num.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = num.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = num.as_f64() {
                if !f.is_finite() {
                    return Err(SpecflowError::InvalidSchema(
                        "non-finite JSON number cannot be canonicalized".to_owned(),
                    ));
                }
                if f == 0.0 {
                    out.push('0');
                } else {
                    out.push_str(&serde_json::to_string(&f).map_err(|err| {
                        SpecflowError::InvalidSchema(format!("number serialization failed: {err}"))
                    })?);
                }
            } else {
                out.push_str(&num.to_string());
            }
        }
        Value::String(s) => {
            let escaped = serde_json::to_string(s).map_err(|err| {
                SpecflowError::InvalidSchema(format!("string serialization failed: {err}"))
            })?;
            out.push_str(&escaped);
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out)?;
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            for (idx, (k, v)) in entries.into_iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let escaped = serde_json::to_string(k).map_err(|err| {
                    SpecflowError::InvalidSchema(format!("key serialization failed: {err}"))
                })?;
                out.push_str(&escaped);
                out.push(':');
                write_canonical_json(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscriptDelta {
    pub turn: TurnRef,
    pub stable_prefix_bytes: usize,
    pub text: String,
    pub is_final: bool,
    pub audio_end_sample: u64,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssistantDelta {
    pub turn: TurnRef,
    pub text: String,
    pub is_final: bool,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioFrameRef {
    pub session: SessionId,
    pub turn: u64,
    pub sample_offset: u64,
    pub sample_rate_hz: u32,
    pub num_samples: u32,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnEnded {
    pub turn: TurnRef,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BargeIn {
    pub session: SessionId,
    pub turn: u64,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Approval {
    pub action_id: ActionId,
    pub plan_hash: String,
    pub principal: PrincipalId,
    pub auth_context: AuthContext,
    pub expires_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegistryChanged {
    pub upstream: UpstreamId,
    pub catalog_version: u64,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResourceChanged {
    pub upstream: UpstreamId,
    pub source_id: String,
    pub source_version: SourceVersion,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExternalCandidateHint {
    pub turn: TurnRef,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub confidence_milli: u16,
    pub source: String,
    pub observed_at: MonoTime,
}

impl ExternalCandidateHint {
    pub fn confidence(&self) -> f32 {
        (f32::from(self.confidence_milli) / 1000.0).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CandidateSource {
    RustMicro,
    ExternalHint(String),
    AssistantStream,
    DependentGraph,
    HistoryContext,
}

impl CandidateSource {
    pub fn label(&self) -> &str {
        match self {
            Self::RustMicro => "rust_micro",
            Self::ExternalHint(src) => src.as_str(),
            Self::AssistantStream => "assistant_stream",
            Self::DependentGraph => "dependent_graph",
            Self::HistoryContext => "history_context",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionClosed {
    pub session: SessionId,
    pub observed_at: MonoTime,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    TranscriptDelta(TranscriptDelta),
    AssistantDelta(AssistantDelta),
    AudioFrameRef(AudioFrameRef),
    ExternalCandidateHint(ExternalCandidateHint),
    TurnEnded(TurnEnded),
    BargeIn(BargeIn),
    Approval(Approval),
    RegistryChanged(RegistryChanged),
    ResourceChanged(ResourceChanged),
    SessionClosed(SessionClosed),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSchema {
    pub version: SchemaVersion,
    pub input_schema: Value,
    pub output_schema: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub id: ToolId,
    pub upstream: UpstreamId,
    pub name: String,
    pub description: String,
    pub schema: ToolSchema,
    pub required_scopes: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    pub turn: TurnRef,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    #[serde(default)]
    pub arg_states: BTreeMap<String, ArgValueState<Value>>,
    pub p_tool: f32,
    pub p_args_given_tool: f32,
    pub p_stable_given_args: f32,
    pub ready: bool,
    pub predicted_remaining_ms: u32,
    pub deadline: MonoTime,
}

impl Candidate {
    pub fn joint_confidence(&self) -> f32 {
        (self.p_tool * self.p_args_given_tool * self.p_stable_given_args).clamp(0.0, 1.0)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadLifecycleState {
    Observed,
    Candidate,
    PolicyChecked,
    InFlight,
    Completed,
    Verified,
    Served,
    Injected,
    Abstained,
    Rejected,
    Stale,
    Cancelled,
    Failed,
    Discarded,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub source: ToolId,
    pub record_id: String,
    pub observed_at: DateTime<Utc>,
    pub observed_mono: MonoTime,
    pub expires_at: DateTime<Utc>,
    pub expires_mono: MonoTime,
    pub source_version: SourceVersion,
    pub policy_epoch: PolicyEpoch,
    pub tenant: TenantId,
    pub principal: PrincipalId,
    pub scope_fingerprint: String,
    pub verified_for: Value,
    pub data: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompiledContext {
    pub turn: TurnRef,
    pub evidence: Vec<EvidenceItem>,
    pub complete: bool,
    pub estimated_tokens: usize,
    pub untrusted_boundary: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCallOrigin {
    CacheHit,
    InFlightJoin,
    LocalMemory,
    Upstream,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallRequest {
    pub turn: Option<TurnRef>,
    pub auth: AuthContext,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub idempotency_key: Option<String>,
    pub deadline: Option<MonoTime>,
    pub speculative: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCallResponse {
    pub tool: ToolId,
    pub schema_version: SchemaVersion,
    pub source_version: SourceVersion,
    pub payload: Value,
    pub is_error: bool,
    pub observed_at: DateTime<Utc>,
    pub observed_mono: MonoTime,
    pub origin: ToolCallOrigin,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PreparedOpStatus {
    Ready,
    InFlight,
    Stale,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedReadSummary {
    pub id: String,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub status: PreparedOpStatus,
    pub parent_id: Option<String>,
    pub confidence: f32,
    pub source_version: SourceVersion,
    pub result_preview: Option<String>,
    pub evidence_record_id: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedWriteSummary {
    pub id: String,
    pub action_id: ActionId,
    pub plan_hash: String,
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub state: crate::actions::ActionState,
    pub prerequisites_ready: Vec<String>,
    pub requires_approval: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceBundleSummary {
    pub bundle_id: String,
    pub op_ids: Vec<String>,
    pub complete: bool,
    pub deterministic_selectable: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreparedSnapshot {
    pub turn: TurnRef,
    pub reads: Vec<PreparedReadSummary>,
    pub writes: Vec<PreparedWriteSummary>,
    pub bundles: Vec<EvidenceBundleSummary>,
    pub compiled_context: Option<CompiledContext>,
    pub deterministic_read_ids: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "outcome", rename_all = "snake_case")]
pub enum SelectedOpOutcome {
    Served {
        id: String,
        tool: ToolId,
        args: CanonicalArgs,
        response: ToolCallResponse,
        origin: ToolCallOrigin,
    },
    WriteRequiresAuthorization {
        id: String,
        action_id: ActionId,
        plan_hash: String,
        tool: ToolId,
        args: CanonicalArgs,
        state: crate::actions::ActionState,
    },
    FallbackRequired {
        id: String,
        reason: String,
    },
}
