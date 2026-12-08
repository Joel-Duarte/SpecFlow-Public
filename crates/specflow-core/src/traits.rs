use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::clock::MonoTime;
use crate::error::Result;
use crate::types::{
    ActionId, AuthContext, Candidate, CanonicalArgs, CompiledContext, PolicyEpoch, PrincipalId,
    SchemaVersion, SessionId, SourceVersion, TenantId, ToolCallRequest, ToolCallResponse, ToolId,
    ToolSpec, TranscriptDelta, TurnRef,
};

pub type BoxFuture<'a, T> = Pin<Box<dyn Future<Output = T> + Send + 'a>>;

#[derive(Debug, Clone)]
pub struct PredictionInput<'a> {
    pub delta: &'a TranscriptDelta,
    pub auth: &'a AuthContext,
    pub assistant_context: Option<&'a str>,
    pub catalog_version: u64,
    pub now_mono: MonoTime,
    pub now_wall: DateTime<Utc>,
}

pub trait Predictor: Send + Sync {
    fn update(&mut self, input: &PredictionInput<'_>) -> Vec<Candidate>;
    fn on_catalog_changed(&mut self, catalog: &[ToolSpec]);
    fn reset_session(&mut self, session: &SessionId);
}

pub trait ArgumentResolver: Send + Sync {
    fn candidates(
        &self,
        input: &PredictionInput<'_>,
        tool: &ToolSpec,
        argument: &str,
        limit: usize,
    ) -> Vec<Value>;
}

pub trait ToolExecutor: Send + Sync {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>>;
    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>>;
    fn cancel_hint(&self, turn: &TurnRef, tool: &ToolId) -> BoxFuture<'_, ()>;
    fn health(&self) -> BoxFuture<'_, Result<()>>;
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncCursor {
    pub source_id: String,
    pub cursor: String,
    pub etag: Option<String>,
    pub source_version: SourceVersion,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KnowledgeRecord {
    pub tenant: TenantId,
    pub principal: PrincipalId,
    pub scope_fingerprint: String,
    pub source_id: String,
    pub record_id: String,
    pub provenance: String,
    pub source_version: SourceVersion,
    pub policy_epoch: PolicyEpoch,
    pub observed_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub payload: Value,
    pub searchable_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KnowledgeQuery {
    pub auth: AuthContext,
    pub source_id: Option<String>,
    pub text_query: Option<String>,
    pub limit: usize,
    pub now_wall: DateTime<Utc>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SyncDelta {
    pub source_id: String,
    pub expected_cursor: Option<String>,
    pub next_cursor: SyncCursor,
    pub upserts: Vec<KnowledgeRecord>,
    pub deletes: Vec<String>,
}

pub trait LocalKnowledgeStore: Send + Sync {
    fn query_view(&self, query: KnowledgeQuery) -> BoxFuture<'_, Result<Vec<KnowledgeRecord>>>;
    fn upsert_records(
        &self,
        source_id: String,
        records: Vec<KnowledgeRecord>,
        cursor: Option<SyncCursor>,
    ) -> BoxFuture<'_, Result<usize>>;
    fn apply_delta(&self, delta: SyncDelta) -> BoxFuture<'_, Result<usize>>;
    fn revoke_principal(
        &self,
        tenant: TenantId,
        principal: PrincipalId,
    ) -> BoxFuture<'_, Result<usize>>;
    fn delete_source(&self, source_id: String) -> BoxFuture<'_, Result<usize>>;
    fn cursor(&self, source_id: String) -> BoxFuture<'_, Result<Option<SyncCursor>>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActionState {
    Draft,
    Prepared,
    IntentVerified,
    Authorized,
    Committing,
    Committed,
    Revised,
    Expired,
    Rejected,
    Cancelled,
    Failed,
    UnknownOutcome,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedActionRecord {
    pub action_id: ActionId,
    pub tenant: TenantId,
    pub principal: PrincipalId,
    pub tool: ToolId,
    pub schema_version: SchemaVersion,
    pub canonical_args: CanonicalArgs,
    pub human_preview: String,
    pub plan_hash: String,
    pub source_versions: BTreeMap<String, SourceVersion>,
    pub policy_epoch: PolicyEpoch,
    pub idempotency_key: String,
    pub state: ActionState,
    pub created_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub detail: Option<String>,
}

pub trait WriteLedger: Send + Sync {
    fn create_draft(&self, record: PreparedActionRecord) -> BoxFuture<'_, Result<()>>;
    fn transition(
        &self,
        action_id: ActionId,
        from: ActionState,
        to: ActionState,
        detail: Option<String>,
    ) -> BoxFuture<'_, Result<()>>;
    fn get(&self, action_id: ActionId) -> BoxFuture<'_, Result<Option<PreparedActionRecord>>>;
    fn list_unresolved(&self) -> BoxFuture<'_, Result<Vec<PreparedActionRecord>>>;
    fn mark_unknown_outcome(
        &self,
        action_id: ActionId,
        reason: String,
    ) -> BoxFuture<'_, Result<()>>;
    fn reconcile(
        &self,
        action_id: ActionId,
        final_state: ActionState,
        detail: String,
    ) -> BoxFuture<'_, Result<()>>;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostCapabilities {
    pub mcp_only: bool,
    pub pre_response_hook: bool,
    pub streaming_context_updates: bool,
    pub observe_partials: bool,
}

pub trait HostAdapter: Send + Sync {
    fn capabilities(&self) -> HostCapabilities;
    fn on_evidence_ready(&self, context: &CompiledContext);
    fn before_response(&self, turn: &TurnRef, context: Option<&CompiledContext>);
}
