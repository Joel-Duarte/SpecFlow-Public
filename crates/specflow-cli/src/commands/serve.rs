use std::collections::{BTreeMap, BTreeSet};
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use chrono::Duration as ChronoDuration;
use clap::{Args, ValueEnum};
use serde_json::{Map, Value, json};
use specflow_core::actions::{ActionState, PrepareRequest};
use specflow_core::clock::{Clock, SystemClock};
use specflow_core::config::{McpTransport, OperationMode, SpecflowConfig};
use specflow_core::engine::SpecflowEngine;
use specflow_core::error::{Result as CoreResult, SpecflowError};
use specflow_core::fast_path::FastPathRegistry;
use specflow_core::ingest::IngestOutcome;
use specflow_core::policy::{PolicyEngine, ToolPolicy};
use specflow_core::predict::{L1ModelWeights, MicroPredictor};
use specflow_core::traits::{
    BoxFuture, KnowledgeRecord, LocalKnowledgeStore, SyncCursor, ToolExecutor, WriteLedger,
};
use specflow_core::types::{
    ActionId, Approval, AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, SourceVersion,
    TenantId, ToolCallRequest, ToolCallResponse, ToolId, ToolSpec, TurnRef, UpstreamId,
};
use specflow_mcp::{
    GatewayToolHandler, HttpBindConfig, HttpUpstreamConfig, McpUpstreamClient, RunningHttpServer,
    SpecflowMcpServer, StaticIdentityMapper, StdioUpstreamConfig, UpstreamGatewayAdapter,
    UpstreamResource, UpstreamResourceContent, serve_stdio, spawn_http_server,
};
use specflow_memory::{
    SqliteKnowledgeStore, SqliteWorker, SqliteWriteLedger, SyncSourceConfig, SyncSourceStatus,
};
use tokio::sync::Semaphore;
use tracing::{info, warn};

use crate::commands::{CliError, CliResult, load_config, load_policy, resolve_policy_path};
use crate::fast_path_templates::build_default_fast_path_registry;
use crate::sidecar_ipc::{
    SidecarConfig, SidecarHandle, SidecarRequest, SidecarRpcHandler, err_response, ok_response,
    start_sidecar_rpc,
};

const DEFAULT_WRITE_PREPARE_TTL_MS: u64 = 60_000;
const L2_RECORD_TTL_SECS: i64 = 600;
const DEFAULT_L2_RESOURCES: [&str; 2] = ["calendar://events/upcoming", "files://notes/index"];
const AUTO_SYNC_TOOL_IDS: [&str; 3] = [
    "calendar.list_events",
    "calendar.next_event",
    "files.search",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum ServeMode {
    Baseline,
    Observe,
    CacheOnly,
    Transparent,
    Memory,
    Inject,
    PreparedWrites,
    Oracle,
}

impl ServeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Baseline => "baseline",
            Self::Observe => "observe",
            Self::CacheOnly => "cache-only",
            Self::Transparent => "transparent",
            Self::Memory => "memory",
            Self::Inject => "inject",
            Self::PreparedWrites => "prepared-writes",
            Self::Oracle => "oracle",
        }
    }

    fn from_operation_mode(mode: OperationMode) -> Self {
        match mode {
            OperationMode::Observe => Self::Observe,
            OperationMode::Transparent => Self::Transparent,
            OperationMode::Inject => Self::Inject,
        }
    }

    fn enables_l2(self) -> bool {
        matches!(
            self,
            Self::Memory | Self::Inject | Self::PreparedWrites | Self::Oracle
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum McpTransportArg {
    Stdio,
    StreamableHttp,
}

#[derive(Debug, Args)]
pub struct ServeArgs {
    #[arg(long, default_value = "examples/specflow.toml")]
    pub config: PathBuf,
    #[arg(long)]
    pub reference_time: Option<chrono::DateTime<chrono::Utc>>,
    #[arg(long)]
    pub reference_date: Option<String>,
    #[arg(long, default_value = "UTC")]
    pub timezone: String,
    #[arg(long)]
    pub policy: Option<PathBuf>,
    #[arg(long, value_enum)]
    pub mode: Option<ServeMode>,
    #[arg(long, default_value_t = false)]
    pub allow_oracle: bool,
    #[arg(long)]
    pub upstream_http: Option<String>,
    #[arg(long)]
    pub upstream_http_token: Option<String>,
    #[arg(long)]
    pub upstream_stdio: Option<String>,
    #[arg(long = "upstream-stdio-arg")]
    pub upstream_stdio_args: Vec<String>,
    #[arg(long, default_value = "upstream")]
    pub upstream_name: String,
    #[arg(long, default_value_t = false)]
    pub namespace_upstream_tools: bool,
    #[arg(long, value_enum)]
    pub mcp_transport: Option<McpTransportArg>,
    #[arg(long)]
    pub mcp_bind: Option<SocketAddr>,
    #[arg(long, default_value = "/mcp")]
    pub mcp_path: String,
    #[arg(long)]
    pub mcp_auth_token: Option<String>,
    #[cfg(unix)]
    #[arg(long)]
    pub sidecar_socket: Option<PathBuf>,
    #[arg(long)]
    pub sidecar_tcp: Option<SocketAddr>,
    #[arg(long)]
    pub sidecar_token: Option<String>,
    #[arg(long)]
    pub l1_weights: Option<PathBuf>,
    #[arg(long)]
    pub sqlite_db: Option<PathBuf>,
    #[arg(long, default_value = "lab-tenant")]
    pub tenant: String,
    #[arg(long, default_value = "lab-user")]
    pub principal: String,
    #[arg(long)]
    pub scopes: Option<String>,
    #[arg(long)]
    pub max_speculative_concurrency: Option<usize>,
    #[arg(long)]
    pub min_joint_confidence: Option<f32>,
    #[arg(long, default_value_t = false)]
    pub enable_zero_llm_fast_path: bool,
}

struct UnconfiguredExecutor;

impl ToolExecutor for UnconfiguredExecutor {
    fn list_tools(&self) -> BoxFuture<'_, CoreResult<Vec<ToolSpec>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, CoreResult<ToolCallResponse>> {
        Box::pin(async move {
            Err(SpecflowError::Unavailable(format!(
                "no upstream MCP configured for tool '{}'",
                req.tool
            )))
        })
    }

    fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    fn health(&self) -> BoxFuture<'_, CoreResult<()>> {
        Box::pin(async { Ok(()) })
    }
}

struct IsolatedExecutor {
    inner: Arc<dyn ToolExecutor>,
    speculative_permits: Arc<Semaphore>,
    ordinary_permits: Arc<Semaphore>,
}

impl IsolatedExecutor {
    fn new(
        inner: Arc<dyn ToolExecutor>,
        max_speculative_concurrency: usize,
        max_ordinary_concurrency: usize,
    ) -> Self {
        Self {
            inner,
            speculative_permits: Arc::new(Semaphore::new(max_speculative_concurrency.max(1))),
            ordinary_permits: Arc::new(Semaphore::new(max_ordinary_concurrency.max(1))),
        }
    }
}

impl ToolExecutor for IsolatedExecutor {
    fn list_tools(&self) -> BoxFuture<'_, CoreResult<Vec<ToolSpec>>> {
        self.inner.list_tools()
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, CoreResult<ToolCallResponse>> {
        let inner = Arc::clone(&self.inner);
        let spec_sem = Arc::clone(&self.speculative_permits);
        let ord_sem = Arc::clone(&self.ordinary_permits);
        Box::pin(async move {
            if req.speculative {
                let _permit = spec_sem.try_acquire_owned().map_err(|_| {
                    SpecflowError::Unavailable("speculative concurrency pool saturated".to_owned())
                })?;
                inner.call(req).await
            } else {
                let _permit = ord_sem.acquire_owned().await.map_err(|_| {
                    SpecflowError::Unavailable("ordinary request pool closed".to_owned())
                })?;
                inner.call(req).await
            }
        })
    }

    fn cancel_hint(&self, turn: &TurnRef, tool: &ToolId) -> BoxFuture<'_, ()> {
        self.inner.cancel_hint(turn, tool)
    }

    fn health(&self) -> BoxFuture<'_, CoreResult<()>> {
        self.inner.health()
    }
}

struct EngineGatewayHandler {
    engine: Arc<SpecflowEngine>,
    upstream: Option<Arc<McpUpstreamClient>>,
}

impl GatewayToolHandler for EngineGatewayHandler {
    fn list_tools(&self) -> BoxFuture<'_, CoreResult<Vec<ToolSpec>>> {
        let engine = Arc::clone(&self.engine);
        let upstream = self.upstream.clone();
        Box::pin(async move {
            let Some(client) = upstream else {
                return Ok(Vec::new());
            };
            let specs = client.list_tools().await?;
            engine.register_tools(specs.clone());
            Ok(specs)
        })
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, CoreResult<ToolCallResponse>> {
        let engine = Arc::clone(&self.engine);
        Box::pin(async move { engine.call(req).await })
    }

    fn list_resources(&self) -> BoxFuture<'_, CoreResult<Vec<UpstreamResource>>> {
        let upstream = self.upstream.clone();
        Box::pin(async move {
            match upstream {
                Some(client) => client.list_resources().await,
                None => Ok(Vec::new()),
            }
        })
    }

    fn read_resource(&self, uri: &str) -> BoxFuture<'_, CoreResult<Vec<UpstreamResourceContent>>> {
        let upstream = self.upstream.clone();
        let uri = uri.to_owned();
        Box::pin(async move {
            match upstream {
                Some(client) => client.read_resource(&uri).await,
                None => Err(SpecflowError::Unavailable(format!(
                    "no upstream configured for resource '{uri}'"
                ))),
            }
        })
    }

    fn select_prepared(
        &self,
        turn: &TurnRef,
        ids: &[String],
        auth: &AuthContext,
    ) -> BoxFuture<'_, CoreResult<Vec<specflow_core::types::SelectedOpOutcome>>> {
        let engine = Arc::clone(&self.engine);
        let turn = turn.clone();
        let ids = ids.to_vec();
        let auth = auth.clone();
        Box::pin(async move {
            let effective_auth = engine.effective_session_auth(&turn.session, &auth)?;
            engine
                .select_prepared_ops(
                    &turn.session,
                    turn.turn,
                    turn.revision,
                    &ids,
                    &effective_auth,
                )
                .await
        })
    }
}

struct EmptyGatewayHandler;

impl GatewayToolHandler for EmptyGatewayHandler {
    fn list_tools(&self) -> BoxFuture<'_, CoreResult<Vec<ToolSpec>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, CoreResult<ToolCallResponse>> {
        Box::pin(async move {
            Err(SpecflowError::Unavailable(format!(
                "no upstream MCP configured for tool '{}'",
                req.tool
            )))
        })
    }
}

struct PrepareWriteInput {
    tool: ToolId,
    args: Value,
    session: Option<specflow_core::types::SessionId>,
    action_id: Option<ActionId>,
    ttl_ms: Option<u64>,
    human_preview: Option<String>,
    auth_override: Option<AuthContext>,
}

struct EngineRuntime {
    engine: Option<Arc<SpecflowEngine>>,
    knowledge_store: Option<Arc<SqliteKnowledgeStore>>,
    write_ledger: Option<Arc<SqliteWriteLedger>>,
    ingest_task: Option<tokio::task::JoinHandle<()>>,
}

struct ServeRpcState {
    mode: ServeMode,
    oracle_enabled: bool,
    engine: Option<Arc<SpecflowEngine>>,
    upstream: Option<Arc<McpUpstreamClient>>,
    knowledge_store: Option<Arc<SqliteKnowledgeStore>>,
    write_ledger: Option<Arc<SqliteWriteLedger>>,
    default_auth: AuthContext,
    clock: Arc<dyn Clock>,
    ingested_events: Arc<AtomicU64>,
    next_manual_action_seq: AtomicU64,
    fast_path_registry: Option<Arc<FastPathRegistry>>,
}

impl ServeRpcState {
    fn resolve_auth(&self, auth_override: Option<AuthContext>) -> CoreResult<AuthContext> {
        let Some(auth) = auth_override else {
            return Ok(self.default_auth.clone());
        };
        if !auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "missing tenant or principal identity".to_owned(),
            ));
        }
        if auth.tenant != self.default_auth.tenant
            || auth.principal != self.default_auth.principal
            || auth.policy_epoch != self.default_auth.policy_epoch
        {
            return Err(SpecflowError::Unauthorized(
                "multi-tenant or cross-principal auth_context is not supported in single-user research alpha; run one gateway per principal".to_owned(),
            ));
        }
        if !auth.scopes.is_subset(&self.default_auth.scopes) {
            return Err(SpecflowError::Unauthorized(
                "auth_context scopes exceed configured single-user gateway scope ceiling"
                    .to_owned(),
            ));
        }
        Ok(auth)
    }

    async fn handle_sync_l2(
        &self,
        upstream_filter: Option<String>,
        resource_uri: Option<String>,
        force: bool,
        auth_override: Option<AuthContext>,
    ) -> Value {
        if !self.mode.enables_l2() {
            let mut map = Map::new();
            map.insert("synced_records".to_owned(), json!(0));
            map.insert("resources".to_owned(), json!([]));
            map.insert("skipped".to_owned(), json!(true));
            return ok_response(map);
        }

        let (Some(upstream), Some(store)) = (&self.upstream, &self.knowledge_store) else {
            let mut map = Map::new();
            map.insert("synced_records".to_owned(), json!(0));
            map.insert("resources".to_owned(), json!([]));
            map.insert("skipped".to_owned(), json!(true));
            return ok_response(map);
        };

        if let Some(requested_upstream) = upstream_filter.as_deref()
            && requested_upstream != upstream.upstream_id().as_str()
        {
            let mut map = Map::new();
            map.insert("synced_records".to_owned(), json!(0));
            map.insert("resources".to_owned(), json!([]));
            map.insert("skipped".to_owned(), json!(true));
            return ok_response(map);
        }

        let auth = match self.resolve_auth(auth_override) {
            Ok(auth) => auth,
            Err(err) => return err_response(err.to_string()),
        };
        let uris: Vec<String> = match resource_uri {
            Some(uri) => vec![uri],
            None => DEFAULT_L2_RESOURCES
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        };

        let now = self.clock.now_wall();
        let expires_at = now + ChronoDuration::seconds(L2_RECORD_TTL_SECS);
        let mut total_records = 0usize;
        let mut synced_resources = Vec::new();

        for uri in uris {
            let contents = match upstream.read_resource(&uri).await {
                Ok(c) => c,
                Err(err) => {
                    return err_response(format!(
                        "failed to read upstream resource '{uri}': {err}"
                    ));
                }
            };

            let Some(text) = contents.into_iter().find_map(|c| c.text) else {
                continue;
            };
            let payload: Value = match serde_json::from_str(&text) {
                Ok(v) => v,
                Err(_) => Value::String(text),
            };
            let source_version = payload
                .get("source_version")
                .and_then(Value::as_str)
                .map(SourceVersion::new)
                .unwrap_or_else(|| SourceVersion::new("v1"));

            match sync_resource_into_store(
                store,
                &uri,
                &payload,
                &source_version,
                &auth,
                now,
                expires_at,
            )
            .await
            {
                Ok(count) => {
                    total_records += count;
                    synced_resources.push(uri);
                }
                Err(err) => {
                    return err_response(format!("failed to persist L2 resource '{uri}': {err}"));
                }
            }
        }

        if force && let Some(engine) = &self.engine {
            engine.invalidate_cache_generation();
        }

        let mut map = Map::new();
        map.insert("synced_records".to_owned(), json!(total_records));
        map.insert("resources".to_owned(), json!(synced_resources));
        map.insert("skipped".to_owned(), json!(false));
        ok_response(map)
    }

    async fn handle_prepare_write(&self, input: PrepareWriteInput) -> Value {
        let Some(engine) = &self.engine else {
            return err_response("prepare_write is unavailable in baseline mode");
        };
        let auth = match self.resolve_auth(input.auth_override) {
            Ok(auth) => auth,
            Err(err) => return err_response(err.to_string()),
        };
        let spec = match self.resolve_tool_spec(&input.tool).await {
            Ok(spec) => spec,
            Err(err) => return err_response(err.to_string()),
        };

        let seq = self.next_manual_action_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let resolved_action_id = input.action_id.unwrap_or_else(|| {
            let sess = input
                .session
                .as_ref()
                .map(|s| s.as_str())
                .unwrap_or("sidecar");
            ActionId::new(format!("prep-{sess}-{seq}"))
        });

        let req = PrepareRequest {
            action_id: resolved_action_id,
            auth: auth.clone(),
            tool: spec,
            args: input.args,
            source_versions: BTreeMap::new(),
            ttl_ms: input.ttl_ms.unwrap_or(DEFAULT_WRITE_PREPARE_TTL_MS),
            human_preview: input.human_preview,
        };

        match engine.prepare_write(req).await {
            Ok(action) => {
                if let Some(sess) = &input.session {
                    engine.register_session_prepared_action(sess, action.action_id.clone(), &auth);
                }
                let mut map = Map::new();
                map.insert(
                    "action".to_owned(),
                    serde_json::to_value(action).unwrap_or(Value::Null),
                );
                ok_response(map)
            }
            Err(err) => err_response(err.to_string()),
        }
    }

    async fn handle_authorize_commit(&self, approval: Approval) -> Value {
        let (Some(engine), Some(ledger)) = (&self.engine, &self.write_ledger) else {
            return err_response("authorize_commit is unavailable in baseline mode");
        };

        let record = match ledger.get(approval.action_id.clone()).await {
            Ok(Some(rec)) => rec,
            Ok(None) => {
                return err_response(format!(
                    "prepared action '{}' not found",
                    approval.action_id
                ));
            }
            Err(err) => return err_response(err.to_string()),
        };

        if approval.plan_hash != record.plan_hash {
            return err_response(format!(
                "approval plan_hash mismatch for action '{}'",
                approval.action_id
            ));
        }

        let mut current = record;
        if current.state == ActionState::Prepared {
            let final_args = match current.canonical_args.to_value() {
                Ok(v) => v,
                Err(err) => return err_response(err.to_string()),
            };
            match engine
                .verify_write_intent(
                    &current.action_id,
                    &final_args,
                    &current.source_versions,
                    &approval.auth_context,
                )
                .await
            {
                Ok(verified) => current = verified,
                Err(err) => return err_response(err.to_string()),
            }
        }

        if current.state == ActionState::IntentVerified {
            match engine
                .authorize_write(&approval, &current.source_versions)
                .await
            {
                Ok(authorized) => current = authorized,
                Err(err) => return err_response(err.to_string()),
            }
        } else if current.state == ActionState::Authorized {
            if self.clock.now_wall() > approval.expires_at {
                return err_response(format!(
                    "approval for action '{}' has expired",
                    approval.action_id
                ));
            }
            if approval.principal != current.principal
                || approval.auth_context.tenant != current.tenant
                || approval.auth_context.principal != current.principal
                || approval.auth_context.policy_epoch != current.policy_epoch
            {
                return err_response(format!(
                    "approval identity mismatch for action '{}'",
                    approval.action_id
                ));
            }
        } else {
            return err_response(format!(
                "action '{}' cannot be authorized from state {:?}",
                approval.action_id, current.state
            ));
        }

        match engine
            .commit_write(&approval.action_id, &approval.auth_context, None)
            .await
        {
            Ok(response) => {
                let state = if response.is_error {
                    "failed"
                } else {
                    "committed"
                };
                let mut map = Map::new();
                map.insert("action_id".to_owned(), json!(approval.action_id.as_str()));
                map.insert("state".to_owned(), json!(state));
                map.insert("plan_hash".to_owned(), json!(current.plan_hash));
                map.insert(
                    "response".to_owned(),
                    serde_json::to_value(response).unwrap_or(Value::Null),
                );
                ok_response(map)
            }
            Err(err) => err_response(err.to_string()),
        }
    }

    async fn resolve_tool_spec(&self, tool: &ToolId) -> CoreResult<ToolSpec> {
        if let Some(upstream) = &self.upstream {
            let specs = upstream.list_tools().await?;
            if let Some(found) = specs.into_iter().find(|s| &s.id == tool) {
                return Ok(found);
            }
        }
        Err(SpecflowError::InvalidSchema(format!(
            "tool '{}' not found in upstream catalog",
            tool
        )))
    }
}

impl SidecarRpcHandler for ServeRpcState {
    fn handle(&self, req: SidecarRequest) -> BoxFuture<'_, Value> {
        Box::pin(async move {
            match req {
                SidecarRequest::LegacyIngest { event } => {
                    self.ingested_events.fetch_add(1, Ordering::Relaxed);
                    let Some(engine) = &self.engine else {
                        return json!({ "ok": true });
                    };
                    match engine.try_ingest_with_auth(event, self.default_auth.clone()) {
                        IngestOutcome::Enqueued => json!({ "ok": true }),
                        IngestOutcome::DroppedFull => err_response("queue_full"),
                        IngestOutcome::DroppedClosed => err_response("ingest_closed"),
                    }
                }
                SidecarRequest::Ingest {
                    event,
                    auth_context,
                } => {
                    self.ingested_events.fetch_add(1, Ordering::Relaxed);
                    let Some(engine) = &self.engine else {
                        let mut map = Map::new();
                        map.insert("outcome".to_owned(), json!("enqueued"));
                        return ok_response(map);
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    match engine.try_ingest_with_auth(event, auth) {
                        IngestOutcome::Enqueued => {
                            let mut map = Map::new();
                            map.insert("outcome".to_owned(), json!("enqueued"));
                            ok_response(map)
                        }
                        IngestOutcome::DroppedFull => err_response("queue_full"),
                        IngestOutcome::DroppedClosed => err_response("ingest_closed"),
                    }
                }
                SidecarRequest::BeforeResponse {
                    session,
                    turn,
                    revision,
                    final_text,
                    auth_context,
                } => {
                    let Some(engine) = &self.engine else {
                        let mut map = Map::new();
                        map.insert("compiled_context".to_owned(), Value::Null);
                        map.insert("prepared_actions".to_owned(), json!([]));
                        map.insert("trace".to_owned(), Value::Null);
                        return ok_response(map);
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    let (compiled, prepared, trace) = engine
                        .before_response_snapshot(
                            &session,
                            turn,
                            revision,
                            final_text.as_deref(),
                            &auth,
                        )
                        .await;
                    let fast_path_decision = match (&self.fast_path_registry, &compiled) {
                        (Some(registry), Some(ctx)) => {
                            let turn_ref = TurnRef {
                                session: session.clone(),
                                turn,
                                revision,
                            };
                            Some(engine.evaluate_fast_path(
                                registry,
                                &turn_ref,
                                &auth,
                                ctx,
                                final_text.as_deref(),
                                true,
                            ))
                        }
                        _ => None,
                    };
                    let mut map = Map::new();
                    map.insert(
                        "compiled_context".to_owned(),
                        serde_json::to_value(compiled).unwrap_or(Value::Null),
                    );
                    map.insert(
                        "prepared_actions".to_owned(),
                        serde_json::to_value(prepared).unwrap_or(Value::Array(Vec::new())),
                    );
                    map.insert(
                        "trace".to_owned(),
                        serde_json::to_value(trace).unwrap_or(Value::Null),
                    );
                    if let Some(fp) = fast_path_decision {
                        map.insert(
                            "fast_path".to_owned(),
                            serde_json::to_value(fp).unwrap_or(Value::Null),
                        );
                    }
                    ok_response(map)
                }
                SidecarRequest::PreparedSnapshot {
                    session,
                    turn,
                    revision,
                    final_text,
                    auth_context,
                } => {
                    let Some(engine) = &self.engine else {
                        return ok_response(Map::from_iter([("snapshot".to_owned(), Value::Null)]));
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    let snapshot = engine
                        .prepared_snapshot(&session, turn, revision, final_text.as_deref(), &auth)
                        .await;
                    let mut map = Map::new();
                    map.insert(
                        "snapshot".to_owned(),
                        serde_json::to_value(snapshot).unwrap_or(Value::Null),
                    );
                    ok_response(map)
                }
                SidecarRequest::SelectPrepared {
                    session,
                    turn,
                    revision,
                    ids,
                    auth_context,
                } => {
                    let Some(engine) = &self.engine else {
                        return err_response("prepared selection unavailable in current mode");
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    match engine
                        .select_prepared_ops(&session, turn, revision, &ids, &auth)
                        .await
                    {
                        Ok(outcomes) => {
                            let mut map = Map::new();
                            map.insert(
                                "outcomes".to_owned(),
                                serde_json::to_value(outcomes).unwrap_or(Value::Array(Vec::new())),
                            );
                            ok_response(map)
                        }
                        Err(err) => err_response(err.to_string()),
                    }
                }
                SidecarRequest::SyncL2 {
                    upstream,
                    resource_uri,
                    force,
                    auth_context,
                } => {
                    self.handle_sync_l2(upstream, resource_uri, force, auth_context)
                        .await
                }
                SidecarRequest::PrepareWrite {
                    tool,
                    args,
                    session,
                    action_id,
                    ttl_ms,
                    human_preview,
                    auth_context,
                } => {
                    self.handle_prepare_write(PrepareWriteInput {
                        tool,
                        args,
                        session,
                        action_id,
                        ttl_ms,
                        human_preview,
                        auth_override: auth_context,
                    })
                    .await
                }
                SidecarRequest::AuthorizeCommit {
                    action_id,
                    plan_hash,
                    principal,
                    auth_context,
                    expires_at,
                } => {
                    if let Err(err) = self.resolve_auth(Some(auth_context.clone())) {
                        return err_response(err.to_string());
                    }
                    if principal != self.default_auth.principal {
                        return err_response(
                            "multi-tenant or cross-principal approval is not supported in single-user research alpha"
                                .to_owned(),
                        );
                    }
                    let approval = Approval {
                        action_id,
                        plan_hash,
                        principal,
                        auth_context,
                        expires_at,
                    };
                    self.handle_authorize_commit(approval).await
                }
                SidecarRequest::OracleHint {
                    session,
                    turn,
                    tool,
                    args,
                    auth_context,
                } => {
                    if !self.oracle_enabled {
                        return err_response(
                            "oracle_hint is disabled; start with --mode oracle --allow-oracle",
                        );
                    }
                    let Some(engine) = &self.engine else {
                        return err_response("oracle_hint is unavailable in baseline mode");
                    };
                    let canonical = match CanonicalArgs::from_value(&args) {
                        Ok(c) => c,
                        Err(err) => return err_response(err.to_string()),
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    match engine
                        .oracle_prefetch(session, turn, tool, canonical, auth)
                        .await
                    {
                        Ok(dispatched) => {
                            let mut map = Map::new();
                            map.insert("dispatched".to_owned(), json!(dispatched));
                            ok_response(map)
                        }
                        Err(err) => err_response(err.to_string()),
                    }
                }
                SidecarRequest::ExternalCandidateHint {
                    session,
                    turn,
                    revision,
                    tool,
                    args,
                    confidence,
                    source,
                    auth_context,
                } => {
                    let Some(engine) = &self.engine else {
                        let mut map = Map::new();
                        map.insert("outcome".to_owned(), json!("ignored_baseline"));
                        return ok_response(map);
                    };
                    let canonical = match CanonicalArgs::from_value(&args) {
                        Ok(c) => c,
                        Err(err) => return err_response(err.to_string()),
                    };
                    let auth = match self.resolve_auth(auth_context) {
                        Ok(auth) => auth,
                        Err(err) => return err_response(err.to_string()),
                    };
                    let event = specflow_core::types::Event::ExternalCandidateHint(
                        specflow_core::types::ExternalCandidateHint {
                            turn: specflow_core::types::TurnRef {
                                session,
                                turn,
                                revision,
                            },
                            tool,
                            args: canonical,
                            confidence_milli: (confidence.clamp(0.0, 1.0) * 1000.0).round() as u16,
                            source,
                            observed_at: self.clock.now_mono(),
                        },
                    );
                    let outcome = engine.try_ingest_with_auth(event, auth);
                    let label = match outcome {
                        specflow_core::ingest::IngestOutcome::Enqueued => "enqueued",
                        specflow_core::ingest::IngestOutcome::DroppedFull => "dropped_full",
                        specflow_core::ingest::IngestOutcome::DroppedClosed => "dropped_closed",
                    };
                    let mut map = Map::new();
                    map.insert("outcome".to_owned(), json!(label));
                    ok_response(map)
                }
                SidecarRequest::TraceRead { after } => {
                    let Some(trace) = self.engine.as_ref().and_then(|engine| engine.event_trace())
                    else {
                        return err_response("structured tracing is disabled");
                    };
                    let mut map = Map::new();
                    map.insert("trace".to_owned(), json!(trace.read(after, 64)));
                    ok_response(map)
                }
                SidecarRequest::Stats => {
                    let stats = self
                        .engine
                        .as_ref()
                        .map(|e| e.stats_snapshot())
                        .unwrap_or_default();
                    let mut map = Map::new();
                    map.insert("mode".to_owned(), json!(self.mode.as_str()));
                    map.insert(
                        "stats".to_owned(),
                        serde_json::to_value(stats).unwrap_or(Value::Null),
                    );
                    ok_response(map)
                }
                SidecarRequest::ResetSession { session } => {
                    if let Some(engine) = &self.engine {
                        engine.reset_session(&session);
                    }
                    let mut map = Map::new();
                    map.insert("session".to_owned(), json!(session.as_str()));
                    ok_response(map)
                }
            }
        })
    }
}

async fn sync_resource_into_store(
    store: &SqliteKnowledgeStore,
    uri: &str,
    payload: &Value,
    source_version: &SourceVersion,
    auth: &AuthContext,
    now: chrono::DateTime<chrono::Utc>,
    expires_at: chrono::DateTime<chrono::Utc>,
) -> CoreResult<usize> {
    let mut written = 0usize;

    let raw_searchable = extract_searchable_text(uri, payload);
    let raw_rec = build_knowledge_record(
        auth,
        uri,
        "snapshot",
        uri,
        source_version,
        now,
        expires_at,
        payload.clone(),
        raw_searchable,
    );
    written += bootstrap_single_record(store, uri, raw_rec, source_version, now).await?;

    if uri == "calendar://events/upcoming" {
        let events = payload
            .get("events")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let timezone = payload
            .get("timezone")
            .and_then(Value::as_str)
            .unwrap_or("UTC");

        let list_payload = json!({
            "source_version": source_version.as_str(),
            "timezone": timezone,
            "range": "all",
            "total_count": events.len(),
            "events": events,
        });
        let list_text = extract_searchable_text("calendar.list_events", &list_payload);
        let list_rec = build_knowledge_record(
            auth,
            "calendar.list_events",
            "upcoming",
            uri,
            source_version,
            now,
            expires_at,
            list_payload,
            list_text,
        );
        written +=
            bootstrap_single_record(store, "calendar.list_events", list_rec, source_version, now)
                .await?;

        let mut sorted_events = events;
        sorted_events.sort_by(|a, b| {
            let sa = a.get("start_time").and_then(Value::as_str).unwrap_or("");
            let sb = b.get("start_time").and_then(Value::as_str).unwrap_or("");
            sa.cmp(sb)
        });
        let next_payload = match sorted_events.into_iter().next() {
            Some(mut ev) => {
                if let Value::Object(map) = &mut ev {
                    map.insert("range".to_owned(), Value::String("today".to_owned()));
                    map.insert(
                        "source_version".to_owned(),
                        Value::String(source_version.as_str().to_owned()),
                    );
                }
                ev
            }
            None => json!({
                "event": Value::Null,
                "range": "today",
                "source_version": source_version.as_str(),
            }),
        };
        let next_text = extract_searchable_text("calendar.next_event", &next_payload);
        let next_rec = build_knowledge_record(
            auth,
            "calendar.next_event",
            "next",
            uri,
            source_version,
            now,
            expires_at,
            next_payload,
            next_text,
        );
        written +=
            bootstrap_single_record(store, "calendar.next_event", next_rec, source_version, now)
                .await?;
    } else if uri == "files://notes/index" {
        let files = payload
            .get("files")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let files_payload = json!({
            "source_version": source_version.as_str(),
            "total_count": files.len(),
            "files": files,
        });
        let files_text = extract_searchable_text("files.search", &files_payload);
        let files_rec = build_knowledge_record(
            auth,
            "files.search",
            "index",
            uri,
            source_version,
            now,
            expires_at,
            files_payload,
            files_text,
        );
        written +=
            bootstrap_single_record(store, "files.search", files_rec, source_version, now).await?;
    }

    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn build_knowledge_record(
    auth: &AuthContext,
    source_id: &str,
    record_id: &str,
    provenance: &str,
    source_version: &SourceVersion,
    observed_at: chrono::DateTime<chrono::Utc>,
    expires_at: chrono::DateTime<chrono::Utc>,
    payload: Value,
    searchable_text: String,
) -> KnowledgeRecord {
    KnowledgeRecord {
        tenant: auth.tenant.clone(),
        principal: auth.principal.clone(),
        scope_fingerprint: auth.scope_fingerprint(),
        source_id: source_id.to_owned(),
        record_id: record_id.to_owned(),
        provenance: provenance.to_owned(),
        source_version: source_version.clone(),
        policy_epoch: auth.policy_epoch,
        observed_at,
        expires_at,
        payload,
        searchable_text,
    }
}

async fn bootstrap_single_record(
    store: &SqliteKnowledgeStore,
    source_id: &str,
    record: KnowledgeRecord,
    source_version: &SourceVersion,
    now: chrono::DateTime<chrono::Utc>,
) -> CoreResult<usize> {
    store
        .register_source(SyncSourceConfig {
            source_id: source_id.to_owned(),
            allowed_fields: Vec::new(),
            status: SyncSourceStatus::Active,
        })
        .await?;
    store
        .bootstrap_snapshot(
            source_id.to_owned(),
            vec![record],
            SyncCursor {
                source_id: source_id.to_owned(),
                cursor: format!("{}:{}", source_id, source_version.as_str()),
                etag: None,
                source_version: source_version.clone(),
                updated_at: now,
            },
        )
        .await
}

fn extract_searchable_text(source_id: &str, payload: &Value) -> String {
    let mut parts = vec![source_id.to_owned()];
    collect_text_fragments(payload, &mut parts, 64);
    parts.join(" ")
}

fn collect_text_fragments(value: &Value, out: &mut Vec<String>, limit: usize) {
    if out.len() >= limit {
        return;
    }
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                out.push(trimmed.to_owned());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_text_fragments(item, out, limit);
            }
        }
        Value::Object(map) => {
            for (k, v) in map {
                if matches!(
                    k.as_str(),
                    "title" | "location" | "folder" | "notes" | "tags" | "events" | "files"
                ) {
                    collect_text_fragments(v, out, limit);
                }
            }
        }
        _ => {}
    }
}

fn apply_mode_to_config(
    config: &mut SpecflowConfig,
    mode: ServeMode,
    allow_oracle: bool,
) -> CliResult<bool> {
    if mode == ServeMode::Oracle && !allow_oracle {
        return Err(CliError::Message(
            "--mode oracle requires --allow-oracle".to_owned(),
        ));
    }
    let oracle_enabled = mode == ServeMode::Oracle && allow_oracle;
    match mode {
        ServeMode::Baseline | ServeMode::Observe | ServeMode::CacheOnly => {
            config.engine.mode = OperationMode::Observe;
            config.memory.sync_enabled = false;
            config.context.enabled = false;
            config.engine.allow_oracle_prefetch = false;
        }
        ServeMode::Transparent => {
            config.engine.mode = OperationMode::Transparent;
            config.memory.sync_enabled = false;
            config.context.enabled = false;
            config.engine.allow_oracle_prefetch = false;
        }
        ServeMode::Memory => {
            config.engine.mode = OperationMode::Transparent;
            config.memory.sync_enabled = true;
            config.context.enabled = false;
            config.engine.allow_oracle_prefetch = false;
        }
        ServeMode::Inject | ServeMode::PreparedWrites => {
            config.engine.mode = OperationMode::Inject;
            config.memory.sync_enabled = true;
            config.context.enabled = true;
            config.engine.allow_oracle_prefetch = false;
        }
        ServeMode::Oracle => {
            config.engine.mode = OperationMode::Inject;
            config.memory.sync_enabled = true;
            config.context.enabled = true;
            config.engine.allow_oracle_prefetch = oracle_enabled;
        }
    }
    Ok(oracle_enabled)
}

fn adjust_policy_for_mode(policy: &PolicyEngine, mode: ServeMode) -> CliResult<PolicyEngine> {
    let any_sync_declared = policy.iter_tools().any(|(_, p)| p.sync);
    let mut tools: BTreeMap<ToolId, ToolPolicy> = BTreeMap::new();

    for (id, tool_policy) in policy.iter_tools() {
        let mut adjusted = tool_policy.clone();
        match mode {
            ServeMode::Baseline | ServeMode::Observe => {
                adjusted.speculate = false;
                adjusted.cache = false;
                adjusted.sync = false;
                adjusted.context_injection = false;
                adjusted.prepare_locally = false;
            }
            ServeMode::CacheOnly => {
                adjusted.speculate = false;
                adjusted.sync = false;
                adjusted.context_injection = false;
                adjusted.prepare_locally = false;
            }
            ServeMode::Transparent => {
                adjusted.sync = false;
                adjusted.context_injection = false;
                adjusted.prepare_locally = false;
            }
            ServeMode::Memory => {
                adjusted.context_injection = false;
                adjusted.prepare_locally = false;
                if !any_sync_declared
                    && adjusted.effect.is_read_only()
                    && AUTO_SYNC_TOOL_IDS.contains(&id.as_str())
                {
                    adjusted.sync = true;
                }
            }
            ServeMode::Inject => {
                adjusted.prepare_locally = false;
                if !any_sync_declared
                    && adjusted.effect.is_read_only()
                    && AUTO_SYNC_TOOL_IDS.contains(&id.as_str())
                {
                    adjusted.sync = true;
                }
            }
            ServeMode::PreparedWrites | ServeMode::Oracle => {
                if !any_sync_declared
                    && adjusted.effect.is_read_only()
                    && AUTO_SYNC_TOOL_IDS.contains(&id.as_str())
                {
                    adjusted.sync = true;
                }
            }
        }
        tools.insert(id.clone(), adjusted);
    }

    Ok(PolicyEngine::new(policy.epoch(), tools)?)
}

fn build_default_auth(
    tenant: String,
    principal: String,
    scopes_csv: Option<&str>,
    policy: &PolicyEngine,
) -> AuthContext {
    let scopes: BTreeSet<String> = match scopes_csv {
        Some(csv) => csv
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .collect(),
        None => {
            let mut set: BTreeSet<String> = ["read:all", "write:email", "write:calendar"]
                .into_iter()
                .map(ToOwned::to_owned)
                .collect();
            for (_, tool_policy) in policy.iter_tools() {
                for scope in &tool_policy.requires {
                    set.insert(scope.clone());
                }
            }
            set
        }
    };

    AuthContext {
        tenant: TenantId::new(tenant),
        principal: PrincipalId::new(principal),
        scopes,
        policy_epoch: PolicyEpoch(policy.epoch().0),
        locale: "en-US".to_owned(),
        timezone: "UTC".to_owned(),
    }
}

fn load_l1_weights(path: &Path) -> CliResult<L1ModelWeights> {
    let raw = std::fs::read_to_string(path)?;
    Ok(L1ModelWeights::from_json_str(&raw)?)
}

pub async fn run(args: ServeArgs) -> CliResult<()> {
    let mut config = load_config(&args.config)?;
    let policy_path = args.policy.clone().unwrap_or_else(|| {
        resolve_policy_path(Some(&args.config), &config.speculation.policy_file)
    });
    let raw_policy = load_policy(&policy_path)?;

    let effective_mode = args
        .mode
        .unwrap_or_else(|| ServeMode::from_operation_mode(config.engine.mode));
    let oracle_enabled = apply_mode_to_config(&mut config, effective_mode, args.allow_oracle)?;
    let policy = Arc::new(adjust_policy_for_mode(&raw_policy, effective_mode)?);

    if let Some(min_conf) = args.min_joint_confidence {
        config.prediction.min_joint_confidence = min_conf;
    }
    if let Some(mcp_bind) = args.mcp_bind {
        config.mcp.bind_addr = mcp_bind.to_string();
        if args.mcp_transport.is_none() {
            config.mcp.transport = McpTransport::StreamableHttp;
        }
    }
    if let Some(transport) = args.mcp_transport {
        config.mcp.transport = match transport {
            McpTransportArg::Stdio => McpTransport::Stdio,
            McpTransportArg::StreamableHttp => McpTransport::StreamableHttp,
        };
    }
    if let Some(token) = args
        .mcp_auth_token
        .clone()
        .or_else(|| std::env::var("SPECFLOW_MCP_AUTH_TOKEN").ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
    {
        config.mcp.auth_token = Some(token);
    }

    config.validate()?;

    if args.upstream_http.is_some() && args.upstream_stdio.is_some() {
        return Err(CliError::Message(
            "specify at most one of --upstream-http or --upstream-stdio".to_owned(),
        ));
    }

    let ref_wall = if let Some(ts) = args.reference_time {
        Some(ts)
    } else if let Some(date_str) = args
        .reference_date
        .as_deref()
        .or(config.engine.reference_date.as_deref())
    {
        let date =
            chrono::NaiveDate::parse_from_str(date_str.trim(), "%Y-%m-%d").map_err(|_| {
                CliError::Message(format!(
                    "invalid reference_date '{date_str}'; expected YYYY-MM-DD"
                ))
            })?;
        date.and_hms_opt(12, 0, 0).map(|naive| {
            chrono::DateTime::<chrono::Utc>::from_naive_utc_and_offset(naive, chrono::Utc)
        })
    } else {
        None
    };

    let clock: Arc<dyn Clock> =
        Arc::new(ref_wall.map_or_else(SystemClock::new, SystemClock::anchored));
    let upstream_id = UpstreamId::new(args.upstream_name.clone());
    let upstream_client: Option<Arc<McpUpstreamClient>> =
        if let Some(uri) = args.upstream_http.as_deref() {
            let mut http_cfg = HttpUpstreamConfig::new(uri);
            http_cfg.bearer_token = args.upstream_http_token.clone();
            let client = McpUpstreamClient::connect_http(
                upstream_id,
                http_cfg,
                args.namespace_upstream_tools,
                Arc::clone(&clock),
            )
            .await?;
            Some(Arc::new(client))
        } else if let Some(cmd) = args.upstream_stdio.as_deref() {
            let stdio_cfg = StdioUpstreamConfig {
                command: cmd.to_owned(),
                args: args.upstream_stdio_args.clone(),
                env: BTreeMap::new(),
            };
            let client = McpUpstreamClient::connect_stdio(
                upstream_id,
                stdio_cfg,
                args.namespace_upstream_tools,
                Arc::clone(&clock),
            )
            .await?;
            Some(Arc::new(client))
        } else {
            warn!("no upstream MCP configured; running without upstream tools");
            None
        };

    let mut default_auth = build_default_auth(
        args.tenant.clone(),
        args.principal.clone(),
        args.scopes.as_deref(),
        &policy,
    );

    default_auth.timezone = args.timezone.clone();

    let runtime = if effective_mode == ServeMode::Baseline {
        EngineRuntime {
            engine: None,
            knowledge_store: None,
            write_ledger: None,
            ingest_task: None,
        }
    } else {
        let db_path = args
            .sqlite_db
            .clone()
            .or_else(|| config.memory.storage_path.clone());
        let worker = match &db_path {
            Some(path) => SqliteWorker::open(path)?,
            None => SqliteWorker::open_in_memory()?,
        };
        let knowledge = Arc::new(SqliteKnowledgeStore::from_worker(worker.clone()));
        let ledger = Arc::new(SqliteWriteLedger::from_worker(worker));
        let recovery = ledger.recover_on_startup().await?;
        if !recovery.expired_drafts.is_empty() || !recovery.unknown_outcomes.is_empty() {
            warn!(
                expired_drafts = recovery.expired_drafts.len(),
                unknown_outcomes = recovery.unknown_outcomes.len(),
                "recovered unresolved write ledger entries on startup"
            );
        }

        let weights_path = args
            .l1_weights
            .clone()
            .or_else(|| config.prediction.weights_path.clone());
        let weights = match weights_path {
            Some(path) => Some(load_l1_weights(&path)?),
            None => None,
        };
        let predictor = Box::new(
            MicroPredictor::new(config.prediction.clone(), weights)
                .with_policy(Arc::clone(&policy)),
        );

        let raw_executor: Arc<dyn ToolExecutor> = match &upstream_client {
            Some(client) => Arc::clone(client) as Arc<dyn ToolExecutor>,
            None => Arc::new(UnconfiguredExecutor),
        };
        let max_spec = args
            .max_speculative_concurrency
            .unwrap_or(config.engine.max_parallel_tools)
            .max(1);
        let max_ord = config.engine.max_parallel_tools.saturating_mul(8).max(64);
        let isolated_executor: Arc<dyn ToolExecutor> =
            Arc::new(IsolatedExecutor::new(raw_executor, max_spec, max_ord));

        let engine = Arc::new(SpecflowEngine::new(
            config.clone(),
            Arc::clone(&policy),
            predictor,
            isolated_executor,
            Arc::clone(&ledger) as Arc<dyn WriteLedger>,
            Some(Arc::clone(&knowledge) as Arc<dyn LocalKnowledgeStore>),
            Arc::clone(&clock),
        )?);

        if let Some(client) = &upstream_client {
            let specs = client.refresh_tools().await?;
            info!(
                upstream_tools = specs.len(),
                "loaded upstream MCP tool catalog"
            );
            engine.register_tools(specs);
        }

        let ingest_task = engine.spawn_ingest_loop().await;
        EngineRuntime {
            engine: Some(engine),
            knowledge_store: Some(knowledge),
            write_ledger: Some(ledger),
            ingest_task,
        }
    };
    let EngineRuntime {
        engine,
        knowledge_store,
        write_ledger,
        ingest_task,
    } = runtime;

    let trace_export = match &config.telemetry.trace_jsonl {
        Some(path) => {
            let trace = engine
                .as_ref()
                .and_then(|engine| engine.event_trace())
                .ok_or_else(|| {
                    CliError::Message("trace export requires an active engine".to_owned())
                })?;
            Some(crate::trace_output::export(
                Arc::clone(trace),
                path,
                config.telemetry.trace_file_bytes,
            )?)
        }
        None => None,
    };

    let fast_path_registry = if args.enable_zero_llm_fast_path {
        Some(Arc::new(build_default_fast_path_registry()))
    } else {
        None
    };
    let ingested_events = Arc::new(AtomicU64::new(0));
    let rpc_handler: Arc<dyn SidecarRpcHandler> = Arc::new(ServeRpcState {
        mode: effective_mode,
        oracle_enabled,
        engine: engine.clone(),
        upstream: upstream_client.clone(),
        knowledge_store,
        write_ledger,
        default_auth: default_auth.clone(),
        clock: Arc::clone(&clock),
        ingested_events: Arc::clone(&ingested_events),
        next_manual_action_seq: AtomicU64::new(0),
        fast_path_registry,
    });

    let mut sidecar_handles: Vec<SidecarHandle> = Vec::new();
    #[cfg(unix)]
    let has_unix = args.sidecar_socket.is_some();
    #[cfg(not(unix))]
    let has_unix = false;

    if has_unix || args.sidecar_tcp.is_some() {
        let token = args
            .sidecar_token
            .or_else(|| std::env::var("SPECFLOW_SIDECAR_TOKEN").ok())
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                CliError::Message(
                    "sidecar IPC requires --sidecar-token or SPECFLOW_SIDECAR_TOKEN".to_owned(),
                )
            })?
            .to_owned();

        #[cfg(unix)]
        if let Some(socket_path) = args.sidecar_socket {
            let handle = start_sidecar_rpc(
                SidecarConfig::unix(socket_path, token.clone()),
                Arc::clone(&rpc_handler),
            )
            .await?;
            if let Some(bound) = handle.unix_path() {
                info!(socket = %bound.display(), "sidecar unix RPC stream listening");
            }
            sidecar_handles.push(handle);
        }

        if let Some(tcp_addr) = args.sidecar_tcp {
            let handle = start_sidecar_rpc(
                SidecarConfig::loopback_tcp(tcp_addr, token),
                Arc::clone(&rpc_handler),
            )
            .await?;
            if let Some(bound) = handle.tcp_addr() {
                info!(%bound, "sidecar loopback tcp RPC stream listening");
            }
            sidecar_handles.push(handle);
        }
    }

    let gateway_handler: Arc<dyn GatewayToolHandler> = match (&engine, &upstream_client) {
        (Some(eng), upstream) => Arc::new(EngineGatewayHandler {
            engine: Arc::clone(eng),
            upstream: upstream.clone(),
        }),
        (None, Some(upstream)) => Arc::new(UpstreamGatewayAdapter::new(Arc::clone(upstream))),
        (None, None) => Arc::new(EmptyGatewayHandler),
    };
    let identity = Arc::new(StaticIdentityMapper::new(default_auth)?);
    let expose_resources = upstream_client.is_some();
    let mcp_server = SpecflowMcpServer::new(gateway_handler, identity, expose_resources)
        .with_prepared_selector(config.mcp.expose_prepared_selector);

    let mut running_http: Option<RunningHttpServer> = None;
    let should_serve_mcp = args.mcp_bind.is_some()
        || args.mcp_transport.is_some()
        || upstream_client.is_some()
        || config.mcp.transport == McpTransport::StreamableHttp;

    if should_serve_mcp && config.mcp.transport == McpTransport::StreamableHttp {
        let bind_addr: SocketAddr = config.mcp.bind_addr.parse().map_err(|err| {
            CliError::Message(format!(
                "invalid mcp bind_addr '{}': {err}",
                config.mcp.bind_addr
            ))
        })?;
        let http_cfg = HttpBindConfig {
            bind_addr,
            endpoint_path: args.mcp_path.clone(),
            bearer_token: config.mcp.auth_token.clone(),
        };
        let running = spawn_http_server(mcp_server.clone(), http_cfg).await?;
        info!(
            mcp_url = %running.endpoint_url,
            mode = effective_mode.as_str(),
            "downstream MCP Streamable HTTP server listening"
        );
        running_http = Some(running);
    }

    let tool_count = policy.iter_tools().count();
    info!(
        profile = ?config.engine.profile,
        device = ?config.engine.device,
        mode = effective_mode.as_str(),
        oracle_enabled,
        mcp_transport = ?config.mcp.transport,
        mcp_bind_addr = %config.mcp.bind_addr,
        policy_epoch = policy.epoch().0,
        policy_tools = tool_count,
        "specflow daemon ready"
    );

    if should_serve_mcp && config.mcp.transport == McpTransport::Stdio {
        tokio::select! {
            res = serve_stdio(mcp_server) => {
                if let Err(err) = res {
                    warn!(error = %err, "stdio MCP server exited with error");
                }
            }
            _ = shutdown_signal() => {}
        }
    } else {
        shutdown_signal().await;
    }

    info!(
        ingested_events = ingested_events.load(Ordering::Relaxed),
        "shutdown signal received, stopping listeners"
    );
    if let Some(http) = running_http {
        let _ = http.shutdown().await;
    }
    for handle in sidecar_handles {
        handle.shutdown().await;
    }
    if let Some(task) = ingest_task {
        task.abort();
    }
    if let Some((stop, writer)) = trace_export {
        drop(stop);
        if let Ok(Err(err)) = writer.await {
            warn!(error = %err, "trace export stopped");
        }
    }

    Ok(())
}

pub(crate) async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut term = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(sig) = term.as_mut() {
                    sig.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
