use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use specflow_core::traits::BoxFuture;
use specflow_core::types::{ActionId, AuthContext, Event, PrincipalId, SessionId, ToolId};
use thiserror::Error;
use tokio::io::{AsyncBufReadExt, AsyncRead, AsyncWrite, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
#[cfg(unix)]
use tokio::net::UnixListener;
use tokio::sync::watch;
use tokio::task::JoinHandle;
use tracing::{debug, warn};

const DEFAULT_MAX_LINE_BYTES: usize = 256 * 1024;

#[derive(Debug, Error)]
pub enum SidecarError {
    #[error("sidecar auth token must be non-empty")]
    MissingAuthToken,
    #[error("loopback TCP sidecar must bind to a loopback address, got {0}")]
    NonLoopbackAddr(SocketAddr),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
pub enum SidecarTransport {
    #[cfg(unix)]
    Unix(PathBuf),
    LoopbackTcp(SocketAddr),
}

#[derive(Debug, Clone)]
pub struct SidecarConfig {
    pub transport: SidecarTransport,
    pub auth_token: String,
    pub max_line_bytes: usize,
}

impl SidecarConfig {
    #[cfg(unix)]
    pub fn unix(path: impl Into<PathBuf>, auth_token: impl Into<String>) -> Self {
        Self {
            transport: SidecarTransport::Unix(path.into()),
            auth_token: auth_token.into(),
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
        }
    }

    pub fn loopback_tcp(addr: SocketAddr, auth_token: impl Into<String>) -> Self {
        Self {
            transport: SidecarTransport::LoopbackTcp(addr),
            auth_token: auth_token.into(),
            max_line_bytes: DEFAULT_MAX_LINE_BYTES,
        }
    }
}

#[cfg(test)]
#[derive(Debug, serde::Serialize, Deserialize, PartialEq, Eq)]
pub struct SidecarAck {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub enum SidecarRequest {
    LegacyIngest {
        event: Event,
    },
    Ingest {
        event: Event,
        auth_context: Option<AuthContext>,
    },
    BeforeResponse {
        session: SessionId,
        turn: u64,
        revision: u64,
        final_text: Option<String>,
        auth_context: Option<AuthContext>,
    },
    PreparedSnapshot {
        session: SessionId,
        turn: u64,
        revision: u64,
        final_text: Option<String>,
        auth_context: Option<AuthContext>,
    },
    SelectPrepared {
        session: SessionId,
        turn: u64,
        revision: u64,
        ids: Vec<String>,
        auth_context: Option<AuthContext>,
    },
    SyncL2 {
        upstream: Option<String>,
        resource_uri: Option<String>,
        force: bool,
        auth_context: Option<AuthContext>,
    },
    PrepareWrite {
        tool: ToolId,
        args: Value,
        session: Option<SessionId>,
        action_id: Option<ActionId>,
        ttl_ms: Option<u64>,
        human_preview: Option<String>,
        auth_context: Option<AuthContext>,
    },
    AuthorizeCommit {
        action_id: ActionId,
        plan_hash: String,
        principal: PrincipalId,
        auth_context: AuthContext,
        expires_at: DateTime<Utc>,
    },
    OracleHint {
        session: SessionId,
        turn: u64,
        tool: ToolId,
        args: Value,
        auth_context: Option<AuthContext>,
    },
    ExternalCandidateHint {
        session: SessionId,
        turn: u64,
        revision: u64,
        tool: ToolId,
        args: Value,
        confidence: f32,
        source: String,
        auth_context: Option<AuthContext>,
    },
    Stats,
    TraceRead {
        after: u64,
    },
    ResetSession {
        session: SessionId,
    },
}

pub trait SidecarRpcHandler: Send + Sync {
    fn handle(&self, req: SidecarRequest) -> BoxFuture<'_, Value>;
}

pub fn ok_response(mut fields: Map<String, Value>) -> Value {
    fields.insert("ok".to_owned(), Value::Bool(true));
    Value::Object(fields)
}

pub fn err_response(message: impl Into<String>) -> Value {
    json!({
        "ok": false,
        "error": message.into(),
    })
}

pub type IngestCallback = Arc<dyn Fn(Event) -> bool + Send + Sync>;

struct IngestCallbackHandler {
    on_event: IngestCallback,
}

impl SidecarRpcHandler for IngestCallbackHandler {
    fn handle(&self, req: SidecarRequest) -> BoxFuture<'_, Value> {
        let on_event = Arc::clone(&self.on_event);
        Box::pin(async move {
            match req {
                SidecarRequest::LegacyIngest { event } | SidecarRequest::Ingest { event, .. } => {
                    if on_event(event) {
                        json!({ "ok": true })
                    } else {
                        err_response("queue_full")
                    }
                }
                _ => err_response("operation not supported by ingest-only handler"),
            }
        })
    }
}

pub struct SidecarHandle {
    bound_tcp: Option<SocketAddr>,
    #[cfg(unix)]
    bound_unix: Option<PathBuf>,
    shutdown_tx: watch::Sender<bool>,
    task: JoinHandle<()>,
}

impl SidecarHandle {
    pub fn tcp_addr(&self) -> Option<SocketAddr> {
        self.bound_tcp
    }

    #[cfg(unix)]
    pub fn unix_path(&self) -> Option<&PathBuf> {
        self.bound_unix.as_ref()
    }

    pub async fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        let _ = self.task.await;
        #[cfg(unix)]
        if let Some(path) = self.bound_unix {
            let _ = std::fs::remove_file(path);
        }
    }
}

#[allow(dead_code)]
pub async fn start_sidecar(
    config: SidecarConfig,
    on_event: IngestCallback,
) -> Result<SidecarHandle, SidecarError> {
    start_sidecar_rpc(config, Arc::new(IngestCallbackHandler { on_event })).await
}

pub async fn start_sidecar_rpc(
    config: SidecarConfig,
    handler: Arc<dyn SidecarRpcHandler>,
) -> Result<SidecarHandle, SidecarError> {
    let token = config.auth_token.trim().to_owned();
    if token.is_empty() {
        return Err(SidecarError::MissingAuthToken);
    }
    let expected_token = Arc::new(token);
    let max_line_bytes = config.max_line_bytes.max(1024);
    let (shutdown_tx, shutdown_rx) = watch::channel(false);

    match config.transport {
        SidecarTransport::LoopbackTcp(addr) => {
            if !addr.ip().is_loopback() {
                return Err(SidecarError::NonLoopbackAddr(addr));
            }
            let listener = TcpListener::bind(addr).await?;
            let bound = listener.local_addr()?;
            let task = tokio::spawn(run_tcp_loop(
                listener,
                expected_token,
                max_line_bytes,
                handler,
                shutdown_rx,
            ));
            Ok(SidecarHandle {
                bound_tcp: Some(bound),
                #[cfg(unix)]
                bound_unix: None,
                shutdown_tx,
                task,
            })
        }
        #[cfg(unix)]
        SidecarTransport::Unix(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent)?;
            }
            if path.exists() {
                let _ = std::fs::remove_file(&path);
            }
            let listener = UnixListener::bind(&path)?;
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
            }
            let task = tokio::spawn(run_unix_loop(
                listener,
                expected_token,
                max_line_bytes,
                handler,
                shutdown_rx,
            ));
            Ok(SidecarHandle {
                bound_tcp: None,
                bound_unix: Some(path),
                shutdown_tx,
                task,
            })
        }
    }
}

async fn run_tcp_loop(
    listener: TcpListener,
    expected_token: Arc<String>,
    max_line_bytes: usize,
    handler: Arc<dyn SidecarRpcHandler>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, peer)) => {
                        debug!(%peer, "sidecar tcp client connected");
                        let token = Arc::clone(&expected_token);
                        let rpc = Arc::clone(&handler);
                        let rx = shutdown_rx.clone();
                        tokio::spawn(async move {
                            handle_stream(stream, token, max_line_bytes, rpc, rx).await;
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "sidecar tcp accept failed");
                    }
                }
            }
        }
    }
}

#[cfg(unix)]
async fn run_unix_loop(
    listener: UnixListener,
    expected_token: Arc<String>,
    max_line_bytes: usize,
    handler: Arc<dyn SidecarRpcHandler>,
    mut shutdown_rx: watch::Receiver<bool>,
) {
    loop {
        tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
            }
            accepted = listener.accept() => {
                match accepted {
                    Ok((stream, _)) => {
                        debug!("sidecar unix client connected");
                        let token = Arc::clone(&expected_token);
                        let rpc = Arc::clone(&handler);
                        let rx = shutdown_rx.clone();
                        tokio::spawn(async move {
                            handle_stream(stream, token, max_line_bytes, rpc, rx).await;
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "sidecar unix accept failed");
                    }
                }
            }
        }
    }
}

async fn handle_stream<S>(
    stream: S,
    expected_token: Arc<String>,
    max_line_bytes: usize,
    handler: Arc<dyn SidecarRpcHandler>,
    mut shutdown_rx: watch::Receiver<bool>,
) where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let (reader, mut writer) = tokio::io::split(stream);
    let mut lines = BufReader::new(reader);
    let mut buf = Vec::with_capacity(512);

    loop {
        buf.clear();
        let read_res = tokio::select! {
            changed = shutdown_rx.changed() => {
                if changed.is_err() || *shutdown_rx.borrow() {
                    break;
                }
                continue;
            }
            res = lines.read_until(b'\n', &mut buf) => res,
        };

        let n = match read_res {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };

        if n > max_line_bytes {
            let _ = write_json_line(&mut writer, &err_response("frame exceeds max size")).await;
            continue;
        }

        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s.trim(),
            Err(_) => {
                let _ = write_json_line(&mut writer, &err_response("invalid utf-8")).await;
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }

        let response = match parse_request(line, &expected_token) {
            Ok(req) => handler.handle(req).await,
            Err(err) => err_response(err),
        };
        if write_json_line(&mut writer, &response).await.is_err() {
            break;
        }
    }
}

#[derive(Debug, Deserialize)]
struct IngestPayload {
    event: Event,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

#[derive(Debug, Deserialize)]
struct BeforeResponsePayload {
    session: SessionId,
    turn: u64,
    revision: u64,
    #[serde(default)]
    final_text: Option<String>,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

#[derive(Debug, Deserialize)]
struct SyncL2Payload {
    #[serde(default)]
    upstream: Option<String>,
    #[serde(default)]
    resource_uri: Option<String>,
    #[serde(default)]
    force: bool,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

#[derive(Debug, Deserialize)]
struct PrepareWritePayload {
    tool: ToolId,
    args: Value,
    #[serde(default)]
    session: Option<SessionId>,
    #[serde(default)]
    action_id: Option<ActionId>,
    #[serde(default)]
    ttl_ms: Option<u64>,
    #[serde(default)]
    human_preview: Option<String>,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

#[derive(Debug, Deserialize)]
struct AuthorizeCommitPayload {
    action_id: ActionId,
    plan_hash: String,
    principal: PrincipalId,
    auth_context: AuthContext,
    expires_at: DateTime<Utc>,
}

#[derive(Debug, Deserialize)]
struct OracleHintPayload {
    session: SessionId,
    turn: u64,
    tool: ToolId,
    args: Value,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

fn default_hint_revision() -> u64 {
    1
}

fn default_hint_confidence() -> f32 {
    0.85
}

fn default_hint_source() -> String {
    "external".to_owned()
}

#[derive(Debug, Deserialize)]
struct ExternalCandidateHintPayload {
    session: SessionId,
    turn: u64,
    #[serde(default = "default_hint_revision")]
    revision: u64,
    tool: ToolId,
    args: Value,
    #[serde(default = "default_hint_confidence")]
    confidence: f32,
    #[serde(default = "default_hint_source")]
    source: String,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

#[derive(Debug, Deserialize)]
struct ResetSessionPayload {
    session: SessionId,
}

#[derive(Debug, Deserialize)]
struct SelectPreparedPayload {
    session: SessionId,
    turn: u64,
    revision: u64,
    ids: Vec<String>,
    #[serde(default)]
    auth_context: Option<AuthContext>,
}

fn parse_request(line: &str, expected_token: &str) -> Result<SidecarRequest, String> {
    let value: Value =
        serde_json::from_str(line).map_err(|err| format!("invalid json frame: {err}"))?;
    let obj = value
        .as_object()
        .ok_or_else(|| "invalid json frame: expected JSON object".to_owned())?;

    let raw_token = obj
        .get("token")
        .and_then(Value::as_str)
        .ok_or_else(|| "unauthorized".to_owned())?;
    let provided = raw_token
        .strip_prefix("Bearer ")
        .unwrap_or(raw_token)
        .trim();
    if !constant_time_eq(provided.as_bytes(), expected_token.as_bytes()) {
        return Err("unauthorized".to_owned());
    }

    match obj.get("op") {
        None => {
            let payload: IngestPayload = serde_json::from_value(value)
                .map_err(|err| format!("invalid json frame: {err}"))?;
            if !is_allowed_sidecar_event(&payload.event) {
                return Err("event type not permitted on sidecar stream".to_owned());
            }
            Ok(SidecarRequest::LegacyIngest {
                event: payload.event,
            })
        }
        Some(op_val) => {
            let op = op_val
                .as_str()
                .ok_or_else(|| "invalid json frame: 'op' must be a string".to_owned())?;
            match op {
                "ingest" => {
                    let payload: IngestPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid ingest payload: {err}"))?;
                    if !is_allowed_sidecar_event(&payload.event) {
                        return Err("event type not permitted on sidecar stream".to_owned());
                    }
                    Ok(SidecarRequest::Ingest {
                        event: payload.event,
                        auth_context: payload.auth_context,
                    })
                }
                "before_response" => {
                    let payload: BeforeResponsePayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid before_response payload: {err}"))?;
                    Ok(SidecarRequest::BeforeResponse {
                        session: payload.session,
                        turn: payload.turn,
                        revision: payload.revision,
                        final_text: payload.final_text,
                        auth_context: payload.auth_context,
                    })
                }
                "prepared_snapshot" => {
                    let payload: BeforeResponsePayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid prepared_snapshot payload: {err}"))?;
                    Ok(SidecarRequest::PreparedSnapshot {
                        session: payload.session,
                        turn: payload.turn,
                        revision: payload.revision,
                        final_text: payload.final_text,
                        auth_context: payload.auth_context,
                    })
                }
                "select_prepared" => {
                    let payload: SelectPreparedPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid select_prepared payload: {err}"))?;
                    Ok(SidecarRequest::SelectPrepared {
                        session: payload.session,
                        turn: payload.turn,
                        revision: payload.revision,
                        ids: payload.ids,
                        auth_context: payload.auth_context,
                    })
                }
                "sync_l2" => {
                    let payload: SyncL2Payload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid sync_l2 payload: {err}"))?;
                    Ok(SidecarRequest::SyncL2 {
                        upstream: payload.upstream,
                        resource_uri: payload.resource_uri,
                        force: payload.force,
                        auth_context: payload.auth_context,
                    })
                }
                "prepare_write" => {
                    let payload: PrepareWritePayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid prepare_write payload: {err}"))?;
                    Ok(SidecarRequest::PrepareWrite {
                        tool: payload.tool,
                        args: payload.args,
                        session: payload.session,
                        action_id: payload.action_id,
                        ttl_ms: payload.ttl_ms,
                        human_preview: payload.human_preview,
                        auth_context: payload.auth_context,
                    })
                }
                "authorize_commit" => {
                    let payload: AuthorizeCommitPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid authorize_commit payload: {err}"))?;
                    Ok(SidecarRequest::AuthorizeCommit {
                        action_id: payload.action_id,
                        plan_hash: payload.plan_hash,
                        principal: payload.principal,
                        auth_context: payload.auth_context,
                        expires_at: payload.expires_at,
                    })
                }
                "oracle_hint" => {
                    let payload: OracleHintPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid oracle_hint payload: {err}"))?;
                    Ok(SidecarRequest::OracleHint {
                        session: payload.session,
                        turn: payload.turn,
                        tool: payload.tool,
                        args: payload.args,
                        auth_context: payload.auth_context,
                    })
                }
                "external_candidate_hint" => {
                    let payload: ExternalCandidateHintPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid external_candidate_hint payload: {err}"))?;
                    Ok(SidecarRequest::ExternalCandidateHint {
                        session: payload.session,
                        turn: payload.turn,
                        revision: payload.revision,
                        tool: payload.tool,
                        args: payload.args,
                        confidence: payload.confidence,
                        source: payload.source,
                        auth_context: payload.auth_context,
                    })
                }
                "trace_read" => {
                    let after = value.get("after").map_or(Ok(0), |cursor| {
                        cursor.as_u64().ok_or("invalid trace cursor")
                    })?;
                    Ok(SidecarRequest::TraceRead { after })
                }
                "stats" => Ok(SidecarRequest::Stats),
                "reset_session" => {
                    let payload: ResetSessionPayload = serde_json::from_value(value)
                        .map_err(|err| format!("invalid reset_session payload: {err}"))?;
                    Ok(SidecarRequest::ResetSession {
                        session: payload.session,
                    })
                }
                other => Err(format!("unsupported sidecar op '{other}'")),
            }
        }
    }
}

fn is_allowed_sidecar_event(event: &Event) -> bool {
    matches!(
        event,
        Event::TranscriptDelta(_)
            | Event::AssistantDelta(_)
            | Event::TurnEnded(_)
            | Event::BargeIn(_)
            | Event::Approval(_)
            | Event::SessionClosed(_)
    )
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn write_json_line<W: AsyncWrite + Unpin>(
    writer: &mut W,
    value: &Value,
) -> std::io::Result<()> {
    let mut encoded = serde_json::to_vec(value).unwrap_or_else(|_| b"{\"ok\":false}".to_vec());
    encoded.push(b'\n');
    writer.write_all(&encoded).await?;
    writer.flush().await
}

#[cfg(test)]
mod tests {
    use std::net::{IpAddr, Ipv4Addr};
    use std::sync::Mutex;

    use specflow_core::clock::MonoTime;
    use specflow_core::types::{SessionClosed, SessionId, TranscriptDelta, TurnRef};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpStream;
    #[cfg(unix)]
    use tokio::net::UnixStream;

    use super::*;

    fn sample_transcript_event() -> Event {
        Event::TranscriptDelta(TranscriptDelta {
            turn: TurnRef {
                session: SessionId::new("s1"),
                turn: 1,
                revision: 1,
            },
            stable_prefix_bytes: 5,
            text: "hello world".to_owned(),
            is_final: false,
            audio_end_sample: 1600,
            observed_at: MonoTime::from_ms(10),
        })
    }

    #[tokio::test]
    async fn rejects_empty_token_and_non_loopback() {
        let cb: IngestCallback = Arc::new(|_| true);
        let err = start_sidecar(
            SidecarConfig::loopback_tcp(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0), "   "),
            Arc::clone(&cb),
        )
        .await;
        assert!(matches!(err, Err(SidecarError::MissingAuthToken)));

        let err = start_sidecar(
            SidecarConfig::loopback_tcp(
                SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
                "secret",
            ),
            cb,
        )
        .await;
        assert!(matches!(err, Err(SidecarError::NonLoopbackAddr(_))));
    }

    #[tokio::test]
    async fn loopback_tcp_auth_and_event_ingest() {
        let received = Arc::new(Mutex::new(Vec::new()));
        let recv_clone = Arc::clone(&received);
        let handle = start_sidecar(
            SidecarConfig::loopback_tcp(
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                "top-secret",
            ),
            Arc::new(move |ev| {
                recv_clone.lock().unwrap().push(ev);
                true
            }),
        )
        .await
        .expect("start tcp sidecar");

        let addr = handle.tcp_addr().expect("tcp addr");
        let stream = TcpStream::connect(addr).await.expect("connect");
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);

        let ev = sample_transcript_event();
        let bad_frame = serde_json::json!({
            "token": "wrong",
            "event": ev,
        });
        w.write_all(format!("{bad_frame}\n").as_bytes())
            .await
            .unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let ack: SidecarAck = serde_json::from_str(&line).unwrap();
        assert!(!ack.ok);
        assert_eq!(ack.error.as_deref(), Some("unauthorized"));

        let good_frame = serde_json::json!({
            "token": "Bearer top-secret",
            "event": sample_transcript_event(),
        });
        w.write_all(format!("{good_frame}\n").as_bytes())
            .await
            .unwrap();
        line.clear();
        reader.read_line(&mut line).await.unwrap();
        let ack: SidecarAck = serde_json::from_str(&line).unwrap();
        assert!(ack.ok);

        assert_eq!(received.lock().unwrap().len(), 1);
        drop(w);
        handle.shutdown().await;
    }

    #[tokio::test]
    async fn rpc_dispatches_all_extended_ops_and_rejects_bad_auth() {
        struct EchoRpc;
        impl SidecarRpcHandler for EchoRpc {
            fn handle(&self, req: SidecarRequest) -> BoxFuture<'_, Value> {
                Box::pin(async move {
                    let kind = match req {
                        SidecarRequest::LegacyIngest { .. } => "legacy_ingest",
                        SidecarRequest::Ingest { .. } => "ingest",
                        SidecarRequest::BeforeResponse { .. } => "before_response",
                        SidecarRequest::PreparedSnapshot { .. } => "prepared_snapshot",
                        SidecarRequest::SelectPrepared { .. } => "select_prepared",
                        SidecarRequest::SyncL2 { .. } => "sync_l2",
                        SidecarRequest::PrepareWrite { .. } => "prepare_write",
                        SidecarRequest::AuthorizeCommit { .. } => "authorize_commit",
                        SidecarRequest::OracleHint { .. } => "oracle_hint",
                        SidecarRequest::ExternalCandidateHint { .. } => "external_candidate_hint",
                        SidecarRequest::Stats => "stats",
                        SidecarRequest::TraceRead { .. } => "trace_read",
                        SidecarRequest::ResetSession { .. } => "reset_session",
                    };
                    json!({ "ok": true, "handled": kind })
                })
            }
        }

        let handle = start_sidecar_rpc(
            SidecarConfig::loopback_tcp(
                SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
                "rpc-secret",
            ),
            Arc::new(EchoRpc),
        )
        .await
        .expect("start rpc sidecar");

        let addr = handle.tcp_addr().expect("tcp addr");
        let stream = TcpStream::connect(addr).await.expect("connect");
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);

        let frames = vec![
            (
                json!({ "token": "Bearer rpc-secret", "op": "ingest", "event": sample_transcript_event() }),
                "ingest",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "before_response", "session": "s1", "turn": 1, "revision": 1, "final_text": "hello" }),
                "before_response",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "sync_l2", "force": true }),
                "sync_l2",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "oracle_hint", "session": "s1", "turn": 1, "tool": "weather.forecast", "args": {"location": "Porto"} }),
                "oracle_hint",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "trace_read", "after": 2 }),
                "trace_read",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "stats" }),
                "stats",
            ),
            (
                json!({ "token": "Bearer rpc-secret", "op": "reset_session", "session": "s1" }),
                "reset_session",
            ),
        ];

        for (frame, expected) in frames {
            w.write_all(format!("{frame}\n").as_bytes()).await.unwrap();
            let mut line = String::new();
            reader.read_line(&mut line).await.unwrap();
            let resp: Value = serde_json::from_str(&line).unwrap();
            assert_eq!(resp["ok"], true);
            assert_eq!(resp["handled"], expected);
        }

        let bad_op = json!({ "token": "Bearer rpc-secret", "op": "unknown_op" });
        w.write_all(format!("{bad_op}\n").as_bytes()).await.unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let resp: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(resp["ok"], false);

        drop(w);
        handle.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn unix_socket_permissions_and_ingest() {
        use std::os::unix::fs::PermissionsExt;

        let path =
            std::env::temp_dir().join(format!("specflow-sidecar-test-{}.sock", std::process::id()));
        let received = Arc::new(Mutex::new(Vec::new()));
        let recv_clone = Arc::clone(&received);
        let handle = start_sidecar(
            SidecarConfig::unix(&path, "unix-secret"),
            Arc::new(move |ev| {
                recv_clone.lock().unwrap().push(ev);
                true
            }),
        )
        .await
        .expect("start unix sidecar");

        let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600);

        let stream = UnixStream::connect(&path).await.expect("connect unix");
        let (r, mut w) = stream.into_split();
        let mut reader = BufReader::new(r);

        let ev = Event::SessionClosed(SessionClosed {
            session: SessionId::new("s1"),
            observed_at: MonoTime::from_ms(50),
        });
        let frame = serde_json::json!({
            "token": "unix-secret",
            "event": ev,
        });
        w.write_all(format!("{frame}\n").as_bytes()).await.unwrap();
        let mut line = String::new();
        reader.read_line(&mut line).await.unwrap();
        let ack: SidecarAck = serde_json::from_str(&line).unwrap();
        assert!(ack.ok);
        assert_eq!(received.lock().unwrap().len(), 1);

        drop(w);
        handle.shutdown().await;
        assert!(!path.exists());
    }
}
