use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener as StdTcpListener};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use chrono::{Duration as ChronoDuration, Utc};
use serde_json::{Value, json};
use specflow_core::clock::SystemClock;
use specflow_core::traits::ToolExecutor;
use specflow_core::types::{
    AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, TenantId, ToolCallRequest, ToolId,
    UpstreamId,
};
use specflow_mcp::{
    FaultProfile, HttpBindConfig, HttpUpstreamConfig, LatencyProfile, McpUpstreamClient,
    StatefulMockMcpServer,
};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::process::{Child, Command};
use tokio::sync::oneshot;

const LAB_POLICY_TOML: &str = r#"
policy_epoch = 1

[tools."weather.forecast"]
effect = "read"
speculate = true
cache = true
sync = false
context_injection = true
max_ttl_ms = 60000
max_parallel = 4
max_result_bytes = 32768
requires = ["weather.read"]

[tools."calendar.next_event"]
effect = "read"
speculate = true
cache = true
sync = true
context_injection = true
max_ttl_ms = 60000
max_parallel = 2
max_result_bytes = 65536
requires = ["calendar.read"]

[tools."calendar.list_events"]
effect = "read"
speculate = true
cache = true
sync = true
context_injection = true
max_ttl_ms = 60000
max_parallel = 2
max_result_bytes = 65536
requires = ["calendar.read"]

[tools."files.search"]
effect = "read"
speculate = true
cache = true
sync = true
context_injection = true
max_ttl_ms = 60000
max_parallel = 2
max_result_bytes = 65536
requires = ["files.read"]

[tools."products.search"]
effect = "read"
speculate = true
cache = true
sync = false
context_injection = true
max_ttl_ms = 60000
max_parallel = 6
max_result_bytes = 65536
requires = ["products.read"]

[tools."calc.evaluate"]
effect = "pure"
speculate = true
cache = false
sync = false
context_injection = true
max_ttl_ms = 60000
max_parallel = 4
max_result_bytes = 16384
requires = []

[tools."email.send"]
effect = "write"
speculate = false
prepare_locally = true
commit_requires_authorization = true
cache = false
sync = false
context_injection = false
requires = ["email.send"]

[tools."calendar.create_event"]
effect = "write"
speculate = false
prepare_locally = true
commit_requires_authorization = true
cache = false
sync = false
context_injection = false
requires = ["calendar.write"]
"#;

const LAB_CONFIG_TOML: &str = r#"
[engine]
profile = "micro"
device = "cpu"
mode = "transparent"
max_parallel_tools = 3
fail_open_for_agent_audio = true

[prediction]
backend = "rules_then_sparse"
max_candidates = 3
min_joint_confidence = 0.50
adaptive_utility = true

[speculation]
policy_file = "tool-policy.toml"
coalesce_requests = true
require_valid_arguments = true
max_calls_per_turn = 6

[memory]
sync_enabled = false
max_cache_mib = 64
persist_private_data = false
encrypt_at_rest = false

[context]
enabled = false
max_tokens = 384
fallback_to_normal_tools = true

[mcp]
transport = "streamable_http"
bind_addr = "127.0.0.1:0"

[telemetry]
redact = false
record_audio = false
"#;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(label: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "specflow-serve-e2e-{}-{}-{}",
            std::process::id(),
            label,
            id
        ));
        std::fs::create_dir_all(&path).expect("create temp dir");
        Self { path }
    }

    fn write(&self, name: &str, content: &str) -> PathBuf {
        let file = self.path.join(name);
        std::fs::write(&file, content).expect("write temp file");
        file
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

fn pick_free_port() -> SocketAddr {
    let listener = StdTcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
        .expect("bind ephemeral port");
    listener.local_addr().expect("local_addr")
}

struct RunningMock {
    server: StatefulMockMcpServer,
    mcp_url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl RunningMock {
    async fn spawn(faults: FaultProfile) -> Self {
        let server = StatefulMockMcpServer::new("serve-e2e", 42, faults);
        let listener = TcpListener::bind(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0))
            .await
            .expect("bind mock listener");
        let addr = listener.local_addr().expect("mock local_addr");
        let http_cfg = HttpBindConfig {
            bind_addr: addr,
            endpoint_path: "/mcp".to_owned(),
            bearer_token: None,
        };
        let router = server
            .build_combined_http_router(&http_cfg)
            .expect("build mock router");
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        Self {
            server,
            mcp_url: format!("http://{addr}/mcp"),
            shutdown_tx: Some(shutdown_tx),
            task,
        }
    }

    async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = self.task.await;
    }
}

struct ChildGuard {
    child: Child,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child }
    }

    async fn stop(mut self) {
        let _ = self.child.kill().await;
        let _ = self.child.wait().await;
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.child.start_kill();
    }
}

struct SidecarTestClient {
    reader: BufReader<tokio::net::tcp::OwnedReadHalf>,
    writer: tokio::net::tcp::OwnedWriteHalf,
    token: String,
}

impl SidecarTestClient {
    async fn connect(addr: SocketAddr, token: impl Into<String>) -> Self {
        let deadline = Instant::now() + Duration::from_secs(10);
        let stream = loop {
            match TcpStream::connect(addr).await {
                Ok(s) => break s,
                Err(_) if Instant::now() < deadline => {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
                Err(err) => panic!("failed to connect sidecar tcp {addr}: {err}"),
            }
        };
        let (r, w) = stream.into_split();
        Self {
            reader: BufReader::new(r),
            writer: w,
            token: token.into(),
        }
    }

    async fn send(&mut self, mut payload: Value) -> Value {
        if let Value::Object(map) = &mut payload {
            map.insert(
                "token".to_owned(),
                Value::String(format!("Bearer {}", self.token)),
            );
        }
        let encoded = format!("{payload}\n");
        self.writer
            .write_all(encoded.as_bytes())
            .await
            .expect("write sidecar frame");
        self.writer.flush().await.expect("flush sidecar frame");

        let mut line = String::new();
        let n = self
            .reader
            .read_line(&mut line)
            .await
            .expect("read sidecar response");
        assert!(n > 0, "sidecar closed connection unexpectedly");
        serde_json::from_str(&line).expect("valid sidecar json response")
    }
}

async fn connect_downstream_mcp(mcp_url: &str) -> McpUpstreamClient {
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        let cfg = HttpUpstreamConfig::new(mcp_url);
        match McpUpstreamClient::connect_http(
            UpstreamId::new("downstream"),
            cfg,
            false,
            Arc::new(SystemClock::new()),
        )
        .await
        {
            Ok(client) => return client,
            Err(_) if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            Err(err) => panic!("failed to connect downstream MCP at {mcp_url}: {err}"),
        }
    }
}

struct ServeLaunch<'a> {
    config_path: &'a Path,
    policy_path: &'a Path,
    mode: &'a str,
    upstream_url: &'a str,
    mcp_bind: SocketAddr,
    sidecar_tcp: SocketAddr,
    sidecar_token: &'a str,
    extra_args: &'a [&'a str],
}

fn spawn_serve(spec: ServeLaunch<'_>) -> ChildGuard {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_specflow"));
    cmd.args([
        "serve",
        "--config",
        spec.config_path.to_str().unwrap(),
        "--policy",
        spec.policy_path.to_str().unwrap(),
        "--mode",
        spec.mode,
        "--upstream-http",
        spec.upstream_url,
        "--mcp-bind",
        &spec.mcp_bind.to_string(),
        "--sidecar-tcp",
        &spec.sidecar_tcp.to_string(),
        "--sidecar-token",
        spec.sidecar_token,
    ]);
    cmd.args(spec.extra_args);
    cmd.stdout(Stdio::null());
    cmd.stderr(Stdio::piped());
    let child = cmd.spawn().expect("spawn specflow serve");
    ChildGuard::new(child)
}

fn test_auth() -> AuthContext {
    AuthContext {
        tenant: TenantId::new("lab-tenant"),
        principal: PrincipalId::new("lab-user"),
        scopes: BTreeSet::from([
            "read:all".to_owned(),
            "write:email".to_owned(),
            "write:calendar".to_owned(),
            "weather.read".to_owned(),
            "calendar.read".to_owned(),
            "files.read".to_owned(),
            "products.read".to_owned(),
            "email.send".to_owned(),
            "calendar.write".to_owned(),
        ]),
        policy_epoch: PolicyEpoch(1),
        locale: "en-US".to_owned(),
        timezone: "UTC".to_owned(),
    }
}

async fn call_mcp_tool(client: &McpUpstreamClient, tool: &str, args: Value) -> Value {
    let resp = client
        .call(ToolCallRequest {
            turn: None,
            auth: test_auth(),
            tool: ToolId::new(tool),
            args: CanonicalArgs::from_value(&args).expect("canonical args"),
            idempotency_key: None,
            deadline: None,
            speculative: false,
        })
        .await
        .expect("mcp tool call succeeded");
    assert!(
        !resp.is_error,
        "tool '{tool}' returned error: {:?}",
        resp.payload
    );
    resp.payload
}

#[tokio::test]
async fn serve_inject_partial_transcript_speculates_and_returns_verified_context() {
    let tmp = TempDirGuard::new("inject");
    let trace_path = tmp.path().join("trace.jsonl");
    let cfg_path = tmp.write(
        "specflow.toml",
        &format!(
            "{LAB_CONFIG_TOML}\ntrace_level = \"detailed\"\ntrace_jsonl = {:?}",
            trace_path.to_str().unwrap()
        ),
    );
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);
    let db_path = tmp.path().join("state.sqlite3");

    let mock = RunningMock::spawn(FaultProfile {
        default_latency: LatencyProfile::Fixed { ms: 20 },
        ..FaultProfile::default()
    })
    .await;

    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();
    let serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "inject",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: "e2e-tok-inject",
        extra_args: &[
            "--sqlite-db",
            db_path.to_str().unwrap(),
            "--min-joint-confidence",
            "0.35",
        ],
    });

    let mcp_client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, "e2e-tok-inject").await;

    let r1 = sidecar
        .send(json!({
            "op": "ingest",
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "sess-inject", "turn": 1, "revision": 1 },
                "stable_prefix_bytes": 28,
                "text": "what is the weather in Porto",
                "is_final": false,
                "audio_end_sample": 16000,
                "observed_at": 1000000
            }
        }))
        .await;
    assert_eq!(r1["ok"], true);

    tokio::time::sleep(Duration::from_millis(160)).await;

    let r2 = sidecar
        .send(json!({
            "op": "ingest",
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "sess-inject", "turn": 1, "revision": 2 },
                "stable_prefix_bytes": 38,
                "text": "what is the weather forecast in Porto?",
                "is_final": false,
                "audio_end_sample": 24000,
                "observed_at": 2000000
            }
        }))
        .await;
    assert_eq!(r2["ok"], true);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut spec_completed = 0u64;
    while Instant::now() < deadline {
        let stats = sidecar.send(json!({ "op": "stats" })).await;
        assert_eq!(stats["ok"], true);
        spec_completed = stats["stats"]["speculative_completed"]
            .as_u64()
            .unwrap_or(0);
        if spec_completed >= 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    assert!(
        spec_completed >= 1,
        "expected pre-EOS speculative weather.forecast to complete"
    );

    let audit_before_eos = mock.server.audit_log();
    assert!(
        audit_before_eos
            .entries
            .iter()
            .any(|e| e.tool == "weather.forecast" && !e.is_error),
        "expected upstream mock to execute weather.forecast before EOS"
    );

    let before_resp = sidecar
        .send(json!({
            "op": "before_response",
            "session": "sess-inject",
            "turn": 1,
            "revision": 3,
            "final_text": "what is the weather forecast in Porto?"
        }))
        .await;
    assert_eq!(before_resp["ok"], true);
    let compiled = &before_resp["compiled_context"];
    assert!(
        compiled.is_object(),
        "expected verified CompiledContext, got: {before_resp}"
    );
    assert_eq!(compiled["complete"], true);
    let evidence = compiled["evidence"].as_array().expect("evidence array");
    assert!(
        evidence
            .iter()
            .any(|item| item["source"] == "weather.forecast"),
        "expected weather.forecast evidence in CompiledContext: {compiled}"
    );

    let calls_before = mock.server.audit_log().entries.len();
    let payload = call_mcp_tool(
        &mcp_client,
        "weather.forecast",
        json!({ "location": "Porto" }),
    )
    .await;
    assert_eq!(payload["location"], "Porto");
    let stats_after = sidecar.send(json!({ "op": "stats" })).await;
    assert!(
        stats_after["stats"]["cache_hits"].as_u64().unwrap_or(0) >= 1
            || mock.server.audit_log().entries.len() == calls_before,
        "expected cached hit for prefetched weather.forecast"
    );

    let reset = sidecar
        .send(json!({ "op": "reset_session", "session": "sess-inject" }))
        .await;
    assert_eq!(reset["ok"], true);

    let trace = sidecar.send(json!({"op": "trace_read", "after": 0})).await;
    assert_eq!(trace["ok"], true);
    let events = trace["trace"]["events"].as_array().unwrap();
    assert!(events.iter().any(|e| e["kind"] == "context_evidence"));
    assert!(
        events
            .iter()
            .any(|e| e["kind"] == "agent_call_finished" && e["origin"] == "cache_hit")
    );
    let trace_text = trace.to_string();
    assert!(!trace_text.contains("sess-inject"));
    assert!(!trace_text.contains("Porto"));
    assert!(!trace_text.contains("e2e-tok-inject"));
    let cursor = trace["trace"]["next_after"].as_u64().unwrap();
    let next = sidecar
        .send(json!({"op": "trace_read", "after": cursor}))
        .await;
    assert!(next["trace"]["events"].as_array().unwrap().is_empty());

    let jsonl = tokio::time::timeout(Duration::from_secs(2), async {
        loop {
            let text = std::fs::read_to_string(&trace_path).unwrap_or_default();
            if text.contains("agent_call_finished") && text.ends_with('\n') {
                break text;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("trace writer exported the call");
    assert!(
        jsonl
            .lines()
            .all(|line| serde_json::from_str::<Value>(line).is_ok())
    );
    assert!(!jsonl.contains("Porto"));

    for format in ["perfetto", "dot"] {
        let export = tokio::process::Command::new(env!("CARGO_BIN_EXE_specflow"))
            .arg("trace-view")
            .arg(&trace_path)
            .args(["--format", format])
            .output()
            .await
            .unwrap();
        assert!(export.status.success());
        let output = String::from_utf8(export.stdout).unwrap();
        if format == "perfetto" {
            let timeline: Value = serde_json::from_str(&output).unwrap();
            assert!(
                timeline["traceEvents"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|e| e["name"] == "dispatch")
            );
        } else {
            assert!(output.starts_with("digraph"));
            assert!(output.contains(" -> "));
        }
    }

    serve.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn serve_memory_mode_sync_l2_hits_local_store() {
    let tmp = TempDirGuard::new("memory");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);
    let db_path = tmp.path().join("memory.sqlite3");

    let mock = RunningMock::spawn(FaultProfile::default()).await;
    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();

    let serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "memory",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: "e2e-tok-memory",
        extra_args: &["--sqlite-db", db_path.to_str().unwrap()],
    });

    let mcp_client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, "e2e-tok-memory").await;

    let sync_resp = sidecar
        .send(json!({ "op": "sync_l2", "force": false }))
        .await;
    assert_eq!(sync_resp["ok"], true, "sync_l2 failed: {sync_resp}");
    assert_eq!(sync_resp["skipped"], false);
    assert!(sync_resp["synced_records"].as_u64().unwrap_or(0) >= 4);

    let cal_payload = call_mcp_tool(&mcp_client, "calendar.next_event", json!({})).await;
    assert!(
        cal_payload.get("title").is_some() || cal_payload.get("event_id").is_some(),
        "unexpected calendar.next_event L2 payload: {cal_payload}"
    );

    let files_payload = call_mcp_tool(&mcp_client, "files.search", json!({})).await;
    assert!(
        files_payload["files"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "unexpected files.search L2 payload: {files_payload}"
    );

    let stats = sidecar.send(json!({ "op": "stats" })).await;
    assert_eq!(stats["ok"], true);
    assert!(
        stats["stats"]["local_memory_hits"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 L2 local_memory_hits, got: {stats}"
    );

    let audit = mock.server.audit_log();
    assert!(
        audit.entries.is_empty(),
        "expected 0 upstream tool calls after L2 sync, got: {:?}",
        audit.entries
    );

    serve.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn serve_prepared_writes_bound_plan_hash_and_zero_speculative_writes() {
    let tmp = TempDirGuard::new("writes");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);
    let db_path = tmp.path().join("writes.sqlite3");

    let mock = RunningMock::spawn(FaultProfile::default()).await;
    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();

    let serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "prepared-writes",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: "e2e-tok-writes",
        extra_args: &["--sqlite-db", db_path.to_str().unwrap()],
    });

    let _mcp_client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, "e2e-tok-writes").await;

    let ingest = sidecar
        .send(json!({
            "op": "ingest",
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "sess-w", "turn": 1, "revision": 1 },
                "stable_prefix_bytes": 75,
                "text": "send an email to alex@acme.example with subject Status Update saying all good",
                "is_final": true,
                "audio_end_sample": 32000,
                "observed_at": 1000000
            }
        }))
        .await;
    assert_eq!(ingest["ok"], true);
    tokio::time::sleep(Duration::from_millis(120)).await;

    assert!(
        mock.server.state_snapshot().sent_emails.is_empty(),
        "speculative write must NEVER execute on transcript ingest"
    );
    assert!(
        mock.server
            .audit_log()
            .entries
            .iter()
            .all(|e| e.tool != "email.send"),
        "expected 0 upstream email.send calls before authorization"
    );

    let prep = sidecar
        .send(json!({
            "op": "prepare_write",
            "session": "sess-w",
            "tool": "email.send",
            "args": {
                "to": "alex@acme.example",
                "subject": "Quarterly Sync",
                "body": "Agenda attached."
            }
        }))
        .await;
    assert_eq!(prep["ok"], true, "prepare_write failed: {prep}");
    let action_id = prep["action"]["action_id"]
        .as_str()
        .expect("action_id")
        .to_owned();
    let plan_hash = prep["action"]["plan_hash"]
        .as_str()
        .expect("plan_hash")
        .to_owned();

    assert!(
        mock.server.state_snapshot().sent_emails.is_empty(),
        "prepare_write must remain strictly local (0 upstream writes)"
    );

    let auth_json = serde_json::to_value(test_auth()).unwrap();
    let expires_at = (Utc::now() + ChronoDuration::minutes(5)).to_rfc3339();

    let bad_hash_resp = sidecar
        .send(json!({
            "op": "authorize_commit",
            "action_id": action_id,
            "plan_hash": "tampered-plan-hash",
            "principal": "lab-user",
            "auth_context": auth_json,
            "expires_at": expires_at
        }))
        .await;
    assert_eq!(bad_hash_resp["ok"], false);
    assert!(
        bad_hash_resp["error"]
            .as_str()
            .unwrap_or("")
            .contains("plan_hash"),
        "expected plan_hash mismatch error, got: {bad_hash_resp}"
    );
    assert!(
        mock.server.state_snapshot().sent_emails.is_empty(),
        "rejected authorization must produce 0 upstream writes"
    );

    let commit_resp = sidecar
        .send(json!({
            "op": "authorize_commit",
            "action_id": action_id,
            "plan_hash": plan_hash,
            "principal": "lab-user",
            "auth_context": auth_json,
            "expires_at": expires_at
        }))
        .await;
    assert_eq!(
        commit_resp["ok"], true,
        "authorize_commit failed: {commit_resp}"
    );
    assert_eq!(commit_resp["state"], "committed");
    assert_eq!(commit_resp["plan_hash"], plan_hash);

    let state = mock.server.state_snapshot();
    assert_eq!(state.sent_emails.len(), 1);
    assert_eq!(state.sent_emails[0].to, "alex@acme.example");
    assert_eq!(state.sent_emails[0].subject, "Quarterly Sync");

    serve.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn serve_oracle_hint_rejected_without_flags_and_enabled_with_both() {
    let tmp = TempDirGuard::new("oracle");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);

    let output = Command::new(env!("CARGO_BIN_EXE_specflow"))
        .args([
            "serve",
            "--config",
            cfg_path.to_str().unwrap(),
            "--policy",
            pol_path.to_str().unwrap(),
            "--mode",
            "oracle",
        ])
        .output()
        .await
        .expect("run specflow serve --mode oracle without --allow-oracle");
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("--allow-oracle"),
        "expected --allow-oracle error message, got: {stderr}"
    );

    let mock = RunningMock::spawn(FaultProfile::default()).await;

    let mcp_inject = pick_free_port();
    let sidecar_inject = pick_free_port();
    let serve_inject = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "inject",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_inject,
        sidecar_tcp: sidecar_inject,
        sidecar_token: "e2e-tok-no-oracle",
        extra_args: &[],
    });
    let _c1 = connect_downstream_mcp(&format!("http://{mcp_inject}/mcp")).await;
    let mut sc1 = SidecarTestClient::connect(sidecar_inject, "e2e-tok-no-oracle").await;
    let denied = sc1
        .send(json!({
            "op": "oracle_hint",
            "session": "s-oracle",
            "turn": 1,
            "tool": "weather.forecast",
            "args": { "location": "Lisbon" }
        }))
        .await;
    assert_eq!(denied["ok"], false);
    assert!(
        denied["error"]
            .as_str()
            .unwrap_or("")
            .contains("--allow-oracle"),
        "expected oracle_hint denial, got: {denied}"
    );
    serve_inject.stop().await;

    let mcp_oracle = pick_free_port();
    let sidecar_oracle = pick_free_port();
    let serve_oracle = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "oracle",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_oracle,
        sidecar_tcp: sidecar_oracle,
        sidecar_token: "e2e-tok-oracle",
        extra_args: &["--allow-oracle"],
    });
    let mcp_client = connect_downstream_mcp(&format!("http://{mcp_oracle}/mcp")).await;
    let mut sc2 = SidecarTestClient::connect(sidecar_oracle, "e2e-tok-oracle").await;
    let accepted = sc2
        .send(json!({
            "op": "oracle_hint",
            "session": "s-oracle",
            "turn": 1,
            "tool": "weather.forecast",
            "args": { "location": "Lisbon" }
        }))
        .await;
    assert_eq!(accepted["ok"], true, "oracle_hint failed: {accepted}");
    assert_eq!(accepted["dispatched"], true);

    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let stats = sc2.send(json!({ "op": "stats" })).await;
        if stats["stats"]["speculative_completed"]
            .as_u64()
            .unwrap_or(0)
            >= 1
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    let payload = call_mcp_tool(
        &mcp_client,
        "weather.forecast",
        json!({ "location": "Lisbon" }),
    )
    .await;
    assert_eq!(payload["location"], "Lisbon");
    let stats = sc2.send(json!({ "op": "stats" })).await;
    assert!(stats["stats"]["oracle_dispatches"].as_u64().unwrap_or(0) >= 1);
    assert!(stats["stats"]["cache_hits"].as_u64().unwrap_or(0) >= 1);

    serve_oracle.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn serve_starvation_resistance_under_speculative_flood() {
    let tmp = TempDirGuard::new("starvation");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);

    let mut tool_latencies = BTreeMap::new();
    tool_latencies.insert(
        "products.search".to_owned(),
        LatencyProfile::Fixed { ms: 1_500 },
    );
    tool_latencies.insert("calc.evaluate".to_owned(), LatencyProfile::Zero);

    let mock = RunningMock::spawn(FaultProfile {
        default_latency: LatencyProfile::Zero,
        tool_latencies,
        ..FaultProfile::default()
    })
    .await;

    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();
    let serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "oracle",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: "e2e-tok-starve",
        extra_args: &["--allow-oracle", "--max-speculative-concurrency", "2"],
    });

    let mcp_client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, "e2e-tok-starve").await;

    for idx in 1..=6 {
        let resp = sidecar
            .send(json!({
                "op": "oracle_hint",
                "session": format!("flood-{idx}"),
                "turn": 1,
                "tool": "products.search",
                "args": { "query": format!("laptop-{idx}") }
            }))
            .await;
        assert_eq!(resp["ok"], true);
    }

    tokio::time::sleep(Duration::from_millis(60)).await;

    let started = Instant::now();
    let calc_payload = call_mcp_tool(
        &mcp_client,
        "calc.evaluate",
        json!({ "expression": "6 * 7" }),
    )
    .await;
    let elapsed = started.elapsed();

    assert_eq!(calc_payload["result"], json!(42.0));
    assert!(
        elapsed < Duration::from_millis(500),
        "ordinary authorized call was starved by speculative flood: took {elapsed:?}"
    );

    serve.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn serve_baseline_mode_bypasses_caching_and_speculation() {
    let tmp = TempDirGuard::new("baseline");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);

    let mock = RunningMock::spawn(FaultProfile::default()).await;
    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();

    let serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "baseline",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: "e2e-tok-base",
        extra_args: &[],
    });

    let mcp_client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, "e2e-tok-base").await;

    let p1 = call_mcp_tool(
        &mcp_client,
        "weather.forecast",
        json!({ "location": "Porto" }),
    )
    .await;
    let p2 = call_mcp_tool(
        &mcp_client,
        "weather.forecast",
        json!({ "location": "Porto" }),
    )
    .await;
    assert_eq!(p1["location"], "Porto");
    assert_eq!(p2["location"], "Porto");
    assert_eq!(
        mock.server.audit_log().entries.len(),
        2,
        "baseline mode must pass every call directly to upstream without caching"
    );

    let denied = sidecar
        .send(json!({
            "op": "oracle_hint",
            "session": "s-base",
            "turn": 1,
            "tool": "weather.forecast",
            "args": { "location": "Porto" }
        }))
        .await;
    assert_eq!(denied["ok"], false);

    let stats = sidecar.send(json!({ "op": "stats" })).await;
    assert_eq!(stats["ok"], true);
    assert_eq!(stats["mode"], "baseline");

    serve.stop().await;
    mock.shutdown().await;
}

#[tokio::test]
async fn mock_server_and_eval_predictor_cli_subcommands_work_end_to_end() {
    let mock_addr = pick_free_port();
    let proxy_addr = pick_free_port();

    let mut mock_cmd = Command::new(env!("CARGO_BIN_EXE_specflow"));
    mock_cmd.args([
        "mock-server",
        "--bind",
        &mock_addr.to_string(),
        "--proxy-bind",
        &proxy_addr.to_string(),
        "--seed",
        "77",
        "--latency-profile",
        "zero",
    ]);
    mock_cmd.stdout(Stdio::null());
    mock_cmd.stderr(Stdio::piped());
    let mock_proc = ChildGuard::new(mock_cmd.spawn().expect("spawn mock-server"));

    let http = reqwest::Client::new();
    let deadline = Instant::now() + Duration::from_secs(10);
    let state_resp: Value = loop {
        match http
            .get(format!("http://{mock_addr}/admin/state"))
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => break resp.json().await.unwrap(),
            _ if Instant::now() < deadline => {
                tokio::time::sleep(Duration::from_millis(25)).await;
            }
            Err(err) => panic!("mock-server /admin/state unreachable: {err}"),
            Ok(resp) => panic!("mock-server /admin/state status {}", resp.status()),
        }
    };
    assert_eq!(state_resp["seed"], 77);

    let proxy_stats: Value = http
        .get(format!("http://{mock_addr}/proxy/stats"))
        .send()
        .await
        .expect("get /proxy/stats")
        .json()
        .await
        .unwrap();
    assert_eq!(proxy_stats["currently_unavailable"], false);

    let proxied_client = connect_downstream_mcp(&format!("http://{proxy_addr}/mcp")).await;
    let tools = proxied_client
        .list_tools()
        .await
        .expect("list_tools via proxy");
    assert!(tools.len() >= 14);

    mock_proc.stop().await;

    let tmp = TempDirGuard::new("eval-predictor");
    let out_json = tmp.path().join("eval.json");
    let out_md = tmp.path().join("eval.md");
    let eval_out = Command::new(env!("CARGO_BIN_EXE_specflow"))
        .args([
            "eval-predictor",
            "--seed",
            "42",
            "--epochs",
            "5",
            "--threshold",
            "0.45",
            "--out-json",
            out_json.to_str().unwrap(),
            "--out-md",
            out_md.to_str().unwrap(),
        ])
        .output()
        .await
        .expect("run eval-predictor");
    assert!(
        eval_out.status.success(),
        "eval-predictor failed: {}",
        String::from_utf8_lossy(&eval_out.stderr)
    );
    let json_val: Value =
        serde_json::from_str(&std::fs::read_to_string(&out_json).unwrap()).unwrap();
    assert_eq!(json_val["leakage_verified"], true);
    let md_text = std::fs::read_to_string(&out_md).unwrap();
    assert!(md_text.contains("# Predictor Generalization Evaluation Report"));
}

#[tokio::test]
async fn serve_prepared_snapshot_and_select_prepared_hides_selector_by_default() {
    let tmp = TempDirGuard::new("prepared-ops");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);
    let mock = RunningMock::spawn(FaultProfile {
        default_latency: LatencyProfile::Fixed { ms: 20 },
        ..FaultProfile::default()
    })
    .await;

    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();
    let token = "prep-tok";
    let _serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "inject",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: token,
        extra_args: &["--min-joint-confidence", "0.35"],
    });

    let client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let tools = client.list_tools().await.expect("list_tools");
    assert!(
        !tools
            .iter()
            .any(|t| t.id.as_str() == "specflow.select_prepared"),
        "transparent mode must hide specflow.select_prepared when expose_prepared_selector=false"
    );

    let mut sidecar = SidecarTestClient::connect(sidecar_addr, token).await;
    let ing_resp = sidecar
        .send(json!({
            "op": "ingest",
            "auth_context": serde_json::to_value(test_auth()).unwrap(),
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "s-prep-e2e", "turn": 1, "revision": 1 },
                "stable_prefix_bytes": 38,
                "text": "What is the weather in Tokyo tomorrow?",
                "is_final": true,
                "audio_end_sample": 0,
                "observed_at": 100
            }
        }))
        .await;
    assert_eq!(ing_resp["ok"], true);
    tokio::time::sleep(Duration::from_millis(80)).await;

    let snap_resp = sidecar
        .send(json!({
            "op": "prepared_snapshot",
            "session": "s-prep-e2e",
            "turn": 1,
            "revision": 1,
            "auth_context": serde_json::to_value(test_auth()).unwrap(),
        }))
        .await;
    assert_eq!(snap_resp["ok"], true);
    let reads = snap_resp["snapshot"]["reads"]
        .as_array()
        .expect("reads array");
    assert!(!reads.is_empty());
    let first_id = reads[0]["id"].as_str().unwrap().to_owned();

    let sel_resp = sidecar
        .send(json!({
            "op": "select_prepared",
            "session": "s-prep-e2e",
            "turn": 1,
            "revision": 1,
            "ids": [first_id],
            "auth_context": serde_json::to_value(test_auth()).unwrap(),
        }))
        .await;
    assert_eq!(sel_resp["ok"], true);
    assert_eq!(sel_resp["outcomes"][0]["outcome"], "served");
    assert_eq!(
        sel_resp["outcomes"][0]["response"]["payload"]["location"],
        "Tokyo"
    );

    // Replay of already-consumed p1 must fall back
    let replay_resp = sidecar
        .send(json!({
            "op": "select_prepared",
            "session": "s-prep-e2e",
            "turn": 1,
            "revision": 1,
            "ids": [first_id],
            "auth_context": serde_json::to_value(test_auth()).unwrap(),
        }))
        .await;
    assert_eq!(replay_resp["ok"], true);
    assert_eq!(replay_resp["outcomes"][0]["outcome"], "fallback_required");

    // Cross-session selection must fall back
    let cross_resp = sidecar
        .send(json!({
            "op": "select_prepared",
            "session": "other-session",
            "turn": 1,
            "revision": 1,
            "ids": [first_id],
            "auth_context": serde_json::to_value(test_auth()).unwrap(),
        }))
        .await;
    assert_eq!(cross_resp["ok"], true);
    assert_eq!(cross_resp["outcomes"][0]["outcome"], "fallback_required");
}

#[tokio::test]
async fn serve_enforces_single_user_boundaries_and_session_scope_attenuation() {
    let tmp = TempDirGuard::new("single-user-auth");
    let cfg_path = tmp.write("specflow.toml", LAB_CONFIG_TOML);
    let pol_path = tmp.write("tool-policy.toml", LAB_POLICY_TOML);
    let mock = RunningMock::spawn(FaultProfile {
        default_latency: LatencyProfile::Fixed { ms: 20 },
        ..FaultProfile::default()
    })
    .await;

    let mcp_addr = pick_free_port();
    let sidecar_addr = pick_free_port();
    let token = "auth-tok";
    let _serve = spawn_serve(ServeLaunch {
        config_path: &cfg_path,
        policy_path: &pol_path,
        mode: "transparent",
        upstream_url: &mock.mcp_url,
        mcp_bind: mcp_addr,
        sidecar_tcp: sidecar_addr,
        sidecar_token: token,
        extra_args: &[],
    });

    let client = connect_downstream_mcp(&format!("http://{mcp_addr}/mcp")).await;
    let mut sidecar = SidecarTestClient::connect(sidecar_addr, token).await;

    let mut cross_tenant = test_auth();
    cross_tenant.tenant = TenantId::new("foreign-tenant");
    let bad_tenant = sidecar
        .send(json!({
            "op": "ingest",
            "auth_context": serde_json::to_value(cross_tenant).unwrap(),
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "s-bad", "turn": 1, "revision": 1 },
                "text": "weather in Tokyo",
                "stable_prefix_bytes": 16,
                "is_final": true,
                "audio_end_sample": 0,
                "observed_at": 100
            }
        }))
        .await;
    assert_eq!(bad_tenant["ok"], false);

    let mut escalated = test_auth();
    escalated.scopes.insert("admin.root".to_owned());
    let bad_scope = sidecar
        .send(json!({
            "op": "ingest",
            "auth_context": serde_json::to_value(escalated).unwrap(),
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "s-bad-scope", "turn": 1, "revision": 1 },
                "text": "weather in Tokyo",
                "stable_prefix_bytes": 16,
                "is_final": true,
                "audio_end_sample": 0,
                "observed_at": 100
            }
        }))
        .await;
    assert_eq!(bad_scope["ok"], false);

    let warm_res = client
        .call(ToolCallRequest {
            turn: None,
            auth: test_auth(),
            tool: ToolId::new("calendar.list_events"),
            args: CanonicalArgs::from_value(&json!({ "date": "today" })).unwrap(),
            idempotency_key: None,
            deadline: None,
            speculative: false,
        })
        .await
        .expect("warm call");
    assert!(!warm_res.is_error);

    let mut attenuated = test_auth();
    attenuated.scopes = BTreeSet::from(["weather.read".to_owned()]);
    let ingest_att = sidecar
        .send(json!({
            "op": "ingest",
            "auth_context": serde_json::to_value(attenuated).unwrap(),
            "event": {
                "type": "transcript_delta",
                "turn": { "session": "s-attenuated-mcp", "turn": 1, "revision": 1 },
                "text": "List my calendar events today.",
                "stable_prefix_bytes": 30,
                "is_final": true,
                "audio_end_sample": 0,
                "observed_at": 200
            }
        }))
        .await;
    assert_eq!(ingest_att["ok"], true);
    tokio::time::sleep(Duration::from_millis(50)).await;

    let http = reqwest::Client::new();
    let mcp_url = format!("http://{mcp_addr}/mcp");
    let init_resp = http
        .post(&mcp_url)
        .header("Accept", "application/json, text/event-stream")
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0.1" }
            }
        }))
        .send()
        .await
        .unwrap();
    let mcp_session_id = init_resp
        .headers()
        .get("mcp-session-id")
        .unwrap()
        .to_str()
        .unwrap()
        .to_owned();
    let _ = http
        .post(&mcp_url)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &mcp_session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        }))
        .send()
        .await
        .unwrap();

    let blocked_resp = http
        .post(&mcp_url)
        .header("Accept", "application/json, text/event-stream")
        .header("mcp-session-id", &mcp_session_id)
        .json(&json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "calendar.list_events",
                "arguments": { "date": "today" },
                "_meta": {
                    "specflow.dev/turn": { "session": "s-attenuated-mcp", "turn": 1, "revision": 1 }
                }
            }
        }))
        .send()
        .await
        .unwrap();
    let blocked_text = blocked_resp.text().await.unwrap();
    assert!(
        blocked_text.to_lowercase().contains("unauthorized"),
        "expected attenuated session call to fail closed with unauthorized, got: {blocked_text}"
    );
}
