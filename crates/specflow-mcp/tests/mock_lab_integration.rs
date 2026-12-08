use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use specflow_core::actions::InMemoryWriteLedger;
use specflow_core::clock::{Clock, SystemClock};
use specflow_core::config::{OperationMode, SpecflowConfig};
use specflow_core::engine::SpecflowEngine;
use specflow_core::error::SpecflowError;
use specflow_core::policy::{EffectClass, PolicyEngine};
use specflow_core::predict::MicroPredictor;
use specflow_core::telemetry::{TraceKind, TraceLevel};
use specflow_core::traits::ToolExecutor;
use specflow_core::types::{
    AuthContext, CanonicalArgs, Event, PolicyEpoch, PrincipalId, ResourceChanged, SessionId,
    SourceVersion, TenantId, ToolCallOrigin, ToolCallRequest, ToolId, ToolSpec, TranscriptDelta,
    TurnRef, UpstreamId,
};
use specflow_mcp::{
    AdminAckResponse, AdminMutateRequest, AdminResetRequest, AuditLogResponse, CalendarEvent,
    CorrelatedFaultGroup, FaultCallKey, FaultKind, FaultProfile, FaultProxyConfig, FaultRule,
    HttpBindConfig, HttpUpstreamConfig, LatencyProfile, LoopbackFaultProxy, McpUpstreamClient,
    ProxyDirection, ProxyFaultMode, StatefulMockMcpServer, WorldStateSnapshot,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;

struct TestLabServer {
    addr: SocketAddr,
    mcp_url: String,
    base_url: String,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<()>,
}

impl TestLabServer {
    async fn spawn(mock: &StatefulMockMcpServer) -> Self {
        let cfg = HttpBindConfig::loopback_ephemeral();
        let router = mock
            .build_combined_http_router(&cfg)
            .expect("combined router");
        let listener = TcpListener::bind(cfg.bind_addr)
            .await
            .expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, router)
                .with_graceful_shutdown(async {
                    let _ = shutdown_rx.await;
                })
                .await;
        });
        Self {
            addr,
            mcp_url: format!("http://{addr}/mcp"),
            base_url: format!("http://{addr}"),
            shutdown_tx: Some(shutdown_tx),
            handle,
        }
    }

    async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = tokio::time::timeout(Duration::from_secs(2), self.handle).await;
    }
}

fn test_auth() -> AuthContext {
    AuthContext {
        tenant: TenantId::new("tenant-lab"),
        principal: PrincipalId::new("user-lab"),
        scopes: BTreeSet::from([
            "weather.read".to_owned(),
            "calendar.read".to_owned(),
            "calendar.write".to_owned(),
            "email.read".to_owned(),
            "email.send".to_owned(),
            "contacts.read".to_owned(),
            "files.read".to_owned(),
            "travel.read".to_owned(),
            "products.read".to_owned(),
        ]),
        policy_epoch: PolicyEpoch(1),
        locale: "en-US".to_owned(),
        timezone: "Europe/Lisbon".to_owned(),
    }
}

fn call_req(tool: &str, args: Value) -> ToolCallRequest {
    ToolCallRequest {
        turn: None,
        auth: test_auth(),
        tool: ToolId::new(tool),
        args: CanonicalArgs::from_value(&args).expect("canonical args"),
        idempotency_key: None,
        deadline: None,
        speculative: false,
    }
}

async fn connect_client(url: &str) -> McpUpstreamClient {
    let mut cfg = HttpUpstreamConfig::new(url.to_owned());
    cfg.connect_timeout_ms = 2_000;
    cfg.request_timeout_ms = 5_000;
    McpUpstreamClient::connect_http(
        UpstreamId::new("lab"),
        cfg,
        false,
        Arc::new(SystemClock::new()),
    )
    .await
    .expect("connect mcp http client")
}

#[tokio::test]
async fn all_seven_domains_resources_pagination_and_writes_over_mcp_http() {
    let mock = StatefulMockMcpServer::default();
    let srv = TestLabServer::spawn(&mock).await;
    let client = connect_client(&srv.mcp_url).await;

    let tools = client.list_tools().await.expect("list_tools");
    let names: BTreeSet<String> = tools.iter().map(|t| t.id.0.clone()).collect();
    assert_eq!(names.len(), 16);
    for expected in [
        "weather.forecast",
        "location.resolve",
        "calendar.list_events",
        "calendar.next_event",
        "calendar.create_event",
        "email.search",
        "email.read",
        "email.send",
        "contacts.search",
        "contacts.get",
        "files.search",
        "files.read",
        "travel.search_flights",
        "products.search",
        "calc.evaluate",
        "calc.convert_units",
    ] {
        assert!(names.contains(expected), "missing tool {expected}");
    }

    let wx = client
        .call(call_req(
            "weather.forecast",
            json!({ "location": "London", "date": "2026-05-14", "units": "imperial" }),
        ))
        .await
        .expect("weather.forecast");
    assert!(!wx.is_error);
    assert_eq!(wx.payload["units"], "imperial");
    assert_eq!(wx.payload["condition"], "light_rain");
    assert_eq!(wx.payload["advisory"], "carry_umbrella");

    let springfield = client
        .call(call_req(
            "location.resolve",
            json!({ "query": "Springfield" }),
        ))
        .await
        .expect("location.resolve springfield");
    assert_eq!(springfield.payload["ambiguous"], true);
    assert!(
        springfield.payload["candidates"]
            .as_array()
            .expect("candidates")
            .len()
            >= 3
    );

    let portland = client
        .call(call_req("location.resolve", json!({ "query": "Portland" })))
        .await
        .expect("location.resolve portland");
    assert_eq!(portland.payload["ambiguous"], true);
    assert_eq!(
        portland.payload["candidates"]
            .as_array()
            .expect("candidates")
            .len(),
        2
    );

    let page1 = client
        .call(call_req(
            "calendar.list_events",
            json!({ "range": "all", "page_size": 2 }),
        ))
        .await
        .expect("calendar page 1");
    assert_eq!(page1.payload["events"].as_array().unwrap().len(), 2);
    let tok = page1.payload["next_page_token"]
        .as_str()
        .expect("next_page_token")
        .to_owned();
    let page2 = client
        .call(call_req(
            "calendar.list_events",
            json!({ "range": "all", "page_size": 2, "page_token": tok }),
        ))
        .await
        .expect("calendar page 2");
    assert_eq!(page2.payload["events"].as_array().unwrap().len(), 2);
    assert_ne!(
        page1.payload["events"][0]["event_id"],
        page2.payload["events"][0]["event_id"]
    );

    let next_ev = client
        .call(call_req("calendar.next_event", json!({ "range": "today" })))
        .await
        .expect("calendar.next_event");
    assert_eq!(next_ev.payload["title"], "Architecture Review");

    let created1 = client
        .call(call_req(
            "calendar.create_event",
            json!({
                "title": "Lab Debrief",
                "start_time": "2026-05-12T17:00:00+01:00",
                "end_time": "2026-05-12T17:30:00+01:00",
                "attendees": ["alex.chen@acme.example"],
                "idempotency_key": "evt-key-1"
            }),
        ))
        .await
        .expect("calendar.create_event");
    assert_eq!(created1.payload["deduplicated"], false);

    let created2 = client
        .call(call_req(
            "calendar.create_event",
            json!({
                "title": "Lab Debrief",
                "start_time": "2026-05-12T17:00:00+01:00",
                "end_time": "2026-05-12T17:30:00+01:00",
                "idempotency_key": "evt-key-1"
            }),
        ))
        .await
        .expect("calendar.create_event idempotent");
    assert_eq!(created2.payload["deduplicated"], true);
    assert_eq!(mock.state_snapshot().committed_events.len(), 1);

    let unread = client
        .call(call_req(
            "email.search",
            json!({ "unread_only": true, "page_size": 2 }),
        ))
        .await
        .expect("email.search");
    assert_eq!(unread.payload["messages"].as_array().unwrap().len(), 2);
    assert!(unread.payload["next_page_token"].is_string());

    let large_mail = client
        .call(call_req("email.read", json!({ "message_id": "msg-008" })))
        .await
        .expect("email.read large");
    assert!(!large_mail.is_error);
    assert!(large_mail.payload["body"].as_str().unwrap().len() > 8_000);

    let sent = client
        .call(call_req(
            "email.send",
            json!({
                "to": "alex.chen@acme.example",
                "subject": "Debrief",
                "body": "See you at 17:00",
                "idempotency_key": "mail-key-1"
            }),
        ))
        .await
        .expect("email.send");
    assert_eq!(sent.payload["status"], "sent");
    assert_eq!(sent.payload["deduplicated"], false);
    assert_eq!(mock.state_snapshot().sent_emails.len(), 1);

    let alex = client
        .call(call_req("contacts.search", json!({ "query": "Alex" })))
        .await
        .expect("contacts.search");
    assert_eq!(alex.payload["ambiguous"], true);
    assert_eq!(alex.payload["matches"].as_array().unwrap().len(), 3);

    let rivera = client
        .call(call_req(
            "contacts.get",
            json!({ "contact_id": "cnt-alex-rivera" }),
        ))
        .await
        .expect("contacts.get");
    assert_eq!(rivera.payload["email"], "alex.rivera@acme.example");
    assert!(rivera.payload.get("phone").is_none());

    let fsearch = client
        .call(call_req(
            "files.search",
            json!({ "folder": "engineering", "page_size": 1 }),
        ))
        .await
        .expect("files.search");
    assert_eq!(fsearch.payload["files"].as_array().unwrap().len(), 1);
    assert!(fsearch.payload["next_page_token"].is_string());

    let large_file = client
        .call(call_req(
            "files.read",
            json!({ "file_id": "file-eng-large" }),
        ))
        .await
        .expect("files.read large");
    assert!(large_file.payload["content"].as_str().unwrap().len() > 10_000);

    let flights = client
        .call(call_req(
            "travel.search_flights",
            json!({
                "origin": "Lisbon",
                "destination": "London",
                "date": "2026-05-14",
                "cabin": "economy",
                "max_price": 450
            }),
        ))
        .await
        .expect("travel.search_flights");
    assert_eq!(flights.payload["origin"], "LIS");
    assert_eq!(flights.payload["destination"], "LHR");
    assert!(!flights.payload["flights"].as_array().unwrap().is_empty());

    let products = client
        .call(call_req(
            "products.search",
            json!({
                "category": "audio",
                "max_price": 300,
                "in_stock_only": true,
                "page_size": 5
            }),
        ))
        .await
        .expect("products.search");
    assert_eq!(products.payload["products"].as_array().unwrap().len(), 2);

    let calc = client
        .call(call_req(
            "calc.evaluate",
            json!({ "expression": "3240 * (1 - 15%)" }),
        ))
        .await
        .expect("calc.evaluate");
    assert_eq!(calc.payload["result"], 2754.0);

    let conv = client
        .call(call_req(
            "calc.convert_units",
            json!({ "value": 100.0, "from_unit": "celsius", "to_unit": "fahrenheit" }),
        ))
        .await
        .expect("calc.convert_units");
    assert_eq!(conv.payload["converted_value"], 212.0);

    let resources = client.list_resources().await.expect("list_resources");
    let uris: BTreeSet<String> = resources.into_iter().map(|r| r.uri).collect();
    assert!(uris.contains("calendar://events/upcoming"));
    assert!(uris.contains("files://notes/index"));

    let cal_res = client
        .read_resource("calendar://events/upcoming")
        .await
        .expect("read calendar resource");
    let cal_json: Value = serde_json::from_str(cal_res[0].text.as_deref().unwrap()).expect("json");
    assert!(
        cal_json["events"]
            .as_array()
            .unwrap()
            .iter()
            .any(|e| e["title"] == "Lab Debrief")
    );

    let files_res = client
        .read_resource("files://notes/index")
        .await
        .expect("read files resource");
    let files_json: Value =
        serde_json::from_str(files_res[0].text.as_deref().unwrap()).expect("json");
    assert!(files_json["files"].as_array().unwrap().len() >= 6);

    drop(client);
    srv.shutdown().await;
}

#[tokio::test]
async fn deterministic_fault_schedule_equivalence_under_reordered_calls() {
    let mock = StatefulMockMcpServer::default();
    let srv = TestLabServer::spawn(&mock).await;
    let http = reqwest::Client::new();

    let fault_profile = FaultProfile {
        default_latency: LatencyProfile::Instant,
        rules: vec![FaultRule {
            tools: vec![
                "weather.forecast".to_owned(),
                "contacts.search".to_owned(),
                "files.search".to_owned(),
            ],
            probability: 0.5,
            only_attempts: None,
            kind: FaultKind::HttpError {
                status_code: 503,
                message: Some("deterministic overload".to_owned()),
            },
        }],
        correlated_groups: vec![CorrelatedFaultGroup {
            group_id: "calendar_cluster".to_owned(),
            tools: vec!["calendar.*".to_owned()],
            probability: 0.5,
            only_attempts: None,
            kind: FaultKind::RateLimit {
                retry_after_ms: 250,
                message: Some("calendar throttled".to_owned()),
            },
        }],
        ..FaultProfile::default()
    };

    let resp = http
        .post(format!("{}/admin/faults", srv.base_url))
        .json(&fault_profile)
        .send()
        .await
        .expect("post /admin/faults");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    let client = connect_client(&srv.mcp_url).await;

    let calls = vec![
        ("weather.forecast", json!({ "location": "Porto" })),
        ("calendar.next_event", json!({ "range": "today" })),
        ("calendar.list_events", json!({ "range": "week" })),
        ("contacts.search", json!({ "query": "Alex" })),
        ("files.search", json!({ "folder": "engineering" })),
    ];

    http.post(format!("{}/admin/reset", srv.base_url))
        .json(&AdminResetRequest {
            scenario_id: "paired-scenario-42".to_owned(),
            seed: 9001,
            snapshot_name: "default".to_owned(),
            clear_faults: false,
        })
        .send()
        .await
        .expect("reset A");

    for (tool, args) in &calls {
        let _ = client.call(call_req(tool, args.clone())).await;
    }
    let audit_a: AuditLogResponse = http
        .get(format!("{}/admin/audit", srv.base_url))
        .send()
        .await
        .expect("audit A")
        .json()
        .await
        .expect("parse audit A");

    http.post(format!("{}/admin/reset", srv.base_url))
        .json(&AdminResetRequest {
            scenario_id: "paired-scenario-42".to_owned(),
            seed: 9001,
            snapshot_name: "default".to_owned(),
            clear_faults: false,
        })
        .send()
        .await
        .expect("reset B");

    for (tool, args) in calls.iter().rev() {
        let _ = client.call(call_req(tool, args.clone())).await;
    }
    let audit_b: AuditLogResponse = http
        .get(format!("{}/admin/audit", srv.base_url))
        .send()
        .await
        .expect("audit B")
        .json()
        .await
        .expect("parse audit B");

    assert_eq!(audit_a.entries.len(), calls.len());
    assert_eq!(audit_b.entries.len(), calls.len());

    let map_a: BTreeMap<(String, String), (Option<String>, bool)> = audit_a
        .entries
        .iter()
        .map(|e| {
            (
                (
                    e.tool.clone(),
                    CanonicalArgs::from_value(&e.args)
                        .unwrap()
                        .as_str()
                        .to_owned(),
                ),
                (e.fault_applied.clone(), e.is_error),
            )
        })
        .collect();
    let map_b: BTreeMap<(String, String), (Option<String>, bool)> = audit_b
        .entries
        .iter()
        .map(|e| {
            (
                (
                    e.tool.clone(),
                    CanonicalArgs::from_value(&e.args)
                        .unwrap()
                        .as_str()
                        .to_owned(),
                ),
                (e.fault_applied.clone(), e.is_error),
            )
        })
        .collect();

    assert_eq!(map_a, map_b);

    let cal_next_key = (
        "calendar.next_event".to_owned(),
        CanonicalArgs::from_value(&json!({ "range": "today" }))
            .unwrap()
            .as_str()
            .to_owned(),
    );
    let cal_list_key = (
        "calendar.list_events".to_owned(),
        CanonicalArgs::from_value(&json!({ "range": "week" }))
            .unwrap()
            .as_str()
            .to_owned(),
    );
    assert_eq!(map_a[&cal_next_key], map_a[&cal_list_key]);

    let k_wx = FaultCallKey::new(
        9001,
        "paired-scenario-42",
        "weather.forecast",
        "{\"location\":\"Porto\"}",
        1,
    );
    assert_eq!(
        fault_profile.compute_delay(&k_wx, 0),
        fault_profile.compute_delay(&k_wx, 0)
    );

    drop(client);
    srv.shutdown().await;
}

#[tokio::test]
async fn admin_reset_mutate_audit_and_unknown_write_outcome() {
    let mock = StatefulMockMcpServer::default();
    let srv = TestLabServer::spawn(&mock).await;
    let http = reqwest::Client::new();
    let client = connect_client(&srv.mcp_url).await;

    let mut_ack: AdminAckResponse = http
        .post(format!("{}/admin/mutate", srv.base_url))
        .json(&AdminMutateRequest {
            bump_version: Some(3),
            add_calendar_event: Some(CalendarEvent {
                event_id: "evt-ext-99".to_owned(),
                title: "External Emergency Sync".to_owned(),
                start_time: "2026-05-12T12:00:00+01:00".to_owned(),
                end_time: "2026-05-12T12:30:00+01:00".to_owned(),
                timezone: "Europe/Lisbon".to_owned(),
                attendees: Vec::new(),
                location: None,
                notes: None,
                meeting_url: None,
                idempotency_key: None,
            }),
            revoke_principal: Some("default".to_owned()),
            ..AdminMutateRequest::default()
        })
        .send()
        .await
        .expect("mutate")
        .json()
        .await
        .expect("ack");
    assert!(mut_ack.ok);
    assert_eq!(mut_ack.source_version, 5);

    let revoked_err = client
        .call(call_req("weather.forecast", json!({ "location": "Porto" })))
        .await
        .expect_err("revoked principal must fail");
    assert!(matches!(revoked_err, SpecflowError::Protocol(_)));

    let audit_revoked: AuditLogResponse = http
        .get(format!("{}/admin/audit", srv.base_url))
        .send()
        .await
        .expect("audit")
        .json()
        .await
        .expect("parse audit");
    assert_eq!(audit_revoked.entries.len(), 1);
    assert!(!audit_revoked.entries[0].auth_valid);
    assert_eq!(
        audit_revoked.entries[0].fault_applied.as_deref(),
        Some("permission_revoked")
    );

    http.post(format!("{}/admin/mutate", srv.base_url))
        .json(&AdminMutateRequest {
            restore_principal: Some("default".to_owned()),
            ..AdminMutateRequest::default()
        })
        .send()
        .await
        .expect("restore");

    let next_ev = client
        .call(call_req("calendar.next_event", json!({ "range": "today" })))
        .await
        .expect("next event");
    assert_eq!(next_ev.payload["title"], "External Emergency Sync");

    let profile = FaultProfile {
        rules: vec![
            FaultRule {
                tools: vec!["email.send".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::UnknownWriteOutcome {
                    delay_ms: Some(10),
                    error_message: Some("connection lost after commit".to_owned()),
                },
            },
            FaultRule {
                tools: vec!["weather.forecast".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::TransientError {
                    fail_first_attempts: 1,
                    message: Some("temporary glitch".to_owned()),
                },
            },
            FaultRule {
                tools: vec!["contacts.get".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::MalformedResponse { raw_payload: None },
            },
            FaultRule {
                tools: vec!["products.search".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::PartialResponse {
                    truncate_ratio: 0.6,
                },
            },
            FaultRule {
                tools: vec!["files.read".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::StaleData { version_lag: 2 },
            },
            FaultRule {
                tools: vec!["location.resolve".to_owned()],
                probability: 1.0,
                only_attempts: None,
                kind: FaultKind::CacheInvalidationMidFlight { bump_version_by: 3 },
            },
        ],
        ..FaultProfile::default()
    };
    http.post(format!("{}/admin/faults", srv.base_url))
        .json(&profile)
        .send()
        .await
        .expect("set faults");

    let write_err = client
        .call(call_req(
            "email.send",
            json!({
                "to": "maria.silva@acme.example",
                "subject": "Status",
                "body": "Shipped",
                "idempotency_key": "uwo-1"
            }),
        ))
        .await
        .expect_err("unknown write outcome must return error");
    assert!(matches!(write_err, SpecflowError::Protocol(_)));

    let state: WorldStateSnapshot = http
        .get(format!("{}/admin/state", srv.base_url))
        .send()
        .await
        .expect("state")
        .json()
        .await
        .expect("parse state");
    assert_eq!(state.sent_emails.len(), 1);
    assert_eq!(
        state.sent_emails[0].idempotency_key.as_deref(),
        Some("uwo-1")
    );

    let audit: AuditLogResponse = http
        .get(format!("{}/admin/audit", srv.base_url))
        .send()
        .await
        .expect("audit")
        .json()
        .await
        .expect("parse audit");
    let uwo_entry = audit
        .entries
        .iter()
        .find(|e| e.tool == "email.send")
        .expect("email.send audit entry");
    assert!(uwo_entry.is_error);
    assert!(uwo_entry.write_committed);
    assert_eq!(
        uwo_entry.fault_applied.as_deref(),
        Some("unknown_write_outcome")
    );
    assert_eq!(uwo_entry.idempotency_key.as_deref(), Some("uwo-1"));
    assert!(uwo_entry.completed_mono_ns >= uwo_entry.started_mono_ns);

    assert!(
        client
            .call(call_req(
                "weather.forecast",
                json!({ "location": "Lisbon" })
            ))
            .await
            .is_err()
    );
    let ok_wx = client
        .call(call_req(
            "weather.forecast",
            json!({ "location": "Lisbon" }),
        ))
        .await
        .expect("second attempt should succeed");
    assert_eq!(ok_wx.payload["location"], "Lisbon");

    let malformed = client
        .call(call_req(
            "contacts.get",
            json!({ "contact_id": "cnt-alex-chen" }),
        ))
        .await
        .expect("malformed wire response");
    assert!(malformed.payload.is_string());

    let partial = client
        .call(call_req("products.search", json!({ "page_size": 10 })))
        .await
        .expect("partial response");
    assert_eq!(partial.payload["partial"], true);
    assert!(partial.payload["products"].as_array().unwrap().len() < 9);

    let stale = client
        .call(call_req("files.read", json!({ "file_id": "file-eng-01" })))
        .await
        .expect("stale response");
    assert_eq!(stale.payload["stale"], true);
    assert_eq!(stale.payload["source_version"], "v2");

    let before_v = mock.state_snapshot().source_version;
    let inv = client
        .call(call_req("location.resolve", json!({ "query": "Porto" })))
        .await
        .expect("mid-flight invalidation");
    assert_eq!(inv.payload["invalidated_mid_flight"], true);
    assert_eq!(mock.state_snapshot().source_version, before_v + 3);

    http.post(format!("{}/admin/reset", srv.base_url))
        .json(&AdminResetRequest {
            scenario_id: "clean-after".to_owned(),
            seed: 7,
            snapshot_name: "empty".to_owned(),
            clear_faults: true,
        })
        .send()
        .await
        .expect("reset empty");
    let clean_state: WorldStateSnapshot = http
        .get(format!("{}/admin/state", srv.base_url))
        .send()
        .await
        .expect("clean state")
        .json()
        .await
        .expect("parse clean state");
    assert!(clean_state.calendar_events.is_empty());
    assert!(clean_state.sent_emails.is_empty());
    assert!(mock.audit_log().entries.is_empty());

    drop(client);
    srv.shutdown().await;
}

#[tokio::test]
async fn tcp_fault_proxy_passthrough_reset_truncate_throttle_and_unavailable() {
    let bad_cfg = FaultProxyConfig {
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 0),
        upstream_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8080),
        mode: ProxyFaultMode::PassThrough,
    };
    assert!(matches!(
        bad_cfg.validate(),
        Err(SpecflowError::InvalidConfig(_))
    ));

    let mock = StatefulMockMcpServer::default();
    let srv = TestLabServer::spawn(&mock).await;
    let proxy = LoopbackFaultProxy::spawn(FaultProxyConfig::loopback_ephemeral(srv.addr))
        .await
        .expect("spawn proxy");
    let proxy_mcp_url = format!("http://{}/mcp", proxy.listen_addr);

    let client = connect_client(&proxy_mcp_url).await;
    let wx = client
        .call(call_req("weather.forecast", json!({ "location": "Porto" })))
        .await
        .expect("proxied weather call");
    assert_eq!(wx.payload["location"], "Porto");
    drop(client);

    proxy.set_mode(ProxyFaultMode::Reset {
        probability: 1.0,
        seed: 1,
    });
    let reset_err = reqwest::Client::builder()
        .timeout(Duration::from_secs(2))
        .build()
        .unwrap()
        .get(format!("http://{}/admin/state", proxy.listen_addr))
        .send()
        .await;
    assert!(reset_err.is_err());
    assert!(proxy.stats().connections_reset >= 1);

    proxy.set_mode(ProxyFaultMode::MidStreamTruncate {
        after_bytes: 32,
        direction: ProxyDirection::UpstreamToClient,
    });
    let mut stream = TcpStream::connect(proxy.listen_addr)
        .await
        .expect("connect for truncate");
    stream
        .write_all(b"GET /admin/state HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .expect("write request");
    let mut received = Vec::new();
    let _ = stream.read_to_end(&mut received).await;
    assert!(received.len() <= 32);
    assert!(proxy.stats().connections_truncated >= 1);

    proxy.set_mode(ProxyFaultMode::Throttle {
        bytes_per_sec: 120_000,
        chunk_bytes: 1024,
    });
    let start = Instant::now();
    let throttled = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .unwrap()
        .get(format!("http://{}/admin/state", proxy.listen_addr))
        .send()
        .await
        .expect("throttled response");
    assert_eq!(throttled.status(), reqwest::StatusCode::OK);
    let body = throttled.bytes().await.expect("throttled body");
    assert!(body.len() > 20_000);
    assert!(start.elapsed() >= Duration::from_millis(80));

    proxy.set_mode(ProxyFaultMode::PassThrough);
    proxy
        .trigger_unavailable_window(Duration::from_millis(220))
        .await
        .expect("trigger unavailable window");

    let connect_res = TcpStream::connect(proxy.listen_addr).await;
    assert!(
        connect_res.is_err(),
        "connection during unavailable window should be refused"
    );

    tokio::time::sleep(Duration::from_millis(320)).await;
    let recovered_client = connect_client(&proxy_mcp_url).await;
    let ok = recovered_client
        .call(call_req("calc.evaluate", json!({ "expression": "6 * 7" })))
        .await
        .expect("call after recovery");
    assert_eq!(ok.payload["result"], 42.0);
    assert_eq!(proxy.stats().unavailable_windows, 1);

    drop(recovered_client);
    proxy.shutdown().await.expect("proxy shutdown");
    srv.shutdown().await;
}

#[test]
fn lab_policy_and_specflow_config_files_parse_and_enforce_write_safety() {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let root = manifest_dir
        .parent()
        .and_then(|p| p.parent())
        .expect("workspace root");

    let policy_str = std::fs::read_to_string(root.join("examples/lab-policy.toml"))
        .expect("read examples/lab-policy.toml");
    let policy = PolicyEngine::from_toml_str(&policy_str).expect("parse lab-policy.toml");

    for read_tool in [
        "weather.forecast",
        "location.resolve",
        "calendar.list_events",
        "calendar.next_event",
        "email.search",
        "email.read",
        "contacts.search",
        "contacts.get",
        "files.search",
        "files.read",
        "travel.search_flights",
        "products.search",
        "calc.evaluate",
        "calc.convert_units",
    ] {
        let p = policy.policy_for(&ToolId::new(read_tool));
        assert!(p.effect.is_read_only(), "{read_tool} should be read/pure");
        assert!(p.speculate, "{read_tool} should allow speculation");
        assert!(p.cache, "{read_tool} should allow caching");
    }

    for sync_tool in [
        "calendar.list_events",
        "calendar.next_event",
        "files.search",
        "files.read",
    ] {
        assert!(
            policy.policy_for(&ToolId::new(sync_tool)).sync,
            "{sync_tool} should have sync=true"
        );
    }

    for write_tool in ["email.send", "calendar.create_event"] {
        let p = policy.policy_for(&ToolId::new(write_tool));
        assert_eq!(p.effect, EffectClass::Write);
        assert!(!p.speculate);
        assert!(p.prepare_locally);
        assert!(p.commit_requires_authorization);
        assert!(!p.cache);
        assert!(!p.context_injection);
    }

    let cfg_str = std::fs::read_to_string(root.join("examples/lab-specflow.toml"))
        .expect("read examples/lab-specflow.toml");
    let cfg = SpecflowConfig::from_toml_str(&cfg_str).expect("parse lab-specflow.toml");
    assert!(cfg.memory.sync_enabled);
    assert_eq!(
        cfg.speculation.policy_file,
        PathBuf::from("lab-policy.toml")
    );
}

const CONTACT_READS: &str = r#"
[tools."contacts.search"]
effect = "read"
speculate = true
cache = true
max_ttl_ms = 30000
requires = ["contacts.read"]

[tools."contacts.get"]
effect = "read"
speculate = true
cache = true
max_ttl_ms = 30000
requires = ["contacts.detail"]
"#;

const CONTACT_DEPENDENCY: &str = r#"
[tools."contacts.search".dependent_read]
tool = "contacts.get"
collection_pointer = "/matches"
value_pointer = "/contact_id"
argument = "contact_id"
"#;

#[derive(Clone, Copy)]
enum ReplayChange {
    None,
    Correction,
    Invalidation,
}

struct ContactReplay {
    mock: StatefulMockMcpServer,
    server: TestLabServer,
    client: Arc<McpUpstreamClient>,
    clock: Arc<SystemClock>,
    catalog: Vec<ToolSpec>,
}

impl ContactReplay {
    async fn start() -> Self {
        Self::start_with_latency(LatencyProfile::Fixed { ms: 40 }).await
    }

    async fn start_with_latency(default_latency: LatencyProfile) -> Self {
        let mock = StatefulMockMcpServer::new(
            "dependent-read-replay",
            42,
            FaultProfile {
                default_latency,
                ..Default::default()
            },
        );
        let server = TestLabServer::spawn(&mock).await;
        let clock = Arc::new(SystemClock::new());
        let client = Arc::new(
            McpUpstreamClient::connect_http(
                UpstreamId::new("lab"),
                HttpUpstreamConfig::new(server.mcp_url.clone()),
                false,
                clock.clone(),
            )
            .await
            .unwrap(),
        );
        let catalog = client.list_tools().await.unwrap();
        Self {
            mock,
            server,
            client,
            clock,
            catalog,
        }
    }

    async fn run(
        &self,
        depth: usize,
        query: &str,
        lead_ms: u64,
        child_scope: bool,
        demand_child: bool,
        change: ReplayChange,
    ) -> Value {
        let policy_source = if depth == 2 {
            format!("{CONTACT_READS}{CONTACT_DEPENDENCY}")
        } else {
            CONTACT_READS.to_owned()
        };
        let policy = Arc::new(PolicyEngine::from_toml_str(&policy_source).unwrap());
        let mut config = SpecflowConfig::default();
        config.engine.mode = if depth == 0 {
            OperationMode::Observe
        } else {
            OperationMode::Transparent
        };
        config.speculation.transparent_beam = true;
        config.prediction.backend = "schema_only".to_owned();
        config.prediction.max_candidates = 1;
        config.prediction.min_joint_confidence = 0.45;
        config.prediction.argument_candidates = BTreeMap::from([(
            "contacts.search".to_owned(),
            BTreeMap::from([(
                "query".to_owned(),
                vec![
                    json!("Maria Silva"),
                    json!("Elena Costa"),
                    json!("Alex"),
                    json!("Clara Jensen"),
                ],
            )]),
        )]);
        config.telemetry.trace_level = TraceLevel::Detailed;
        let predictor =
            MicroPredictor::new(config.prediction.clone(), None).with_policy(policy.clone());
        let engine = SpecflowEngine::new(
            config,
            policy,
            Box::new(predictor),
            self.client.clone(),
            Arc::new(InMemoryWriteLedger::new()),
            None,
            self.clock.clone(),
        )
        .unwrap();
        engine.register_tools(self.catalog.clone());
        let turn = TurnRef {
            session: SessionId::new("replay"),
            turn: 1,
            revision: 1,
        };
        let mut auth = test_auth();
        if child_scope {
            auth.scopes.insert("contacts.detail".to_owned());
        }
        let delta = |turn, text: String| {
            Event::TranscriptDelta(TranscriptDelta {
                turn,
                stable_prefix_bytes: text.len(),
                text,
                is_final: false,
                audio_end_sample: 0,
                observed_at: self.clock.now_mono(),
            })
        };
        engine
            .process_event(
                delta(
                    TurnRef {
                        session: SessionId::new("warmup"),
                        ..turn.clone()
                    },
                    "hello".to_owned(),
                ),
                Some(auth.clone()),
            )
            .await;
        assert_eq!(engine.stats_snapshot().speculative_dispatches, 0);
        let reads_before = self.mock.audit_log().entries.len();
        let start = Instant::now();
        engine
            .process_event(
                delta(turn.clone(), format!("contacts search for {query}")),
                Some(auth.clone()),
            )
            .await;
        let ingest_us = start.elapsed().as_micros();
        match change {
            ReplayChange::None => {}
            ReplayChange::Correction => {
                let mut next = turn.clone();
                next.revision += 1;
                engine
                    .process_event(delta(next, "never mind".to_owned()), Some(auth.clone()))
                    .await;
            }
            ReplayChange::Invalidation => {
                engine
                    .process_event(
                        Event::ResourceChanged(ResourceChanged {
                            upstream: UpstreamId::new("lab"),
                            source_id: "contacts".to_owned(),
                            source_version: SourceVersion::new("invalidate"),
                            observed_at: self.clock.now_mono(),
                        }),
                        None,
                    )
                    .await;
            }
        }
        tokio::time::sleep(Duration::from_millis(lead_ms)).await;
        let demand_mono = self.clock.now_mono();
        let demand = Instant::now();
        let mut req = call_req("contacts.search", json!({ "query": query }));
        req.auth = auth.clone();
        req.turn = Some(turn.clone());
        let parent = engine.call(req).await.unwrap();
        let parent_us = demand.elapsed().as_micros();
        assert!(!parent.is_error);
        let matches = parent.payload["matches"].as_array().unwrap();
        let mut child_origin = None;
        let mut child_us = None;
        let mut child_demand = None;
        if let [contact] = matches.as_slice()
            && child_scope
            && demand_child
        {
            let mut req = call_req(
                "contacts.get",
                json!({ "contact_id": contact["contact_id"] }),
            );
            req.auth = auth;
            req.turn = Some(turn);
            child_demand = Some(self.clock.now_mono());
            let started = Instant::now();
            let result = engine.call(req).await.unwrap();
            child_us = Some(started.elapsed().as_micros());
            assert!(!result.is_error);
            assert_eq!(result.payload["contact_id"], contact["contact_id"]);
            child_origin = Some(result.origin);
        }
        let foreground_us = demand.elapsed().as_micros();
        tokio::time::timeout(Duration::from_secs(2), async {
            while engine.stats_snapshot().inflight_requests > 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        let batch = engine.event_trace().unwrap().read(0, 64);
        assert!(batch.events.len() < 64);
        assert_eq!(batch.producer_dropped, 0);
        let mut parent_lead_ms = None;
        let mut child_lead_ms = None;
        let mut exact_at_one = false;
        let operation = batch.events.iter().find_map(|event| match event.event {
            TraceKind::AgentCallStarted { operation, .. } => Some(operation),
            _ => None,
        });
        for event in batch.events {
            match event.event {
                TraceKind::Hypothesis {
                    operation: predicted,
                    ready,
                    ..
                } => {
                    exact_at_one |= ready && Some(predicted) == operation;
                }
                TraceKind::Dispatch {
                    predecessor: None,
                    operation: predicted,
                    ..
                } if Some(predicted) == operation => {
                    parent_lead_ms = Some(demand_mono.saturating_sub_ms(event.mono_ns));
                }
                TraceKind::Dispatch {
                    predecessor: Some(_),
                    ..
                } => {
                    child_lead_ms =
                        child_demand.map(|demand| demand.saturating_sub_ms(event.mono_ns));
                }
                _ => {}
            }
        }
        let audit = self.mock.audit_log();
        let completed = &audit.entries[reads_before..];
        assert!(
            completed
                .iter()
                .all(|entry| !entry.is_error && !entry.write_committed)
        );
        json!({
            "depth": depth,
            "query": query,
            "lead_ms": lead_ms,
            "matches": matches.len(),
            "expect_child": matches.len() == 1 && child_scope && demand_child,
            "request_child_if_singleton": demand_child,
            "exact_at_one": exact_at_one,
            "speculative_dispatches": engine.stats_snapshot().speculative_dispatches,
            "upstream_completed": completed.len(),
            "configured_wait_ms": completed.iter().map(|entry| entry.latency_ms).collect::<Vec<_>>(),
            "upstream_wall_us": completed.iter().map(|entry|
                (entry.completed_mono_ns - entry.started_mono_ns) / 1000).collect::<Vec<_>>(),
            "parent_origin": parent.origin,
            "child_origin": child_origin,
            "parent_dispatch_lead_ms": parent_lead_ms,
            "child_dispatch_lead_ms": child_lead_ms,
            "parent_foreground_us": parent_us,
            "child_foreground_us": child_us,
            "foreground_us": foreground_us,
            "ingest_us": ingest_us,
        })
    }

    async fn shutdown(self) {
        drop(self.client);
        self.server.shutdown().await;
    }
}

#[tokio::test]
async fn dependent_reads_reuse_singletons_and_abstain_on_unsafe_edges() {
    let replay = ContactReplay::start().await;
    let singleton = replay
        .run(2, "Maria Silva", 150, true, true, ReplayChange::None)
        .await;
    assert_eq!(singleton["speculative_dispatches"], 2, "{singleton}");
    assert_eq!(
        singleton["child_origin"],
        json!(ToolCallOrigin::CacheHit),
        "{singleton}"
    );
    assert_eq!(singleton["upstream_completed"], 2);
    for (query, expected, scope, change) in [
        ("Alex", 3, true, ReplayChange::None),
        ("Clara Jensen", 0, true, ReplayChange::None),
        ("Maria Silva", 1, false, ReplayChange::None),
        ("Maria Silva", 1, true, ReplayChange::Correction),
        ("Maria Silva", 1, true, ReplayChange::Invalidation),
    ] {
        let row = replay.run(2, query, 150, scope, true, change).await;
        assert_eq!(row["matches"], expected, "{row}");
        assert_eq!(row["speculative_dispatches"], 1, "{row}");
        if !matches!(change, ReplayChange::None) {
            assert_eq!(
                row["child_origin"],
                json!(ToolCallOrigin::Upstream),
                "{row}"
            );
        }
    }
    replay.shutdown().await;
}

#[tokio::test]
#[ignore = "release-mode dependent read experiment"]
async fn dependent_read_replay() {
    let replay = ContactReplay::start().await;
    replay
        .run(0, "Maria Silva", 100, true, true, ReplayChange::None)
        .await;
    for round in 0..5 {
        for lead in [25, 100] {
            for query in ["Maria Silva", "Elena Costa", "Alex", "Clara Jensen"] {
                for variant in 0..3 {
                    let depth = (variant + round) % 3;
                    let mut row = replay
                        .run(depth, query, lead, true, true, ReplayChange::None)
                        .await;
                    row["round"] = json!(round);
                    println!("REPLAY {row}");
                }
            }
        }
        for variant in 0..3 {
            let depth = (variant + round) % 3;
            let mut row = replay
                .run(depth, "Maria Silva", 100, true, false, ReplayChange::None)
                .await;
            row["round"] = json!(round);
            println!("REPLAY {row}");
        }
    }
    replay.shutdown().await;
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(hwm) = status.lines().find(|line| line.starts_with("VmHWM:"))
    {
        println!("REPLAY_RSS {hwm}");
    }
}

#[path = "mock_lab_integration/continuous.rs"]
mod continuous;
