use std::collections::{BTreeMap, BTreeSet};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;
use std::time::Instant;

use serde_json::json;
use specflow_core::clock::SystemClock;
use specflow_core::error::SpecflowError;
use specflow_core::traits::ToolExecutor;
use specflow_core::types::{
    AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, TenantId, ToolCallOrigin,
    ToolCallRequest, ToolId, UpstreamId,
};
use specflow_mcp::{
    HttpBindConfig, HttpUpstreamConfig, McpUpstreamClient, MockMcpServer, MockServerConfig,
    MockToolConfig, SessionIdentityMapper, SpecflowMcpServer, StaticIdentityMapper,
    UpstreamGatewayAdapter, spawn_http_server,
};

fn test_auth() -> AuthContext {
    AuthContext {
        tenant: TenantId::new("tenant-test"),
        principal: PrincipalId::new("user-test"),
        scopes: BTreeSet::from(["calendar.read".to_owned(), "weather.read".to_owned()]),
        policy_epoch: PolicyEpoch(1),
        locale: "en-US".to_owned(),
        timezone: "Europe/Lisbon".to_owned(),
    }
}

fn call_req(tool: &str, args: serde_json::Value) -> ToolCallRequest {
    ToolCallRequest {
        turn: None,
        auth: test_auth(),
        tool: ToolId::new(tool),
        args: CanonicalArgs::from_value(&args).expect("valid args"),
        idempotency_key: None,
        deadline: None,
        speculative: false,
    }
}

#[tokio::test]
async fn duplex_stdio_roundtrip_tools_errors_and_resources() {
    let mock = MockMcpServer::default();
    let (client_io, server_io) = tokio::io::duplex(64 * 1024);

    let mock_clone = mock.clone();
    let server_task = tokio::spawn(async move {
        let running = rmcp::serve_server(mock_clone, server_io)
            .await
            .expect("mock server start");
        let _ = running.waiting().await;
    });

    let client = McpUpstreamClient::connect_transport(
        UpstreamId::new("mock"),
        client_io,
        true,
        Arc::new(SystemClock::new()),
    )
    .await
    .expect("client connect");

    let tools = client.list_tools().await.expect("list_tools");
    let ids: BTreeSet<String> = tools.iter().map(|t| t.id.0.clone()).collect();
    assert!(ids.contains("mock.calendar.next_event"));
    assert!(ids.contains("mock.weather.forecast"));
    assert!(ids.contains("mock.email.send"));
    assert!(
        tools
            .iter()
            .all(|t| t.schema.version.as_str().starts_with("sha256:"))
    );

    let cal = client
        .call(call_req(
            "mock.calendar.next_event",
            json!({ "date": "2026-05-12" }),
        ))
        .await
        .expect("calendar call");
    assert!(!cal.is_error);
    assert_eq!(cal.origin, ToolCallOrigin::Upstream);
    assert_eq!(cal.payload["title"], "Architecture Review");
    assert_eq!(cal.payload["timezone"], "Europe/Lisbon");

    let weather = client
        .call(call_req(
            "mock.weather.forecast",
            json!({ "location": "Porto" }),
        ))
        .await
        .expect("weather call");
    assert!(!weather.is_error);
    assert_eq!(weather.payload["temperature_c"], 17);
    assert_eq!(weather.payload["condition"], "partly_cloudy");

    let empty_loc = client
        .call(call_req("mock.weather.forecast", json!({ "location": "" })))
        .await
        .expect("structured error response");
    assert!(empty_loc.is_error);
    assert_eq!(empty_loc.payload["error"], "location must not be empty");

    let missing_loc = client
        .call(call_req("mock.weather.forecast", json!({})))
        .await
        .expect_err("missing location should return protocol error");
    assert!(matches!(missing_loc, SpecflowError::Protocol(_)));

    assert!(mock.committed_emails().is_empty());
    let email = client
        .call(call_req(
            "mock.email.send",
            json!({
                "to": "alex@example.com",
                "subject": "Hello",
                "body": "Test body",
                "idempotency_key": "idem-1"
            }),
        ))
        .await
        .expect("email call");
    assert!(!email.is_error);
    assert_eq!(email.payload["status"], "sent");
    let ledger = mock.committed_emails();
    assert_eq!(ledger.len(), 1);
    assert_eq!(ledger[0].to, "alex@example.com");
    assert_eq!(ledger[0].idempotency_key.as_deref(), Some("idem-1"));

    let resources = client.list_resources().await.expect("list_resources");
    assert_eq!(resources.len(), 1);
    assert_eq!(resources[0].uri, "calendar://events/upcoming");

    let contents = client
        .read_resource("calendar://events/upcoming")
        .await
        .expect("read_resource");
    assert_eq!(contents.len(), 1);
    let parsed: serde_json::Value =
        serde_json::from_str(contents[0].text.as_deref().expect("text")).expect("json");
    assert_eq!(parsed["source_version"], "v1");

    drop(client);
    server_task.abort();
}

#[tokio::test]
async fn loopback_streamable_http_gateway_roundtrip() {
    let mock = MockMcpServer::default();
    let upstream_http = spawn_http_server(mock.clone(), HttpBindConfig::loopback_ephemeral())
        .await
        .expect("spawn upstream mock http");

    let upstream_client = Arc::new(
        McpUpstreamClient::connect_http(
            UpstreamId::new("upstream"),
            HttpUpstreamConfig::new(upstream_http.endpoint_url.clone()),
            false,
            Arc::new(SystemClock::new()),
        )
        .await
        .expect("connect upstream http"),
    );

    let gateway_server = SpecflowMcpServer::new(
        Arc::new(UpstreamGatewayAdapter::new(Arc::clone(&upstream_client))),
        Arc::new(StaticIdentityMapper::new(test_auth()).expect("valid static identity")),
        true,
    );

    let mut gateway_cfg = HttpBindConfig::loopback_ephemeral();
    gateway_cfg.bearer_token = Some("secret-token-123".to_owned());
    let gateway_http = spawn_http_server(gateway_server, gateway_cfg)
        .await
        .expect("spawn gateway http");

    let mut downstream_cfg = HttpUpstreamConfig::new(gateway_http.endpoint_url.clone());
    downstream_cfg.bearer_token = Some("secret-token-123".to_owned());
    let downstream_client = McpUpstreamClient::connect_http(
        UpstreamId::new("gw"),
        downstream_cfg,
        false,
        Arc::new(SystemClock::new()),
    )
    .await
    .expect("connect downstream http with bearer token");

    let tools = downstream_client
        .list_tools()
        .await
        .expect("gateway list_tools");
    assert_eq!(tools.len(), 3);

    let resp = downstream_client
        .call(call_req(
            "weather.forecast",
            json!({ "location": "Lisbon" }),
        ))
        .await
        .expect("gateway weather call");
    assert!(!resp.is_error);
    assert_eq!(resp.payload["temperature_c"], 22);
    assert_eq!(mock.call_count("weather.forecast"), 1);

    let res = downstream_client
        .read_resource("calendar://events/upcoming")
        .await
        .expect("gateway read_resource");
    assert_eq!(res.len(), 1);

    let unauth = reqwest::Client::new()
        .post(&gateway_http.endpoint_url)
        .json(&json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }))
        .send()
        .await
        .expect("unauth request");
    assert_eq!(unauth.status(), reqwest::StatusCode::UNAUTHORIZED);

    drop(downstream_client);
    drop(upstream_client);
    let _ = gateway_http.shutdown().await;
    let _ = upstream_http.shutdown().await;
}

#[tokio::test]
async fn fail_closed_identity_and_non_loopback_validation() {
    let non_loopback = HttpBindConfig {
        bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::UNSPECIFIED), 8787),
        endpoint_path: "/mcp".to_owned(),
        bearer_token: None,
    };
    assert!(matches!(
        non_loopback.validate(),
        Err(SpecflowError::InvalidConfig(_))
    ));

    let non_loopback_with_token = HttpBindConfig {
        bearer_token: Some("tok-123".to_owned()),
        ..non_loopback
    };
    assert!(matches!(
        non_loopback_with_token.validate(),
        Err(SpecflowError::InvalidConfig(_))
    ));
    assert!(HttpBindConfig::loopback_ephemeral().validate().is_ok());

    let mock = MockMcpServer::default();
    let (up_c, up_s) = tokio::io::duplex(64 * 1024);
    let mock_clone = mock.clone();
    let up_task = tokio::spawn(async move {
        let running = rmcp::serve_server(mock_clone, up_s)
            .await
            .expect("mock start");
        let _ = running.waiting().await;
    });

    let upstream_client = Arc::new(
        McpUpstreamClient::connect_transport(
            UpstreamId::new("up"),
            up_c,
            false,
            Arc::new(SystemClock::new()),
        )
        .await
        .expect("up connect"),
    );

    let gateway = SpecflowMcpServer::new(
        Arc::new(UpstreamGatewayAdapter::new(upstream_client)),
        Arc::new(SessionIdentityMapper::default()),
        false,
    );

    let (gw_c, gw_s) = tokio::io::duplex(64 * 1024);
    let gw_task = tokio::spawn(async move {
        let running = rmcp::serve_server(gateway, gw_s).await.expect("gw start");
        let _ = running.waiting().await;
    });

    let client = McpUpstreamClient::connect_transport(
        UpstreamId::new("gw"),
        gw_c,
        false,
        Arc::new(SystemClock::new()),
    )
    .await
    .expect("gw connect");

    let err = client
        .call(call_req("weather.forecast", json!({ "location": "Porto" })))
        .await
        .expect_err("unmapped identity must fail closed");
    assert!(matches!(err, SpecflowError::Protocol(_)));
    assert_eq!(mock.call_count("weather.forecast"), 0);

    drop(client);
    gw_task.abort();
    up_task.abort();
}

#[tokio::test]
async fn mock_server_latency_and_error_injection() {
    let mut tools = BTreeMap::new();
    tools.insert(
        "weather.forecast".to_owned(),
        MockToolConfig {
            base_latency_ms: 25,
            jitter_ms: 0,
            error_rate: 1.0,
            timeout_rate: 0.0,
        },
    );
    let mock = MockMcpServer::new(MockServerConfig {
        seed: 7,
        timeout_delay_ms: 500,
        tools,
    });

    let (c, s) = tokio::io::duplex(64 * 1024);
    let mock_clone = mock.clone();
    let task = tokio::spawn(async move {
        let running = rmcp::serve_server(mock_clone, s).await.expect("mock start");
        let _ = running.waiting().await;
    });

    let client = McpUpstreamClient::connect_transport(
        UpstreamId::new("mock"),
        c,
        false,
        Arc::new(SystemClock::new()),
    )
    .await
    .expect("connect");

    let start = Instant::now();
    let err = client
        .call(call_req("weather.forecast", json!({ "location": "Porto" })))
        .await
        .expect_err("error_rate=1.0 should fail");
    assert!(matches!(err, SpecflowError::Protocol(_)));
    assert!(start.elapsed().as_millis() >= 20);
    assert_eq!(mock.call_count("weather.forecast"), 1);

    drop(client);
    task.abort();
}
