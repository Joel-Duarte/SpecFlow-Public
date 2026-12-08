use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ListResourcesResult,
    ListToolsResult, PaginatedRequestParams, ReadResourceRequestParams, ReadResourceResponse,
    ReadResourceResult, Resource, ResourceContents, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MockToolConfig {
    pub base_latency_ms: u64,
    pub jitter_ms: u64,
    pub error_rate: f64,
    pub timeout_rate: f64,
}

impl Default for MockToolConfig {
    fn default() -> Self {
        Self {
            base_latency_ms: 0,
            jitter_ms: 0,
            error_rate: 0.0,
            timeout_rate: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MockServerConfig {
    pub seed: u64,
    pub timeout_delay_ms: u64,
    pub tools: BTreeMap<String, MockToolConfig>,
}

impl Default for MockServerConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            timeout_delay_ms: 5_000,
            tools: BTreeMap::new(),
        }
    }
}

impl MockServerConfig {
    pub fn with_uniform_latency(base_latency_ms: u64) -> Self {
        let mut tools = BTreeMap::new();
        for name in ["calendar.next_event", "weather.forecast", "email.send"] {
            tools.insert(
                name.to_owned(),
                MockToolConfig {
                    base_latency_ms,
                    ..MockToolConfig::default()
                },
            );
        }
        Self {
            tools,
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommittedEmail {
    pub sequence: u64,
    pub to: String,
    pub subject: String,
    pub body: String,
    pub idempotency_key: Option<String>,
}

struct MockServerState {
    config: MockServerConfig,
    call_counts: Mutex<BTreeMap<String, u64>>,
    committed_emails: Arc<Mutex<Vec<CommittedEmail>>>,
    rng_state: Mutex<u64>,
    resource_version: AtomicU64,
}

impl MockServerState {
    fn next_u64(&self) -> u64 {
        let mut state = self.rng_state.lock().expect("mock rng lock poisoned");
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    fn increment_call(&self, tool: &str) -> u64 {
        let mut counts = self.call_counts.lock().expect("call_counts lock poisoned");
        let entry = counts.entry(tool.to_owned()).or_insert(0);
        *entry += 1;
        *entry
    }
}

#[derive(Clone)]
pub struct MockMcpServer {
    state: Arc<MockServerState>,
}

impl MockMcpServer {
    pub fn new(config: MockServerConfig) -> Self {
        let seed = if config.seed == 0 { 1 } else { config.seed };
        Self {
            state: Arc::new(MockServerState {
                config,
                call_counts: Mutex::new(BTreeMap::new()),
                committed_emails: Arc::new(Mutex::new(Vec::new())),
                rng_state: Mutex::new(seed),
                resource_version: AtomicU64::new(1),
            }),
        }
    }

    pub fn call_count(&self, tool: &str) -> u64 {
        self.state
            .call_counts
            .lock()
            .expect("call_counts lock poisoned")
            .get(tool)
            .copied()
            .unwrap_or(0)
    }

    pub fn total_calls(&self) -> u64 {
        self.state
            .call_counts
            .lock()
            .expect("call_counts lock poisoned")
            .values()
            .sum()
    }

    pub fn committed_emails_handle(&self) -> Arc<Mutex<Vec<CommittedEmail>>> {
        Arc::clone(&self.state.committed_emails)
    }

    pub fn committed_emails(&self) -> Vec<CommittedEmail> {
        self.state
            .committed_emails
            .lock()
            .expect("committed_emails lock poisoned")
            .clone()
    }

    pub fn bump_resource_version(&self) -> u64 {
        self.state.resource_version.fetch_add(1, Ordering::AcqRel) + 1
    }

    fn tool_definitions() -> Vec<Tool> {
        vec![
            Tool::new(
                "calendar.next_event",
                "Return the next scheduled calendar event.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "date": { "type": "string", "description": "Optional ISO date (YYYY-MM-DD)" },
                        "range": { "type": "string", "description": "Optional range such as today, tomorrow, week" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "weather.forecast",
                "Return the weather forecast for a location.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "location": { "type": "string", "description": "City or region name" },
                        "date": { "type": "string", "description": "Optional ISO date (YYYY-MM-DD)" }
                    },
                    "required": ["location"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "email.send",
                "Send an email message to a recipient.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string", "description": "Recipient email address" },
                        "subject": { "type": "string", "description": "Email subject line" },
                        "body": { "type": "string", "description": "Email body text" },
                        "idempotency_key": { "type": "string", "description": "Optional idempotency key" }
                    },
                    "required": ["to", "subject", "body"],
                    "additionalProperties": false
                })),
            ),
        ]
    }

    async fn apply_fault_and_latency(&self, tool: &str) -> Result<(), McpError> {
        let cfg = self
            .state
            .config
            .tools
            .get(tool)
            .cloned()
            .unwrap_or_default();

        if cfg.timeout_rate > 0.0 && self.state.next_unit_f64() < cfg.timeout_rate {
            tokio::time::sleep(Duration::from_millis(self.state.config.timeout_delay_ms)).await;
            return Err(McpError::internal_error(
                format!("simulated timeout for tool '{tool}'"),
                None,
            ));
        }

        let jitter = if cfg.jitter_ms > 0 {
            self.state.next_u64() % (cfg.jitter_ms + 1)
        } else {
            0
        };
        let delay = cfg.base_latency_ms.saturating_add(jitter);
        if delay > 0 {
            tokio::time::sleep(Duration::from_millis(delay)).await;
        }

        if cfg.error_rate > 0.0 && self.state.next_unit_f64() < cfg.error_rate {
            return Err(McpError::internal_error(
                format!("simulated upstream failure for tool '{tool}'"),
                None,
            ));
        }
        Ok(())
    }
}

impl Default for MockMcpServer {
    fn default() -> Self {
        Self::new(MockServerConfig::default())
    }
}

fn json_object_schema(value: Value) -> Arc<Map<String, Value>> {
    match value {
        Value::Object(map) => Arc::new(map),
        _ => Arc::new(Map::new()),
    }
}

fn deterministic_weather(location: &str, date: &str) -> Value {
    let lower = location.to_lowercase();
    let (temp_c, condition, rain_pct) = match lower.as_str() {
        "porto" => (17, "partly_cloudy", 25),
        "lisbon" | "lisboa" => (22, "sunny", 5),
        "london" => (13, "light_rain", 70),
        "new york" => (19, "clear", 10),
        "madrid" => (24, "sunny", 5),
        "sao paulo" | "são paulo" => (25, "scattered_showers", 45),
        _ => {
            let hash = lower
                .bytes()
                .fold(0u64, |acc, b| acc.wrapping_add(u64::from(b)));
            let temp = 12 + (hash % 18) as i64;
            (temp, "clear", 15)
        }
    };
    json!({
        "location": location,
        "date": date,
        "temperature_c": temp_c,
        "condition": condition,
        "precipitation_chance_pct": rain_pct,
        "units": "metric"
    })
}

impl ServerHandler for MockMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListToolsResult, McpError> {
        Ok(ListToolsResult::with_all_items(Self::tool_definitions()))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<CallToolResponse, McpError> {
        let tool = request.name.as_ref();
        let seq = self.state.increment_call(tool);
        self.apply_fault_and_latency(tool).await?;

        let args = request.arguments.unwrap_or_default();
        let result = match tool {
            "calendar.next_event" => {
                let date = args
                    .get("date")
                    .and_then(Value::as_str)
                    .unwrap_or("2026-05-12");
                let range = args.get("range").and_then(Value::as_str).unwrap_or("today");
                CallToolResult::structured(json!({
                    "event_id": format!("evt-{date}-01"),
                    "title": "Architecture Review",
                    "start_time": format!("{date}T15:00:00+01:00"),
                    "end_time": format!("{date}T15:45:00+01:00"),
                    "timezone": "Europe/Lisbon",
                    "range": range,
                    "location": "Room 4B"
                }))
            }
            "weather.forecast" => {
                let Some(location) = args.get("location").and_then(Value::as_str) else {
                    return Err(McpError::invalid_params(
                        "missing required string argument 'location'",
                        None,
                    ));
                };
                if location.trim().is_empty() {
                    return Ok(CallToolResult::structured_error(json!({
                        "error": "location must not be empty"
                    }))
                    .into());
                }
                let date = args
                    .get("date")
                    .and_then(Value::as_str)
                    .unwrap_or("2026-05-12");
                CallToolResult::structured(deterministic_weather(location, date))
            }
            "email.send" => {
                let Some(to) = args.get("to").and_then(Value::as_str) else {
                    return Err(McpError::invalid_params(
                        "missing required string argument 'to'",
                        None,
                    ));
                };
                let Some(subject) = args.get("subject").and_then(Value::as_str) else {
                    return Err(McpError::invalid_params(
                        "missing required string argument 'subject'",
                        None,
                    ));
                };
                let Some(body) = args.get("body").and_then(Value::as_str) else {
                    return Err(McpError::invalid_params(
                        "missing required string argument 'body'",
                        None,
                    ));
                };
                let idempotency_key = args
                    .get("idempotency_key")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);

                let record = CommittedEmail {
                    sequence: seq,
                    to: to.to_owned(),
                    subject: subject.to_owned(),
                    body: body.to_owned(),
                    idempotency_key: idempotency_key.clone(),
                };
                self.state
                    .committed_emails
                    .lock()
                    .expect("committed_emails lock poisoned")
                    .push(record);

                CallToolResult::structured(json!({
                    "status": "sent",
                    "message_id": format!("msg-{seq:06}"),
                    "to": to,
                    "subject": subject,
                    "idempotency_key": idempotency_key
                }))
            }
            unknown => {
                return Err(McpError::invalid_params(
                    format!("unknown tool '{unknown}'"),
                    None,
                ));
            }
        };

        Ok(result.into())
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let mut resource = Resource::new("calendar://events/upcoming", "Upcoming Calendar Events");
        resource.mime_type = Some("application/json".to_owned());
        resource.description =
            Some("Deterministic upcoming calendar events for local sync".to_owned());
        Ok(ListResourcesResult::with_all_items(vec![resource]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        if request.uri != "calendar://events/upcoming" {
            return Err(McpError::resource_not_found(
                format!("unknown resource '{}'", request.uri),
                None,
            ));
        }
        let version = self.state.resource_version.load(Ordering::Acquire);
        let payload = json!({
            "source_version": format!("v{version}"),
            "timezone": "Europe/Lisbon",
            "events": [
                {
                    "event_id": "evt-2026-05-12-01",
                    "title": "Architecture Review",
                    "start_time": "2026-05-12T15:00:00+01:00",
                    "end_time": "2026-05-12T15:45:00+01:00",
                    "location": "Room 4B"
                },
                {
                    "event_id": "evt-2026-05-13-01",
                    "title": "Product Sync",
                    "start_time": "2026-05-13T10:30:00+01:00",
                    "end_time": "2026-05-13T11:00:00+01:00",
                    "location": "Video Call"
                }
            ]
        });
        let mut content = ResourceContents::text(payload.to_string(), request.uri);
        if let ResourceContents::TextResourceContents { mime_type, .. } = &mut content {
            *mime_type = Some("application/json".to_owned());
        }
        Ok(ReadResourceResult::new(vec![content]).into())
    }
}

#[allow(dead_code)]
fn _assert_content_block_accessible(_: ContentBlock) {}
