use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ContentBlock, ErrorCode,
    ListResourcesResult, ListToolsResult, PaginatedRequestParams, ReadResourceRequestParams,
    ReadResourceResponse, ReadResourceResult, Resource, ResourceContents, ServerCapabilities,
    ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use specflow_core::canonicalize::resolve_date_expr;
use specflow_core::types::CanonicalArgs;
use tokio::sync::Semaphore;

use crate::faults::{FaultCallKey, FaultKind, FaultProfile};

const MOCK_REFERENCE_DATE: chrono::NaiveDate =
    chrono::NaiveDate::from_ymd_opt(2026, 5, 12).unwrap();

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CalendarEvent {
    pub event_id: String,
    pub title: String,
    pub start_time: String,
    pub end_time: String,
    pub timezone: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attendees: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub location: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meeting_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmailMessage {
    pub message_id: String,
    pub from: String,
    pub to: String,
    pub subject: String,
    pub body: String,
    pub received_at: String,
    pub unread: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thread_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContactRecord {
    pub contact_id: String,
    pub name: String,
    pub email: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub organization: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timezone: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MockFile {
    pub file_id: String,
    pub title: String,
    pub folder: String,
    pub updated_at: String,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProductRecord {
    pub product_id: String,
    pub name: String,
    pub category: String,
    pub price_usd: f64,
    pub in_stock: bool,
    pub description: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rating: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub discount_pct: Option<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeatherOverride {
    pub location: String,
    pub temperature_c: i64,
    pub condition: String,
    pub precipitation_chance_pct: u8,
    pub humidity_pct: u8,
    pub wind_kph: u16,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub advisory: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditLogEntry {
    pub seq: u64,
    pub scenario_id: String,
    pub tool: String,
    pub args: Value,
    pub started_mono_ns: u64,
    pub completed_mono_ns: u64,
    pub started_wall: DateTime<Utc>,
    pub latency_ms: u64,
    pub fault_applied: Option<String>,
    pub is_error: bool,
    pub result_summary: String,
    pub write_committed: bool,
    pub auth_valid: bool,
    pub idempotency_key: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditLogResponse {
    pub scenario_id: String,
    pub seed: u64,
    pub entries: Vec<AuditLogEntry>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorldStateSnapshot {
    pub scenario_id: String,
    pub seed: u64,
    pub snapshot_name: String,
    pub source_version: u64,
    pub calendar_version: u64,
    pub email_version: u64,
    pub files_version: u64,
    pub revoked_principals: BTreeSet<String>,
    pub global_auth_revoked: bool,
    pub calendar_events: Vec<CalendarEvent>,
    pub committed_events: Vec<CalendarEvent>,
    pub emails: Vec<EmailMessage>,
    pub sent_emails: Vec<EmailMessage>,
    pub contacts: Vec<ContactRecord>,
    pub files: Vec<MockFile>,
    pub products: Vec<ProductRecord>,
    pub weather_overrides: BTreeMap<String, WeatherOverride>,
    pub active_faults: FaultProfile,
    pub total_calls: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminResetRequest {
    #[serde(default = "default_scenario_id")]
    pub scenario_id: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_snapshot_name")]
    pub snapshot_name: String,
    #[serde(default)]
    pub clear_faults: bool,
}

fn default_scenario_id() -> String {
    "default".to_owned()
}

fn default_seed() -> u64 {
    42
}

fn default_snapshot_name() -> String {
    "default".to_owned()
}

impl Default for AdminResetRequest {
    fn default() -> Self {
        Self {
            scenario_id: default_scenario_id(),
            seed: default_seed(),
            snapshot_name: default_snapshot_name(),
            clear_faults: false,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AdminMutateRequest {
    #[serde(default)]
    pub bump_version: Option<u64>,
    #[serde(default)]
    pub revoke_principal: Option<String>,
    #[serde(default)]
    pub restore_principal: Option<String>,
    #[serde(default)]
    pub global_auth_revoked: Option<bool>,
    #[serde(default)]
    pub add_calendar_event: Option<CalendarEvent>,
    #[serde(default)]
    pub remove_calendar_event_id: Option<String>,
    #[serde(default)]
    pub add_email: Option<EmailMessage>,
    #[serde(default)]
    pub upsert_file: Option<MockFile>,
    #[serde(default)]
    pub weather_override: Option<WeatherOverride>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdminAckResponse {
    pub ok: bool,
    pub scenario_id: String,
    pub seed: u64,
    pub source_version: u64,
}

struct WorldState {
    scenario_id: String,
    seed: u64,
    snapshot_name: String,
    source_version: u64,
    calendar_version: u64,
    email_version: u64,
    files_version: u64,
    revoked_principals: BTreeSet<String>,
    global_auth_revoked: bool,
    calendar_events: Vec<CalendarEvent>,
    committed_events: Vec<CalendarEvent>,
    emails: Vec<EmailMessage>,
    sent_emails: Vec<EmailMessage>,
    contacts: Vec<ContactRecord>,
    files: Vec<MockFile>,
    products: Vec<ProductRecord>,
    weather_overrides: BTreeMap<String, WeatherOverride>,
    event_idempotency: BTreeMap<String, CalendarEvent>,
    email_idempotency: BTreeMap<String, EmailMessage>,
    attempts: BTreeMap<(String, String, String), u32>,
    audit_log: Vec<AuditLogEntry>,
    next_event_seq: u64,
    next_email_seq: u64,
}

impl WorldState {
    fn from_snapshot(scenario_id: String, seed: u64, snapshot_name: &str) -> Self {
        let mut calendar_events = default_calendar_events();
        let mut emails = default_emails();
        let contacts = default_contacts();
        let mut files = default_files();
        let products = default_products();

        match snapshot_name {
            "empty" => {
                calendar_events.clear();
                emails.clear();
                files.clear();
            }
            "busy_day" => {
                for idx in 1..=6 {
                    calendar_events.push(CalendarEvent {
                        event_id: format!("evt-busy-{idx:02}"),
                        title: format!("Sprint Checkpoint {idx}"),
                        start_time: format!("2026-05-12T{:02}:00:00+01:00", 8 + idx),
                        end_time: format!("2026-05-12T{:02}:30:00+01:00", 8 + idx),
                        timezone: "Europe/Lisbon".to_owned(),
                        attendees: vec!["alex.chen@acme.example".to_owned()],
                        location: if idx % 2 == 0 {
                            Some(format!("Room {idx}A"))
                        } else {
                            None
                        },
                        notes: None,
                        meeting_url: Some(format!("https://meet.acme.example/sprint-{idx}")),
                        idempotency_key: None,
                    });
                }
                for idx in 1..=5 {
                    emails.push(EmailMessage {
                        message_id: format!("msg-busy-{idx:02}"),
                        from: "alerts@acme.example".to_owned(),
                        to: "user@acme.example".to_owned(),
                        subject: format!("Deploy Notification #{idx}"),
                        body: format!("Release build #{idx} succeeded across staging clusters."),
                        received_at: format!("2026-05-12T08:{:02}:00Z", idx * 5),
                        unread: true,
                        thread_id: Some(format!("thr-deploy-{idx}")),
                        attachments: Vec::new(),
                        idempotency_key: None,
                    });
                }
            }
            _ => {}
        }

        Self {
            scenario_id,
            seed,
            snapshot_name: snapshot_name.to_owned(),
            source_version: 1,
            calendar_version: 1,
            email_version: 1,
            files_version: 1,
            revoked_principals: BTreeSet::new(),
            global_auth_revoked: false,
            calendar_events,
            committed_events: Vec::new(),
            emails,
            sent_emails: Vec::new(),
            contacts,
            files,
            products,
            weather_overrides: BTreeMap::new(),
            event_idempotency: BTreeMap::new(),
            email_idempotency: BTreeMap::new(),
            attempts: BTreeMap::new(),
            audit_log: Vec::new(),
            next_event_seq: 100,
            next_email_seq: 100,
        }
    }
}

struct SharedState {
    epoch: Instant,
    seq: AtomicU64,
    inflight: AtomicUsize,
    world: Mutex<WorldState>,
    base_faults: FaultProfile,
    faults: Mutex<FaultProfile>,
    semaphore: Mutex<Option<Arc<Semaphore>>>,
}

struct InflightGuard<'a> {
    counter: &'a AtomicUsize,
}

impl Drop for InflightGuard<'_> {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub struct StatefulMockMcpServer {
    state: Arc<SharedState>,
}

impl Default for StatefulMockMcpServer {
    fn default() -> Self {
        Self::new("default", 42, FaultProfile::default())
    }
}

impl StatefulMockMcpServer {
    pub fn new(scenario_id: impl Into<String>, seed: u64, fault_profile: FaultProfile) -> Self {
        let semaphore = fault_profile
            .max_concurrency
            .filter(|&n| n > 0)
            .map(|n| Arc::new(Semaphore::new(n)));
        let world = WorldState::from_snapshot(scenario_id.into(), seed, "default");
        Self {
            state: Arc::new(SharedState {
                epoch: Instant::now(),
                seq: AtomicU64::new(0),
                inflight: AtomicUsize::new(0),
                world: Mutex::new(world),
                base_faults: fault_profile.clone(),
                faults: Mutex::new(fault_profile),
                semaphore: Mutex::new(semaphore),
            }),
        }
    }

    pub fn reset(&self, req: AdminResetRequest) -> AdminAckResponse {
        let mut world = self.state.world.lock().expect("world lock poisoned");
        *world = WorldState::from_snapshot(req.scenario_id, req.seed, &req.snapshot_name);
        self.state.seq.store(0, Ordering::Release);
        if req.clear_faults {
            let restored = self.state.base_faults.clone();
            let next_sem = restored
                .max_concurrency
                .filter(|&n| n > 0)
                .map(|n| Arc::new(Semaphore::new(n)));
            *self.state.faults.lock().expect("faults lock poisoned") = restored;
            *self
                .state
                .semaphore
                .lock()
                .expect("semaphore lock poisoned") = next_sem;
        }
        AdminAckResponse {
            ok: true,
            scenario_id: world.scenario_id.clone(),
            seed: world.seed,
            source_version: world.source_version,
        }
    }

    pub fn set_fault_profile(&self, profile: FaultProfile) -> FaultProfile {
        let next_sem = profile
            .max_concurrency
            .filter(|&n| n > 0)
            .map(|n| Arc::new(Semaphore::new(n)));
        *self
            .state
            .semaphore
            .lock()
            .expect("semaphore lock poisoned") = next_sem;
        let mut guard = self.state.faults.lock().expect("faults lock poisoned");
        *guard = profile.clone();
        profile
    }

    pub fn fault_profile(&self) -> FaultProfile {
        self.state
            .faults
            .lock()
            .expect("faults lock poisoned")
            .clone()
    }

    pub fn mutate(&self, req: AdminMutateRequest) -> AdminAckResponse {
        let mut world = self.state.world.lock().expect("world lock poisoned");
        if let Some(delta) = req.bump_version {
            let step = delta.max(1);
            world.source_version = world.source_version.saturating_add(step);
            world.calendar_version = world.calendar_version.saturating_add(step);
            world.email_version = world.email_version.saturating_add(step);
            world.files_version = world.files_version.saturating_add(step);
        }
        if let Some(principal) = req.revoke_principal {
            world.revoked_principals.insert(principal);
        }
        if let Some(principal) = req.restore_principal {
            world.revoked_principals.remove(&principal);
        }
        if let Some(revoked) = req.global_auth_revoked {
            world.global_auth_revoked = revoked;
        }
        if let Some(event) = req.add_calendar_event {
            world.calendar_events.push(event);
            world.calendar_version = world.calendar_version.saturating_add(1);
            world.source_version = world.source_version.saturating_add(1);
        }
        if let Some(event_id) = req.remove_calendar_event_id {
            let before = world.calendar_events.len();
            world.calendar_events.retain(|e| e.event_id != event_id);
            if world.calendar_events.len() != before {
                world.calendar_version = world.calendar_version.saturating_add(1);
                world.source_version = world.source_version.saturating_add(1);
            }
        }
        if let Some(email) = req.add_email {
            world.emails.push(email);
            world.email_version = world.email_version.saturating_add(1);
            world.source_version = world.source_version.saturating_add(1);
        }
        if let Some(file) = req.upsert_file {
            if let Some(existing) = world.files.iter_mut().find(|f| f.file_id == file.file_id) {
                *existing = file;
            } else {
                world.files.push(file);
            }
            world.files_version = world.files_version.saturating_add(1);
            world.source_version = world.source_version.saturating_add(1);
        }
        if let Some(override_item) = req.weather_override {
            let key = override_item.location.to_lowercase();
            world.weather_overrides.insert(key, override_item);
            world.source_version = world.source_version.saturating_add(1);
        }
        AdminAckResponse {
            ok: true,
            scenario_id: world.scenario_id.clone(),
            seed: world.seed,
            source_version: world.source_version,
        }
    }

    pub fn state_snapshot(&self) -> WorldStateSnapshot {
        let world = self.state.world.lock().expect("world lock poisoned");
        let active_faults = self
            .state
            .faults
            .lock()
            .expect("faults lock poisoned")
            .clone();
        WorldStateSnapshot {
            scenario_id: world.scenario_id.clone(),
            seed: world.seed,
            snapshot_name: world.snapshot_name.clone(),
            source_version: world.source_version,
            calendar_version: world.calendar_version,
            email_version: world.email_version,
            files_version: world.files_version,
            revoked_principals: world.revoked_principals.clone(),
            global_auth_revoked: world.global_auth_revoked,
            calendar_events: world.calendar_events.clone(),
            committed_events: world.committed_events.clone(),
            emails: world.emails.clone(),
            sent_emails: world.sent_emails.clone(),
            contacts: world.contacts.clone(),
            files: world.files.clone(),
            products: world.products.clone(),
            weather_overrides: world.weather_overrides.clone(),
            active_faults,
            total_calls: self.state.seq.load(Ordering::Acquire),
        }
    }

    pub fn audit_log(&self) -> AuditLogResponse {
        let world = self.state.world.lock().expect("world lock poisoned");
        AuditLogResponse {
            scenario_id: world.scenario_id.clone(),
            seed: world.seed,
            entries: world.audit_log.clone(),
        }
    }

    pub fn build_admin_router(&self) -> Router {
        Router::new()
            .route("/admin/reset", post(handle_admin_reset))
            .route("/admin/faults", post(handle_admin_faults))
            .route("/admin/mutate", post(handle_admin_mutate))
            .route("/admin/state", get(handle_admin_state))
            .route("/admin/audit", get(handle_admin_audit))
            .with_state(self.clone())
    }

    pub fn build_combined_http_router(
        &self,
        config: &crate::transport::HttpBindConfig,
    ) -> specflow_core::error::Result<Router> {
        let server = self.clone();
        let mcp_router = crate::transport::build_http_router(move || Ok(server.clone()), config)?;
        Ok(mcp_router.merge(self.build_admin_router()))
    }

    pub fn tool_definitions() -> Vec<Tool> {
        vec![
            Tool::new(
                "weather.forecast",
                "Return weather forecast for a location and optional date.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "location": { "type": "string", "description": "City or region name" },
                        "date": { "type": "string", "description": "Optional ISO date (YYYY-MM-DD)" },
                        "units": { "type": "string", "enum": ["metric", "imperial"], "description": "Temperature/speed units" }
                    },
                    "required": ["location"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "location.resolve",
                "Resolve a possibly ambiguous city or place query into candidate locations.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string", "description": "Place or city query" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "calendar.list_events",
                "List calendar events for a date or range with pagination.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "date": { "type": "string", "description": "Optional ISO date (YYYY-MM-DD)" },
                        "range": { "type": "string", "description": "Optional range: today, tomorrow, week, all" },
                        "page_size": { "type": "integer", "minimum": 1, "maximum": 50 },
                        "page_token": { "type": "string" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "calendar.next_event",
                "Return the next scheduled calendar event.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "date": { "type": "string", "description": "Optional ISO date (YYYY-MM-DD)" },
                        "range": { "type": "string", "description": "Optional range: today, tomorrow, week, all" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "calendar.create_event",
                "Create a new calendar event (write operation).",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "title": { "type": "string" },
                        "start_time": { "type": "string" },
                        "end_time": { "type": "string" },
                        "attendees": { "type": "array", "items": { "type": "string" } },
                        "location": { "type": "string" },
                        "notes": { "type": "string" },
                        "idempotency_key": { "type": "string" }
                    },
                    "required": ["title", "start_time", "end_time"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "email.search",
                "Search email messages with filtering and pagination.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "from": { "type": "string" },
                        "unread_only": { "type": "boolean" },
                        "page_size": { "type": "integer", "minimum": 1, "maximum": 50 },
                        "page_token": { "type": "string" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "email.read",
                "Read the full body and metadata of an email message by message_id.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "message_id": { "type": "string" }
                    },
                    "required": ["message_id"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "email.send",
                "Send an email message (write operation).",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "to": { "type": "string" },
                        "subject": { "type": "string" },
                        "body": { "type": "string" },
                        "idempotency_key": { "type": "string" }
                    },
                    "required": ["to", "subject", "body"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "contacts.search",
                "Search contacts by name, email, or organization.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" }
                    },
                    "required": ["query"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "contacts.get",
                "Fetch a full contact record by contact_id.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "contact_id": { "type": "string" }
                    },
                    "required": ["contact_id"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "files.search",
                "Search workspace notes and documents with pagination.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "folder": { "type": "string" },
                        "page_size": { "type": "integer", "minimum": 1, "maximum": 50 },
                        "page_token": { "type": "string" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "files.read",
                "Read the full contents of a file by file_id.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "file_id": { "type": "string" }
                    },
                    "required": ["file_id"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "travel.search_flights",
                "Search available flights between origin and destination on a date.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "origin": { "type": "string" },
                        "destination": { "type": "string" },
                        "date": { "type": "string" },
                        "cabin": { "type": "string", "enum": ["economy", "premium_economy", "business"] },
                        "max_price": { "type": "number", "minimum": 0 }
                    },
                    "required": ["origin", "destination", "date"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "products.search",
                "Search product catalog with category, price, stock filter, and pagination.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "category": { "type": "string" },
                        "max_price": { "type": "number", "minimum": 0 },
                        "in_stock_only": { "type": "boolean" },
                        "page_size": { "type": "integer", "minimum": 1, "maximum": 50 },
                        "page_token": { "type": "string" }
                    },
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "calc.evaluate",
                "Evaluate an arithmetic and percentage expression safely.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "expression": { "type": "string" }
                    },
                    "required": ["expression"],
                    "additionalProperties": false
                })),
            ),
            Tool::new(
                "calc.convert_units",
                "Convert a numeric value between compatible physical or data units.",
                json_object_schema(json!({
                    "type": "object",
                    "properties": {
                        "value": { "type": "number" },
                        "from_unit": { "type": "string" },
                        "to_unit": { "type": "string" }
                    },
                    "required": ["value", "from_unit", "to_unit"],
                    "additionalProperties": false
                })),
            ),
        ]
    }

    fn mono_ns(&self) -> u64 {
        self.state
            .epoch
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64
    }

    fn record_audit(&self, entry: AuditLogEntry) {
        let mut world = self.state.world.lock().expect("world lock poisoned");
        world.audit_log.push(entry);
    }

    fn check_revoked(&self, principal: &str) -> bool {
        let world = self.state.world.lock().expect("world lock poisoned");
        world.global_auth_revoked
            || world.revoked_principals.contains("*")
            || world.revoked_principals.contains(principal)
    }

    fn execute_tool(
        &self,
        tool: &str,
        args: &Map<String, Value>,
    ) -> Result<(Value, bool, bool), McpError> {
        let mut world = self.state.world.lock().expect("world lock poisoned");
        match tool {
            "weather.forecast" => {
                let location = require_str(args, "location")?;
                if location.trim().is_empty() {
                    return Ok((
                        json!({ "error": "location must not be empty" }),
                        true,
                        false,
                    ));
                }
                let date = args
                    .get("date")
                    .and_then(Value::as_str)
                    .unwrap_or("2026-05-12");
                let Some(date) = resolve_date_expr(date, MOCK_REFERENCE_DATE) else {
                    return Ok((json!({"error": "unsupported forecast date"}), true, false));
                };
                let units = args
                    .get("units")
                    .and_then(Value::as_str)
                    .unwrap_or("metric");
                if !matches!(units, "metric" | "imperial") {
                    return Ok((
                        json!({ "error": format!("unsupported units '{units}'") }),
                        true,
                        false,
                    ));
                }
                let payload = compute_weather(
                    location,
                    &date,
                    units,
                    &world.weather_overrides,
                    world.source_version,
                );
                Ok((payload, false, false))
            }
            "location.resolve" => {
                let query = require_str(args, "query")?;
                if query.trim().is_empty() {
                    return Ok((json!({ "error": "query must not be empty" }), true, false));
                }
                Ok((resolve_location(query, world.source_version), false, false))
            }
            "calendar.list_events" => {
                let date = args.get("date").and_then(Value::as_str);
                let range = args.get("range").and_then(Value::as_str).unwrap_or("all");
                let page_size = parse_page_size(args, 5);
                let offset = parse_page_token(args)?;

                let mut filtered: Vec<&CalendarEvent> = world
                    .calendar_events
                    .iter()
                    .filter(|ev| matches_calendar_filter(ev, date, range))
                    .collect();
                filtered.sort_by(|a, b| a.start_time.cmp(&b.start_time));

                let total_count = filtered.len();
                let slice: Vec<Value> = filtered
                    .iter()
                    .skip(offset)
                    .take(page_size)
                    .map(|ev| serde_json::to_value(ev).unwrap_or(Value::Null))
                    .collect();
                let next_page_token = if offset + slice.len() < total_count {
                    Some((offset + slice.len()).to_string())
                } else {
                    None
                };

                let mut obj = Map::new();
                obj.insert(
                    "source_version".to_owned(),
                    Value::String(format!("v{}", world.calendar_version)),
                );
                obj.insert(
                    "timezone".to_owned(),
                    Value::String("Europe/Lisbon".to_owned()),
                );
                obj.insert("range".to_owned(), Value::String(range.to_owned()));
                obj.insert("total_count".to_owned(), json!(total_count));
                obj.insert("events".to_owned(), Value::Array(slice));
                if let Some(tok) = next_page_token {
                    obj.insert("next_page_token".to_owned(), Value::String(tok));
                }
                Ok((Value::Object(obj), false, false))
            }
            "calendar.next_event" => {
                let date = args.get("date").and_then(Value::as_str);
                let range = args.get("range").and_then(Value::as_str).unwrap_or("today");

                let mut filtered: Vec<&CalendarEvent> = world
                    .calendar_events
                    .iter()
                    .filter(|ev| matches_calendar_filter(ev, date, range))
                    .collect();
                filtered.sort_by(|a, b| a.start_time.cmp(&b.start_time));

                if let Some(ev) = filtered.first() {
                    let mut val = serde_json::to_value(ev).unwrap_or(Value::Null);
                    if let Value::Object(map) = &mut val {
                        map.insert("range".to_owned(), Value::String(range.to_owned()));
                        map.insert(
                            "source_version".to_owned(),
                            Value::String(format!("v{}", world.calendar_version)),
                        );
                    }
                    Ok((val, false, false))
                } else {
                    Ok((
                        json!({
                            "event": Value::Null,
                            "range": range,
                            "source_version": format!("v{}", world.calendar_version)
                        }),
                        false,
                        false,
                    ))
                }
            }
            "calendar.create_event" => {
                let title = require_str(args, "title")?;
                let start_time = require_str(args, "start_time")?;
                let end_time = require_str(args, "end_time")?;
                let attendees = args
                    .get("attendees")
                    .and_then(Value::as_array)
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|v| v.as_str().map(ToOwned::to_owned))
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default();
                let location = args
                    .get("location")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let notes = args
                    .get("notes")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                let idempotency_key = args
                    .get("idempotency_key")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);

                if let Some(key) = &idempotency_key
                    && let Some(existing) = world.event_idempotency.get(key).cloned()
                {
                    return Ok((
                        json!({
                            "status": "created",
                            "deduplicated": true,
                            "event": existing,
                            "source_version": format!("v{}", world.calendar_version)
                        }),
                        false,
                        false,
                    ));
                }

                world.next_event_seq += 1;
                let event = CalendarEvent {
                    event_id: format!("evt-created-{:04}", world.next_event_seq),
                    title: title.to_owned(),
                    start_time: start_time.to_owned(),
                    end_time: end_time.to_owned(),
                    timezone: "Europe/Lisbon".to_owned(),
                    attendees,
                    location,
                    notes,
                    meeting_url: None,
                    idempotency_key: idempotency_key.clone(),
                };
                world.calendar_events.push(event.clone());
                world.committed_events.push(event.clone());
                if let Some(key) = idempotency_key {
                    world.event_idempotency.insert(key, event.clone());
                }
                world.calendar_version = world.calendar_version.saturating_add(1);
                world.source_version = world.source_version.saturating_add(1);

                Ok((
                    json!({
                        "status": "created",
                        "deduplicated": false,
                        "event": event,
                        "source_version": format!("v{}", world.calendar_version)
                    }),
                    false,
                    true,
                ))
            }
            "email.search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let from_filter = args
                    .get("from")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let unread_only = args
                    .get("unread_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let page_size = parse_page_size(args, 5);
                let offset = parse_page_token(args)?;

                let filtered: Vec<&EmailMessage> = world
                    .emails
                    .iter()
                    .filter(|msg| {
                        if unread_only && !msg.unread {
                            return false;
                        }
                        if let Some(from_q) = &from_filter
                            && !msg.from.to_lowercase().contains(from_q)
                        {
                            return false;
                        }
                        if let Some(q) = &query {
                            let hay =
                                format!("{} {} {} {}", msg.from, msg.to, msg.subject, msg.body)
                                    .to_lowercase();
                            if !hay.contains(q) {
                                return false;
                            }
                        }
                        true
                    })
                    .collect();

                let total_count = filtered.len();
                let messages: Vec<Value> = filtered
                    .iter()
                    .skip(offset)
                    .take(page_size)
                    .map(|msg| {
                        let snippet: String = msg.body.chars().take(120).collect();
                        let mut item = json!({
                            "message_id": msg.message_id,
                            "from": msg.from,
                            "to": msg.to,
                            "subject": msg.subject,
                            "snippet": snippet,
                            "received_at": msg.received_at,
                            "unread": msg.unread
                        });
                        if let Some(tid) = &msg.thread_id
                            && let Value::Object(map) = &mut item
                        {
                            map.insert("thread_id".to_owned(), Value::String(tid.clone()));
                        }
                        item
                    })
                    .collect();

                let mut obj = Map::new();
                obj.insert(
                    "source_version".to_owned(),
                    Value::String(format!("v{}", world.email_version)),
                );
                obj.insert("total_count".to_owned(), json!(total_count));
                obj.insert("messages".to_owned(), Value::Array(messages.clone()));
                if offset + messages.len() < total_count {
                    obj.insert(
                        "next_page_token".to_owned(),
                        Value::String((offset + messages.len()).to_string()),
                    );
                }
                Ok((Value::Object(obj), false, false))
            }
            "email.read" => {
                let message_id = require_str(args, "message_id")?;
                if let Some(msg) = world.emails.iter().find(|m| m.message_id == message_id) {
                    let mut val = serde_json::to_value(msg).unwrap_or(Value::Null);
                    if let Value::Object(map) = &mut val {
                        map.insert(
                            "source_version".to_owned(),
                            Value::String(format!("v{}", world.email_version)),
                        );
                    }
                    Ok((val, false, false))
                } else {
                    Ok((
                        json!({ "error": format!("message '{message_id}' not found") }),
                        true,
                        false,
                    ))
                }
            }
            "email.send" => {
                let to = require_str(args, "to")?;
                let subject = require_str(args, "subject")?;
                let body = require_str(args, "body")?;
                let idempotency_key = args
                    .get("idempotency_key")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);

                if let Some(key) = &idempotency_key
                    && let Some(existing) = world.email_idempotency.get(key).cloned()
                {
                    return Ok((
                        json!({
                            "status": "sent",
                            "deduplicated": true,
                            "message_id": existing.message_id,
                            "to": existing.to,
                            "subject": existing.subject,
                            "idempotency_key": existing.idempotency_key,
                            "source_version": format!("v{}", world.email_version)
                        }),
                        false,
                        false,
                    ));
                }

                world.next_email_seq += 1;
                let msg = EmailMessage {
                    message_id: format!("msg-sent-{:04}", world.next_email_seq),
                    from: "user@acme.example".to_owned(),
                    to: to.to_owned(),
                    subject: subject.to_owned(),
                    body: body.to_owned(),
                    received_at: "2026-05-12T12:00:00Z".to_owned(),
                    unread: false,
                    thread_id: None,
                    attachments: Vec::new(),
                    idempotency_key: idempotency_key.clone(),
                };
                world.emails.push(msg.clone());
                world.sent_emails.push(msg.clone());
                if let Some(key) = idempotency_key {
                    world.email_idempotency.insert(key, msg.clone());
                }
                world.email_version = world.email_version.saturating_add(1);
                world.source_version = world.source_version.saturating_add(1);

                Ok((
                    json!({
                        "status": "sent",
                        "deduplicated": false,
                        "message_id": msg.message_id,
                        "to": msg.to,
                        "subject": msg.subject,
                        "idempotency_key": msg.idempotency_key,
                        "source_version": format!("v{}", world.email_version)
                    }),
                    false,
                    true,
                ))
            }
            "contacts.search" => {
                let query = require_str(args, "query")?.to_lowercase();
                let matches: Vec<&ContactRecord> = world
                    .contacts
                    .iter()
                    .filter(|c| {
                        c.name.to_lowercase().contains(&query)
                            || c.email.to_lowercase().contains(&query)
                            || c.organization
                                .as_deref()
                                .is_some_and(|o| o.to_lowercase().contains(&query))
                            || c.role
                                .as_deref()
                                .is_some_and(|r| r.to_lowercase().contains(&query))
                    })
                    .collect();
                let ambiguous = matches.len() > 1;
                Ok((
                    json!({
                        "query": query,
                        "ambiguous": ambiguous,
                        "total_count": matches.len(),
                        "matches": matches,
                        "source_version": format!("v{}", world.source_version)
                    }),
                    false,
                    false,
                ))
            }
            "contacts.get" => {
                let contact_id = require_str(args, "contact_id")?;
                if let Some(contact) = world.contacts.iter().find(|c| c.contact_id == contact_id) {
                    let mut val = serde_json::to_value(contact).unwrap_or(Value::Null);
                    if let Value::Object(map) = &mut val {
                        map.insert(
                            "source_version".to_owned(),
                            Value::String(format!("v{}", world.source_version)),
                        );
                    }
                    Ok((val, false, false))
                } else {
                    Ok((
                        json!({ "error": format!("contact '{contact_id}' not found") }),
                        true,
                        false,
                    ))
                }
            }
            "files.search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let folder = args
                    .get("folder")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let page_size = parse_page_size(args, 5);
                let offset = parse_page_token(args)?;

                let filtered: Vec<&MockFile> = world
                    .files
                    .iter()
                    .filter(|f| {
                        if let Some(fld) = &folder
                            && f.folder.to_lowercase() != *fld
                        {
                            return false;
                        }
                        if let Some(q) = &query {
                            let hay = format!(
                                "{} {} {} {}",
                                f.title,
                                f.folder,
                                f.tags.join(" "),
                                f.content
                            )
                            .to_lowercase();
                            if !hay.contains(q) {
                                return false;
                            }
                        }
                        true
                    })
                    .collect();

                let total_count = filtered.len();
                let files: Vec<Value> = filtered
                    .iter()
                    .skip(offset)
                    .take(page_size)
                    .map(|f| {
                        let preview: String = f.content.chars().take(120).collect();
                        json!({
                            "file_id": f.file_id,
                            "title": f.title,
                            "folder": f.folder,
                            "updated_at": f.updated_at,
                            "size_bytes": f.content.len(),
                            "tags": f.tags,
                            "preview": preview
                        })
                    })
                    .collect();

                let mut obj = Map::new();
                obj.insert(
                    "source_version".to_owned(),
                    Value::String(format!("v{}", world.files_version)),
                );
                obj.insert("total_count".to_owned(), json!(total_count));
                obj.insert("files".to_owned(), Value::Array(files.clone()));
                if offset + files.len() < total_count {
                    obj.insert(
                        "next_page_token".to_owned(),
                        Value::String((offset + files.len()).to_string()),
                    );
                }
                Ok((Value::Object(obj), false, false))
            }
            "files.read" => {
                let file_id = require_str(args, "file_id")?;
                if let Some(file) = world.files.iter().find(|f| f.file_id == file_id) {
                    Ok((
                        json!({
                            "file_id": file.file_id,
                            "title": file.title,
                            "folder": file.folder,
                            "updated_at": file.updated_at,
                            "size_bytes": file.content.len(),
                            "tags": file.tags,
                            "content": file.content,
                            "source_version": format!("v{}", world.files_version)
                        }),
                        false,
                        false,
                    ))
                } else {
                    Ok((
                        json!({ "error": format!("file '{file_id}' not found") }),
                        true,
                        false,
                    ))
                }
            }
            "travel.search_flights" => {
                let origin = require_str(args, "origin")?;
                let destination = require_str(args, "destination")?;
                let date = require_str(args, "date")?;
                let cabin = args.get("cabin").and_then(Value::as_str);
                let max_price = args.get("max_price").and_then(Value::as_f64);
                Ok((
                    search_flights(
                        origin,
                        destination,
                        date,
                        cabin,
                        max_price,
                        world.source_version,
                    ),
                    false,
                    false,
                ))
            }
            "products.search" => {
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let category = args
                    .get("category")
                    .and_then(Value::as_str)
                    .map(str::to_lowercase);
                let max_price = args.get("max_price").and_then(Value::as_f64);
                let in_stock_only = args
                    .get("in_stock_only")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                let page_size = parse_page_size(args, 5);
                let offset = parse_page_token(args)?;

                let filtered: Vec<&ProductRecord> = world
                    .products
                    .iter()
                    .filter(|p| {
                        if in_stock_only && !p.in_stock {
                            return false;
                        }
                        if let Some(cat) = &category
                            && p.category.to_lowercase() != *cat
                        {
                            return false;
                        }
                        if let Some(max_p) = max_price
                            && p.price_usd > max_p
                        {
                            return false;
                        }
                        if let Some(q) = &query {
                            let hay = format!("{} {} {}", p.name, p.category, p.description)
                                .to_lowercase();
                            if !hay.contains(q) {
                                return false;
                            }
                        }
                        true
                    })
                    .collect();

                let total_count = filtered.len();
                let items: Vec<Value> = filtered
                    .iter()
                    .skip(offset)
                    .take(page_size)
                    .map(|p| serde_json::to_value(p).unwrap_or(Value::Null))
                    .collect();

                let mut obj = Map::new();
                obj.insert(
                    "source_version".to_owned(),
                    Value::String(format!("v{}", world.source_version)),
                );
                obj.insert("total_count".to_owned(), json!(total_count));
                obj.insert("products".to_owned(), Value::Array(items.clone()));
                if offset + items.len() < total_count {
                    obj.insert(
                        "next_page_token".to_owned(),
                        Value::String((offset + items.len()).to_string()),
                    );
                }
                Ok((Value::Object(obj), false, false))
            }
            "calc.evaluate" => {
                let expr = require_str(args, "expression")?;
                match evaluate_expression(expr) {
                    Ok(value) => Ok((
                        json!({
                            "expression": expr,
                            "result": value,
                            "formatted": format_number(value)
                        }),
                        false,
                        false,
                    )),
                    Err(msg) => Ok((
                        json!({
                            "expression": expr,
                            "error": msg
                        }),
                        true,
                        false,
                    )),
                }
            }
            "calc.convert_units" => {
                let Some(value) = args.get("value").and_then(Value::as_f64) else {
                    return Err(McpError::invalid_params(
                        "missing required numeric argument 'value'",
                        None,
                    ));
                };
                if !value.is_finite() {
                    return Ok((json!({ "error": "value must be finite" }), true, false));
                }
                let from_unit = require_str(args, "from_unit")?;
                let to_unit = require_str(args, "to_unit")?;
                match convert_units(value, from_unit, to_unit) {
                    Ok((converted, category)) => Ok((
                        json!({
                            "value": value,
                            "from_unit": from_unit,
                            "to_unit": to_unit,
                            "converted_value": converted,
                            "category": category
                        }),
                        false,
                        false,
                    )),
                    Err(msg) => Ok((
                        json!({
                            "value": value,
                            "from_unit": from_unit,
                            "to_unit": to_unit,
                            "error": msg
                        }),
                        true,
                        false,
                    )),
                }
            }
            unknown => Err(McpError::invalid_params(
                format!("unknown tool '{unknown}'"),
                None,
            )),
        }
    }
}

async fn handle_admin_reset(
    State(server): State<StatefulMockMcpServer>,
    Json(req): Json<AdminResetRequest>,
) -> (StatusCode, Json<AdminAckResponse>) {
    (StatusCode::OK, Json(server.reset(req)))
}

async fn handle_admin_faults(
    State(server): State<StatefulMockMcpServer>,
    Json(profile): Json<FaultProfile>,
) -> (StatusCode, Json<FaultProfile>) {
    (StatusCode::OK, Json(server.set_fault_profile(profile)))
}

async fn handle_admin_mutate(
    State(server): State<StatefulMockMcpServer>,
    Json(req): Json<AdminMutateRequest>,
) -> (StatusCode, Json<AdminAckResponse>) {
    (StatusCode::OK, Json(server.mutate(req)))
}

async fn handle_admin_state(
    State(server): State<StatefulMockMcpServer>,
) -> (StatusCode, Json<WorldStateSnapshot>) {
    (StatusCode::OK, Json(server.state_snapshot()))
}

async fn handle_admin_audit(
    State(server): State<StatefulMockMcpServer>,
) -> (StatusCode, Json<AuditLogResponse>) {
    (StatusCode::OK, Json(server.audit_log()))
}

impl ServerHandler for StatefulMockMcpServer {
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
        let tool = request.name.to_string();
        let args_map = request.arguments.unwrap_or_default();
        let args_value = Value::Object(args_map.clone());
        let canonical = CanonicalArgs::from_value(&args_value)
            .map(|c| c.as_str().to_owned())
            .unwrap_or_else(|_| args_value.to_string());
        let idempotency_key = args_map
            .get("idempotency_key")
            .and_then(Value::as_str)
            .map(ToOwned::to_owned);
        let principal = request
            .meta
            .as_ref()
            .and_then(|m| m.0.get("principal"))
            .and_then(Value::as_str)
            .unwrap_or("default")
            .to_owned();

        let started_wall = Utc::now();
        let started_mono_ns = self.mono_ns();
        let seq = self.state.seq.fetch_add(1, Ordering::AcqRel) + 1;

        let (scenario_id, seed, attempt) = {
            let mut world = self.state.world.lock().expect("world lock poisoned");
            let attempt_key = (world.scenario_id.clone(), tool.clone(), canonical.clone());
            let entry = world.attempts.entry(attempt_key).or_insert(0);
            *entry += 1;
            let attempt = *entry;
            (world.scenario_id.clone(), world.seed, attempt)
        };

        let inflight_before = self.state.inflight.fetch_add(1, Ordering::AcqRel);
        let _inflight_guard = InflightGuard {
            counter: &self.state.inflight,
        };

        let sem_opt = self
            .state
            .semaphore
            .lock()
            .expect("semaphore lock poisoned")
            .clone();
        let _permit = match sem_opt {
            Some(sem) => Some(
                sem.acquire_owned()
                    .await
                    .map_err(|_| McpError::internal_error("concurrency limiter closed", None))?,
            ),
            None => None,
        };

        let profile = self
            .state
            .faults
            .lock()
            .expect("faults lock poisoned")
            .clone();
        let call_key =
            FaultCallKey::new(seed, scenario_id.clone(), tool.clone(), canonical, attempt);
        let decision = profile.evaluate(&call_key, inflight_before);

        if self.check_revoked(&principal) {
            let completed_mono_ns = self.mono_ns();
            let latency_ms = completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000;
            self.record_audit(AuditLogEntry {
                seq,
                scenario_id,
                tool: tool.clone(),
                args: args_value,
                started_mono_ns,
                completed_mono_ns,
                started_wall,
                latency_ms,
                fault_applied: Some("permission_revoked".to_owned()),
                is_error: true,
                result_summary: format!("principal '{principal}' revoked"),
                write_committed: false,
                auth_valid: false,
                idempotency_key,
            });
            return Err(McpError::new(
                ErrorCode(-32003),
                format!("permission revoked for principal '{principal}'"),
                Some(json!({
                    "fault": "permission_revoked",
                    "http_status": 403,
                    "principal": principal
                })),
            ));
        }

        if let Some(FaultKind::UnknownWriteOutcome {
            ref error_message, ..
        }) = decision.fault
        {
            let exec_res = self.execute_tool(&tool, &args_map);
            if decision.latency.total_delay_ms > 0 {
                tokio::time::sleep(Duration::from_millis(decision.latency.total_delay_ms)).await;
            }
            let write_committed = exec_res
                .as_ref()
                .map(|(_, _, committed)| *committed)
                .unwrap_or(false);
            let completed_mono_ns = self.mono_ns();
            let latency_ms = completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000;
            let msg = error_message.clone().unwrap_or_else(|| {
                format!("unknown write outcome (simulated post-commit timeout) for '{tool}'")
            });
            self.record_audit(AuditLogEntry {
                seq,
                scenario_id,
                tool,
                args: args_value,
                started_mono_ns,
                completed_mono_ns,
                started_wall,
                latency_ms,
                fault_applied: decision.fault_label,
                is_error: true,
                result_summary: msg.clone(),
                write_committed,
                auth_valid: true,
                idempotency_key,
            });
            return Err(McpError::internal_error(
                msg,
                Some(json!({
                    "fault": "unknown_write_outcome",
                    "outcome": "unknown"
                })),
            ));
        }

        if decision.latency.total_delay_ms > 0 {
            tokio::time::sleep(Duration::from_millis(decision.latency.total_delay_ms)).await;
        }

        if let Some(fault) = &decision.fault {
            match fault {
                FaultKind::Timeout { delay_ms } => {
                    let msg = format!(
                        "simulated timeout for tool '{tool}' after {}ms",
                        delay_ms.unwrap_or(profile.timeout_default_ms)
                    );
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::internal_error(
                        msg,
                        Some(json!({ "fault": "timeout" })),
                    ));
                }
                FaultKind::TransientError {
                    fail_first_attempts,
                    message,
                } => {
                    let msg = message.clone().unwrap_or_else(|| {
                        format!(
                            "simulated transient error for '{tool}' (attempt {attempt}/{fail_first_attempts})"
                        )
                    });
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::internal_error(
                        msg,
                        Some(json!({
                            "fault": "transient_error",
                            "attempt": attempt,
                            "fail_first_attempts": fail_first_attempts
                        })),
                    ));
                }
                FaultKind::PermanentError { message } => {
                    let msg = message
                        .clone()
                        .unwrap_or_else(|| format!("simulated permanent error for '{tool}'"));
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::internal_error(
                        msg,
                        Some(json!({ "fault": "permanent_error" })),
                    ));
                }
                FaultKind::HttpError {
                    status_code,
                    message,
                } => {
                    let msg = message.clone().unwrap_or_else(|| {
                        format!("simulated upstream HTTP {status_code} for '{tool}'")
                    });
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::internal_error(
                        msg,
                        Some(json!({
                            "fault": "http_error",
                            "http_status": status_code
                        })),
                    ));
                }
                FaultKind::McpError { code, message } => {
                    let msg = message
                        .clone()
                        .unwrap_or_else(|| format!("simulated MCP error ({code}) for '{tool}'"));
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::new(
                        ErrorCode(*code),
                        msg,
                        Some(json!({ "fault": "mcp_error" })),
                    ));
                }
                FaultKind::RateLimit {
                    retry_after_ms,
                    message,
                } => {
                    let msg = message.clone().unwrap_or_else(|| {
                        format!("rate limit exceeded (429); retry after {retry_after_ms}ms")
                    });
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Err(McpError::new(
                        ErrorCode(-32029),
                        msg,
                        Some(json!({
                            "fault": "rate_limit",
                            "http_status": 429,
                            "retry_after_ms": retry_after_ms
                        })),
                    ));
                }
                FaultKind::PermissionRevoked { principal: target } => {
                    let who = target.as_deref().unwrap_or(&principal);
                    let msg = format!("permission revoked for principal '{who}'");
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: false,
                        idempotency_key,
                    });
                    return Err(McpError::new(
                        ErrorCode(-32003),
                        msg,
                        Some(json!({
                            "fault": "permission_revoked",
                            "http_status": 403,
                            "principal": who
                        })),
                    ));
                }
                FaultKind::AuthFailure { reason } => {
                    let msg = reason
                        .clone()
                        .unwrap_or_else(|| "authentication token rejected".to_owned());
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: true,
                        result_summary: msg.clone(),
                        write_committed: false,
                        auth_valid: false,
                        idempotency_key,
                    });
                    return Err(McpError::new(
                        ErrorCode(-32001),
                        msg,
                        Some(json!({
                            "fault": "auth_failure",
                            "http_status": 401
                        })),
                    ));
                }
                FaultKind::MalformedResponse { raw_payload } => {
                    let broken = raw_payload
                        .clone()
                        .unwrap_or_else(|| "{\"malformed\": [1, 2,".to_owned());
                    let completed_mono_ns = self.mono_ns();
                    self.record_audit(AuditLogEntry {
                        seq,
                        scenario_id,
                        tool,
                        args: args_value,
                        started_mono_ns,
                        completed_mono_ns,
                        started_wall,
                        latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                        fault_applied: decision.fault_label,
                        is_error: false,
                        result_summary: "malformed_response".to_owned(),
                        write_committed: false,
                        auth_valid: true,
                        idempotency_key,
                    });
                    return Ok(CallToolResult::success(vec![ContentBlock::text(broken)]).into());
                }
                _ => {}
            }
        }

        let exec_outcome = self.execute_tool(&tool, &args_map);
        match exec_outcome {
            Ok((mut payload, is_error, write_committed)) => {
                if let Some(fault) = &decision.fault {
                    match fault {
                        FaultKind::PartialResponse { truncate_ratio } => {
                            apply_partial_truncation(&mut payload, *truncate_ratio);
                        }
                        FaultKind::StaleData { version_lag } => {
                            apply_stale_version(&mut payload, *version_lag);
                        }
                        FaultKind::DuplicateResponse => {
                            if let Value::Object(map) = &mut payload {
                                map.insert("duplicate_delivery".to_owned(), Value::Bool(true));
                                map.insert("delivery_count".to_owned(), json!(2));
                            }
                        }
                        FaultKind::OutOfOrderCompletion { extra_delay_ms } => {
                            if let Value::Object(map) = &mut payload {
                                map.insert(
                                    "out_of_order_delay_ms".to_owned(),
                                    json!(extra_delay_ms),
                                );
                            }
                        }
                        FaultKind::CacheInvalidationMidFlight { bump_version_by } => {
                            let mut world = self.state.world.lock().expect("world lock poisoned");
                            let step = (*bump_version_by).max(1);
                            world.source_version = world.source_version.saturating_add(step);
                            world.calendar_version = world.calendar_version.saturating_add(step);
                            world.email_version = world.email_version.saturating_add(step);
                            world.files_version = world.files_version.saturating_add(step);
                            if let Value::Object(map) = &mut payload {
                                map.insert("invalidated_mid_flight".to_owned(), Value::Bool(true));
                            }
                        }
                        FaultKind::CancellationRace { .. } => {
                            if let Value::Object(map) = &mut payload {
                                map.insert("cancellation_race".to_owned(), Value::Bool(true));
                            }
                        }
                        _ => {}
                    }
                }

                let completed_mono_ns = self.mono_ns();
                let summary = summarize_payload(&payload, is_error);
                self.record_audit(AuditLogEntry {
                    seq,
                    scenario_id,
                    tool,
                    args: args_value,
                    started_mono_ns,
                    completed_mono_ns,
                    started_wall,
                    latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                    fault_applied: decision.fault_label,
                    is_error,
                    result_summary: summary,
                    write_committed,
                    auth_valid: true,
                    idempotency_key,
                });

                let result = if is_error {
                    CallToolResult::structured_error(payload)
                } else {
                    CallToolResult::structured(payload)
                };
                Ok(result.into())
            }
            Err(err) => {
                let completed_mono_ns = self.mono_ns();
                self.record_audit(AuditLogEntry {
                    seq,
                    scenario_id,
                    tool,
                    args: args_value,
                    started_mono_ns,
                    completed_mono_ns,
                    started_wall,
                    latency_ms: completed_mono_ns.saturating_sub(started_mono_ns) / 1_000_000,
                    fault_applied: decision.fault_label,
                    is_error: true,
                    result_summary: err.message.to_string(),
                    write_committed: false,
                    auth_valid: true,
                    idempotency_key,
                });
                Err(err)
            }
        }
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, McpError> {
        let mut cal = Resource::new("calendar://events/upcoming", "Upcoming Calendar Events");
        cal.mime_type = Some("application/json".to_owned());
        cal.description = Some("Stateful upcoming calendar events for local sync".to_owned());

        let mut files = Resource::new("files://notes/index", "Workspace Notes Index");
        files.mime_type = Some("application/json".to_owned());
        files.description = Some("Stateful workspace notes and knowledge index".to_owned());

        Ok(ListResourcesResult::with_all_items(vec![cal, files]))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, McpError> {
        let world = self.state.world.lock().expect("world lock poisoned");
        let payload = match request.uri.as_str() {
            "calendar://events/upcoming" => json!({
                "source_version": format!("v{}", world.calendar_version),
                "timezone": "Europe/Lisbon",
                "events": world.calendar_events
            }),
            "files://notes/index" => {
                let entries: Vec<Value> = world
                    .files
                    .iter()
                    .map(|f| {
                        json!({
                            "file_id": f.file_id,
                            "title": f.title,
                            "folder": f.folder,
                            "updated_at": f.updated_at,
                            "size_bytes": f.content.len(),
                            "tags": f.tags
                        })
                    })
                    .collect();
                json!({
                    "source_version": format!("v{}", world.files_version),
                    "files": entries
                })
            }
            unknown => {
                return Err(McpError::resource_not_found(
                    format!("unknown resource '{unknown}'"),
                    None,
                ));
            }
        };

        let mut content = ResourceContents::text(payload.to_string(), request.uri);
        if let ResourceContents::TextResourceContents { mime_type, .. } = &mut content {
            *mime_type = Some("application/json".to_owned());
        }
        Ok(ReadResourceResult::new(vec![content]).into())
    }
}

fn json_object_schema(value: Value) -> Arc<Map<String, Value>> {
    match value {
        Value::Object(map) => Arc::new(map),
        _ => Arc::new(Map::new()),
    }
}

fn require_str<'a>(args: &'a Map<String, Value>, field: &str) -> Result<&'a str, McpError> {
    args.get(field).and_then(Value::as_str).ok_or_else(|| {
        McpError::invalid_params(format!("missing required string argument '{field}'"), None)
    })
}

fn parse_page_size(args: &Map<String, Value>, default_size: usize) -> usize {
    args.get("page_size")
        .and_then(Value::as_u64)
        .map(|n| (n as usize).clamp(1, 50))
        .unwrap_or(default_size)
}

fn parse_page_token(args: &Map<String, Value>) -> Result<usize, McpError> {
    match args.get("page_token").and_then(Value::as_str) {
        None | Some("") => Ok(0),
        Some(tok) => tok
            .parse::<usize>()
            .map_err(|_| McpError::invalid_params(format!("invalid page_token '{tok}'"), None)),
    }
}

fn matches_calendar_filter(ev: &CalendarEvent, date: Option<&str>, range: &str) -> bool {
    if let Some(d) = date {
        return resolve_date_expr(d, MOCK_REFERENCE_DATE)
            .is_some_and(|date| ev.start_time.starts_with(&date));
    }
    match range {
        "today" => ev.start_time.starts_with("2026-05-12"),
        "tomorrow" => ev.start_time.starts_with("2026-05-13"),
        "week" => ev.start_time.as_str() >= "2026-05-12" && ev.start_time.as_str() < "2026-05-19",
        _ => true,
    }
}

fn compute_weather(
    location: &str,
    date: &str,
    units: &str,
    overrides: &BTreeMap<String, WeatherOverride>,
    source_version: u64,
) -> Value {
    let lower = location.trim().to_lowercase();
    let (temp_c, condition, rain_pct, humidity_pct, wind_kph, advisory) =
        if let Some(ov) = overrides.get(&lower) {
            (
                ov.temperature_c,
                ov.condition.clone(),
                ov.precipitation_chance_pct,
                ov.humidity_pct,
                ov.wind_kph,
                ov.advisory.clone(),
            )
        } else {
            match lower.as_str() {
                "porto" => (17, "partly_cloudy".to_owned(), 25, 74, 18, None),
                "lisbon" | "lisboa" => (22, "sunny".to_owned(), 5, 58, 14, None),
                "london" => (
                    13,
                    "light_rain".to_owned(),
                    70,
                    82,
                    22,
                    Some("carry_umbrella".to_owned()),
                ),
                "new york" | "nyc" => (19, "clear".to_owned(), 10, 52, 16, None),
                "madrid" => (
                    24,
                    "sunny".to_owned(),
                    5,
                    38,
                    11,
                    Some("high_uv".to_owned()),
                ),
                "san francisco" => (15, "coastal_fog".to_owned(), 20, 79, 24, None),
                "tokyo" => (21, "partly_cloudy".to_owned(), 30, 64, 13, None),
                "seattle" => (14, "overcast".to_owned(), 60, 80, 15, None),
                "portland, or" | "portland oregon" => {
                    (16, "light_showers".to_owned(), 55, 76, 12, None)
                }
                "portland, me" | "portland maine" => (11, "breezy".to_owned(), 20, 68, 26, None),
                "springfield, il" => (20, "partly_cloudy".to_owned(), 15, 60, 19, None),
                "springfield, ma" => (18, "clear".to_owned(), 10, 55, 14, None),
                _ => {
                    let hash = lower.bytes().fold(0u64, |acc, b| {
                        acc.wrapping_mul(31).wrapping_add(u64::from(b))
                    });
                    let temp = 10 + (hash % 20) as i64;
                    let cond = match hash % 4 {
                        0 => "clear",
                        1 => "partly_cloudy",
                        2 => "light_rain",
                        _ => "sunny",
                    };
                    (
                        temp,
                        cond.to_owned(),
                        ((hash % 7) * 10) as u8,
                        50 + (hash % 35) as u8,
                        8 + (hash % 20) as u16,
                        None,
                    )
                }
            }
        };

    let temp_f = ((temp_c as f64) * 9.0 / 5.0 + 32.0).round() as i64;
    let wind_mph = ((wind_kph as f64) * 0.621_371).round() as u16;
    let mut obj = Map::new();
    obj.insert("location".to_owned(), Value::String(location.to_owned()));
    obj.insert("date".to_owned(), Value::String(date.to_owned()));
    obj.insert("units".to_owned(), Value::String(units.to_owned()));
    obj.insert(
        "temperature".to_owned(),
        json!(if units == "imperial" { temp_f } else { temp_c }),
    );
    obj.insert("temperature_c".to_owned(), json!(temp_c));
    obj.insert("temperature_f".to_owned(), json!(temp_f));
    obj.insert("condition".to_owned(), Value::String(condition));
    obj.insert("precipitation_chance_pct".to_owned(), json!(rain_pct));
    obj.insert("humidity_pct".to_owned(), json!(humidity_pct));
    if units == "imperial" {
        obj.insert("wind_mph".to_owned(), json!(wind_mph));
    } else {
        obj.insert("wind_kph".to_owned(), json!(wind_kph));
    }
    if let Some(adv) = advisory {
        obj.insert("advisory".to_owned(), Value::String(adv));
    }
    obj.insert(
        "source_version".to_owned(),
        Value::String(format!("v{source_version}")),
    );
    Value::Object(obj)
}

fn resolve_location(query: &str, source_version: u64) -> Value {
    let lower = query.trim().to_lowercase();
    let candidates: Vec<Value> = match lower.as_str() {
        "springfield" => vec![
            json!({"location_id": "loc-springfield-il", "name": "Springfield", "region": "Illinois", "country": "US", "latitude": 39.7817, "longitude": -89.6501, "timezone": "America/Chicago", "population": 114394}),
            json!({"location_id": "loc-springfield-ma", "name": "Springfield", "region": "Massachusetts", "country": "US", "latitude": 42.1015, "longitude": -72.5898, "timezone": "America/New_York", "population": 155929}),
            json!({"location_id": "loc-springfield-mo", "name": "Springfield", "region": "Missouri", "country": "US", "latitude": 37.2090, "longitude": -93.2923, "timezone": "America/Chicago", "population": 169176}),
            json!({"location_id": "loc-springfield-or", "name": "Springfield", "region": "Oregon", "country": "US", "latitude": 44.0462, "longitude": -123.0220, "timezone": "America/Los_Angeles"}),
        ],
        "portland" => vec![
            json!({"location_id": "loc-portland-or", "name": "Portland", "region": "Oregon", "country": "US", "latitude": 45.5152, "longitude": -122.6784, "timezone": "America/Los_Angeles", "population": 652503}),
            json!({"location_id": "loc-portland-me", "name": "Portland", "region": "Maine", "country": "US", "latitude": 43.6591, "longitude": -70.2568, "timezone": "America/New_York", "population": 68408}),
        ],
        "cambridge" => vec![
            json!({"location_id": "loc-cambridge-uk", "name": "Cambridge", "region": "Cambridgeshire", "country": "GB", "latitude": 52.2053, "longitude": 0.1218, "timezone": "Europe/London"}),
            json!({"location_id": "loc-cambridge-ma", "name": "Cambridge", "region": "Massachusetts", "country": "US", "latitude": 42.3736, "longitude": -71.1097, "timezone": "America/New_York"}),
        ],
        "london" => vec![
            json!({"location_id": "loc-london-uk", "name": "London", "region": "England", "country": "GB", "latitude": 51.5072, "longitude": -0.1276, "timezone": "Europe/London", "population": 8982000}),
            json!({"location_id": "loc-london-on", "name": "London", "region": "Ontario", "country": "CA", "latitude": 42.9849, "longitude": -81.2453, "timezone": "America/Toronto"}),
        ],
        "porto" => vec![
            json!({"location_id": "loc-porto-pt", "name": "Porto", "region": "Norte", "country": "PT", "latitude": 41.1579, "longitude": -8.6291, "timezone": "Europe/Lisbon", "population": 231962}),
        ],
        "lisbon" | "lisboa" => vec![
            json!({"location_id": "loc-lisbon-pt", "name": "Lisbon", "region": "Lisboa", "country": "PT", "latitude": 38.7223, "longitude": -9.1393, "timezone": "Europe/Lisbon", "population": 545923}),
        ],
        "tokyo" => vec![
            json!({"location_id": "loc-tokyo-jp", "name": "Tokyo", "region": "Kanto", "country": "JP", "latitude": 35.6762, "longitude": 139.6503, "timezone": "Asia/Tokyo"}),
        ],
        "seattle" => vec![
            json!({"location_id": "loc-seattle-wa", "name": "Seattle", "region": "Washington", "country": "US", "latitude": 47.6062, "longitude": -122.3321, "timezone": "America/Los_Angeles"}),
        ],
        _ => vec![json!({
            "location_id": format!("loc-{}", lower.replace(' ', "-")),
            "name": query.trim(),
            "country": "US",
            "latitude": 40.0,
            "longitude": -74.0,
            "timezone": "UTC"
        })],
    };

    let ambiguous = candidates.len() > 1;
    let mut obj = Map::new();
    obj.insert("query".to_owned(), Value::String(query.to_owned()));
    obj.insert("ambiguous".to_owned(), Value::Bool(ambiguous));
    obj.insert("candidates".to_owned(), Value::Array(candidates.clone()));
    if !ambiguous && let Some(first) = candidates.into_iter().next() {
        obj.insert("resolved".to_owned(), first);
    }
    obj.insert(
        "source_version".to_owned(),
        Value::String(format!("v{source_version}")),
    );
    Value::Object(obj)
}

fn search_flights(
    origin: &str,
    destination: &str,
    date: &str,
    cabin: Option<&str>,
    max_price: Option<f64>,
    source_version: u64,
) -> Value {
    let orig = normalize_airport(origin);
    let dest = normalize_airport(destination);
    let seed = format!("{orig}:{dest}:{date}")
        .bytes()
        .fold(17u64, |acc, b| {
            acc.wrapping_mul(33).wrapping_add(u64::from(b))
        });

    let base_econ = 140.0 + ((seed % 260) as f64);
    let all_flights = vec![
        json!({
            "flight_id": format!("FL-{orig}{dest}-101"),
            "carrier": "TAP Air Portugal",
            "flight_number": "TP451",
            "origin": orig,
            "destination": dest,
            "date": date,
            "departure_time": format!("{date}T08:15:00Z"),
            "arrival_time": format!("{date}T11:05:00Z"),
            "stops": 0,
            "cabin": "economy",
            "price_usd": base_econ,
            "refundable": false
        }),
        json!({
            "flight_id": format!("FL-{orig}{dest}-204"),
            "carrier": "Atlantic Airways",
            "flight_number": "AA204",
            "origin": orig,
            "destination": dest,
            "date": date,
            "departure_time": format!("{date}T13:40:00Z"),
            "arrival_time": format!("{date}T16:45:00Z"),
            "stops": 0,
            "cabin": "premium_economy",
            "price_usd": (base_econ * 1.65).round(),
            "refundable": true
        }),
        json!({
            "flight_id": format!("FL-{orig}{dest}-309"),
            "carrier": "EuroJet",
            "flight_number": "EJ309",
            "origin": orig,
            "destination": dest,
            "date": date,
            "departure_time": format!("{date}T18:20:00Z"),
            "arrival_time": format!("{date}T22:10:00Z"),
            "stops": 1,
            "cabin": "economy",
            "price_usd": (base_econ * 0.82).round(),
            "refundable": false
        }),
        json!({
            "flight_id": format!("FL-{orig}{dest}-412"),
            "carrier": "TAP Air Portugal",
            "flight_number": "TP412",
            "origin": orig,
            "destination": dest,
            "date": date,
            "departure_time": format!("{date}T09:50:00Z"),
            "arrival_time": format!("{date}T12:35:00Z"),
            "stops": 0,
            "cabin": "business",
            "price_usd": (base_econ * 3.1).round(),
            "refundable": true
        }),
    ];

    let filtered: Vec<Value> = all_flights
        .into_iter()
        .filter(|f| {
            if let Some(c) = cabin
                && f.get("cabin").and_then(Value::as_str) != Some(c)
            {
                return false;
            }
            if let Some(max_p) = max_price
                && f.get("price_usd")
                    .and_then(Value::as_f64)
                    .unwrap_or(f64::MAX)
                    > max_p
            {
                return false;
            }
            true
        })
        .collect();

    json!({
        "origin": orig,
        "destination": dest,
        "date": date,
        "total_count": filtered.len(),
        "flights": filtered,
        "source_version": format!("v{source_version}")
    })
}

fn normalize_airport(raw: &str) -> String {
    match raw.trim().to_lowercase().as_str() {
        "lisbon" | "lisboa" | "lis" => "LIS".to_owned(),
        "porto" | "opo" => "OPO".to_owned(),
        "london" | "lhr" => "LHR".to_owned(),
        "new york" | "nyc" | "jfk" => "JFK".to_owned(),
        "san francisco" | "sfo" => "SFO".to_owned(),
        "portland" | "pdx" => "PDX".to_owned(),
        "madrid" | "mad" => "MAD".to_owned(),
        "seattle" | "sea" => "SEA".to_owned(),
        "boston" | "bos" => "BOS".to_owned(),
        other => other.to_uppercase().chars().take(4).collect(),
    }
}

fn apply_partial_truncation(payload: &mut Value, ratio: f64) {
    let keep_ratio = (1.0 - ratio.clamp(0.1, 0.9)).clamp(0.1, 0.9);
    if let Value::Object(map) = payload {
        for value in map.values_mut() {
            match value {
                Value::Array(items) if items.len() > 1 => {
                    let keep = ((items.len() as f64) * keep_ratio).floor().max(1.0) as usize;
                    items.truncate(keep);
                }
                Value::String(s) if s.len() > 32 => {
                    let keep_chars =
                        ((s.chars().count() as f64) * keep_ratio).floor().max(8.0) as usize;
                    *s = s.chars().take(keep_chars).collect();
                }
                _ => {}
            }
        }
        map.insert("partial".to_owned(), Value::Bool(true));
        map.insert("truncated".to_owned(), Value::Bool(true));
    }
}

fn apply_stale_version(payload: &mut Value, lag: u64) {
    if let Value::Object(map) = payload {
        let current = map
            .get("source_version")
            .and_then(Value::as_str)
            .and_then(|s| s.strip_prefix('v'))
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(1);
        let stale = current.saturating_sub(lag.max(1));
        map.insert(
            "source_version".to_owned(),
            Value::String(format!("v{stale}")),
        );
        map.insert("stale".to_owned(), Value::Bool(true));
    }
}

fn summarize_payload(payload: &Value, is_error: bool) -> String {
    if is_error {
        return payload
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("structured_error")
            .to_owned();
    }
    let serialized = payload.to_string();
    if serialized.len() <= 160 {
        serialized
    } else {
        let mut s: String = serialized.chars().take(157).collect();
        s.push_str("...");
        s
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Number(f64),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Percent,
    LParen,
    RParen,
}

fn tokenize_expression(input: &str) -> Result<Vec<Token>, String> {
    if input.len() > 512 {
        return Err("expression exceeds maximum length (512 bytes)".to_owned());
    }
    let bytes = input.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || b == b'.' {
            let start = i;
            let mut dots = 0usize;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                if bytes[i] == b'.' {
                    dots += 1;
                    if dots > 1 {
                        return Err("invalid numeric literal".to_owned());
                    }
                }
                i += 1;
            }
            let raw = &input[start..i];
            let num = raw
                .parse::<f64>()
                .map_err(|_| format!("invalid number '{raw}'"))?;
            if !num.is_finite() {
                return Err("non-finite number".to_owned());
            }
            tokens.push(Token::Number(num));
            continue;
        }
        if b.is_ascii_alphabetic() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                i += 1;
            }
            let word = input[start..i].to_lowercase();
            if word == "of" {
                tokens.push(Token::Star);
                continue;
            }
            return Err(format!("unsupported identifier '{word}'"));
        }
        match b {
            b'+' => {
                tokens.push(Token::Plus);
                i += 1;
            }
            b'-' => {
                tokens.push(Token::Minus);
                i += 1;
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                    tokens.push(Token::Caret);
                    i += 2;
                } else {
                    tokens.push(Token::Star);
                    i += 1;
                }
            }
            b'/' => {
                tokens.push(Token::Slash);
                i += 1;
            }
            b'^' => {
                tokens.push(Token::Caret);
                i += 1;
            }
            b'%' => {
                tokens.push(Token::Percent);
                i += 1;
            }
            b'(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            b')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            other => {
                return Err(format!("unexpected character '{}'", other as char));
            }
        }
    }

    if tokens.is_empty() {
        return Err("empty expression".to_owned());
    }
    Ok(tokens)
}

struct ExprParser {
    tokens: Vec<Token>,
    pos: usize,
    depth: usize,
}

impl ExprParser {
    const MAX_DEPTH: usize = 64;

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_add_sub(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_mul_div()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Plus => {
                    self.bump();
                    let rhs = self.parse_mul_div()?;
                    lhs += rhs;
                }
                Token::Minus => {
                    self.bump();
                    let rhs = self.parse_mul_div()?;
                    lhs -= rhs;
                }
                _ => break,
            }
        }
        if !lhs.is_finite() {
            return Err("arithmetic overflow".to_owned());
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_power()?;
        while let Some(tok) = self.peek() {
            match tok {
                Token::Star => {
                    self.bump();
                    let rhs = self.parse_power()?;
                    lhs *= rhs;
                }
                Token::Slash => {
                    self.bump();
                    let rhs = self.parse_power()?;
                    if rhs == 0.0 {
                        return Err("division by zero".to_owned());
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        if !lhs.is_finite() {
            return Err("arithmetic overflow".to_owned());
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if matches!(self.peek(), Some(Token::Caret)) {
            self.bump();
            if self.depth >= Self::MAX_DEPTH {
                return Err("expression nesting limit exceeded".to_owned());
            }
            self.depth += 1;
            let exp = self.parse_power()?;
            self.depth -= 1;
            if exp.abs() > 1_000.0 {
                return Err("exponent magnitude exceeds safe bound (1000)".to_owned());
            }
            let out = base.powf(exp);
            if !out.is_finite() {
                return Err("non-finite exponentiation result".to_owned());
            }
            return Ok(out);
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        if self.depth >= Self::MAX_DEPTH {
            return Err("expression nesting limit exceeded".to_owned());
        }
        match self.peek() {
            Some(Token::Plus) => {
                self.bump();
                self.depth += 1;
                let v = self.parse_unary()?;
                self.depth -= 1;
                Ok(v)
            }
            Some(Token::Minus) => {
                self.bump();
                self.depth += 1;
                let v = self.parse_unary()?;
                self.depth -= 1;
                Ok(-v)
            }
            _ => self.parse_postfix(),
        }
    }

    fn parse_postfix(&mut self) -> Result<f64, String> {
        let mut val = self.parse_primary()?;
        while matches!(self.peek(), Some(Token::Percent)) {
            self.bump();
            val /= 100.0;
        }
        Ok(val)
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.bump() {
            Some(Token::Number(n)) => Ok(n),
            Some(Token::LParen) => {
                if self.depth >= Self::MAX_DEPTH {
                    return Err("expression nesting limit exceeded".to_owned());
                }
                self.depth += 1;
                let val = self.parse_add_sub()?;
                self.depth -= 1;
                if !matches!(self.bump(), Some(Token::RParen)) {
                    return Err("unclosed parenthesis".to_owned());
                }
                Ok(val)
            }
            Some(other) => Err(format!("unexpected token {other:?}")),
            None => Err("unexpected end of expression".to_owned()),
        }
    }
}

pub fn evaluate_expression(input: &str) -> Result<f64, String> {
    let trimmed = input.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some((pct_raw, base_raw)) = lower
        .split_once("% of ")
        .or_else(|| lower.split_once("%of"))
        && let Ok(pct) = pct_raw.trim().parse::<f64>()
        && let Ok(base) = base_raw
            .trim()
            .trim_start_matches(['$', '€', '£'])
            .parse::<f64>()
    {
        return Ok(round_clean(base * pct / 100.0));
    }
    let tokens = tokenize_expression(input)?;
    let mut parser = ExprParser {
        tokens,
        pos: 0,
        depth: 0,
    };
    let value = parser.parse_add_sub()?;
    if parser.pos != parser.tokens.len() {
        return Err("unexpected trailing tokens".to_owned());
    }
    Ok(round_clean(value))
}

fn round_clean(v: f64) -> f64 {
    let rounded = (v * 1e10).round() / 1e10;
    if rounded == 0.0 { 0.0 } else { rounded }
}

fn format_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        format!("{v}")
    }
}

pub fn convert_units(
    value: f64,
    from_unit: &str,
    to_unit: &str,
) -> Result<(f64, &'static str), String> {
    let from = from_unit.trim().to_lowercase();
    let to = to_unit.trim().to_lowercase();

    if let (Some(f_temp), Some(t_temp)) = (parse_temp_unit(&from), parse_temp_unit(&to)) {
        let celsius = match f_temp {
            TempUnit::C => value,
            TempUnit::F => (value - 32.0) * 5.0 / 9.0,
            TempUnit::K => value - 273.15,
        };
        let converted = match t_temp {
            TempUnit::C => celsius,
            TempUnit::F => celsius * 9.0 / 5.0 + 32.0,
            TempUnit::K => celsius + 273.15,
        };
        return Ok((round_clean(converted), "temperature"));
    }

    let Some((from_cat, from_factor)) = linear_unit(&from) else {
        return Err(format!("unknown unit '{from_unit}'"));
    };
    let Some((to_cat, to_factor)) = linear_unit(&to) else {
        return Err(format!("unknown unit '{to_unit}'"));
    };
    if from_cat != to_cat {
        return Err(format!(
            "incompatible units: '{from_unit}' ({from_cat}) cannot convert to '{to_unit}' ({to_cat})"
        ));
    }
    Ok((round_clean(value * from_factor / to_factor), from_cat))
}

#[derive(Copy, Clone)]
enum TempUnit {
    C,
    F,
    K,
}

fn parse_temp_unit(unit: &str) -> Option<TempUnit> {
    match unit {
        "c" | "°c" | "celsius" => Some(TempUnit::C),
        "f" | "°f" | "fahrenheit" => Some(TempUnit::F),
        "k" | "kelvin" => Some(TempUnit::K),
        _ => None,
    }
}

fn linear_unit(unit: &str) -> Option<(&'static str, f64)> {
    match unit {
        "mm" | "millimeter" | "millimeters" => Some(("length", 0.001)),
        "cm" | "centimeter" | "centimeters" => Some(("length", 0.01)),
        "m" | "meter" | "meters" => Some(("length", 1.0)),
        "km" | "kilometer" | "kilometers" => Some(("length", 1_000.0)),
        "in" | "inch" | "inches" => Some(("length", 0.0254)),
        "ft" | "foot" | "feet" => Some(("length", 0.3048)),
        "yd" | "yard" | "yards" => Some(("length", 0.9144)),
        "mi" | "mile" | "miles" => Some(("length", 1_609.344)),

        "mg" | "milligram" | "milligrams" => Some(("mass", 0.001)),
        "g" | "gram" | "grams" => Some(("mass", 1.0)),
        "kg" | "kilogram" | "kilograms" => Some(("mass", 1_000.0)),
        "oz" | "ounce" | "ounces" => Some(("mass", 28.349_523_125)),
        "lb" | "lbs" | "pound" | "pounds" => Some(("mass", 453.592_37)),

        "ml" | "milliliter" | "milliliters" => Some(("volume", 0.001)),
        "l" | "liter" | "liters" => Some(("volume", 1.0)),
        "fl_oz" | "floz" => Some(("volume", 0.029_573_529_562_5)),
        "cup" | "cups" => Some(("volume", 0.236_588_236_5)),
        "gal" | "gallon" | "gallons" => Some(("volume", 3.785_411_784)),

        "m/s" | "mps" => Some(("speed", 1.0)),
        "km/h" | "kph" => Some(("speed", 1.0 / 3.6)),
        "mph" => Some(("speed", 0.447_04)),
        "kn" | "knot" | "knots" => Some(("speed", 0.514_444)),

        "ms" | "millisecond" | "milliseconds" => Some(("time", 0.001)),
        "s" | "sec" | "second" | "seconds" => Some(("time", 1.0)),
        "min" | "minute" | "minutes" => Some(("time", 60.0)),
        "h" | "hr" | "hour" | "hours" => Some(("time", 3_600.0)),
        "d" | "day" | "days" => Some(("time", 86_400.0)),

        "b" | "byte" | "bytes" => Some(("data", 1.0)),
        "kb" => Some(("data", 1_000.0)),
        "mb" => Some(("data", 1_000_000.0)),
        "gb" => Some(("data", 1_000_000_000.0)),
        "tb" => Some(("data", 1_000_000_000_000.0)),
        "kib" => Some(("data", 1_024.0)),
        "mib" => Some(("data", 1_048_576.0)),
        "gib" => Some(("data", 1_073_741_824.0)),
        _ => None,
    }
}

fn default_calendar_events() -> Vec<CalendarEvent> {
    vec![
        CalendarEvent {
            event_id: "evt-2026-05-12-01".to_owned(),
            title: "Architecture Review".to_owned(),
            start_time: "2026-05-12T15:00:00+01:00".to_owned(),
            end_time: "2026-05-12T15:45:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: vec![
                "alex.chen@acme.example".to_owned(),
                "elena.costa@acme.example".to_owned(),
            ],
            location: Some("Room 4B".to_owned()),
            notes: Some("Review RFC-042 speculative tool latency targets".to_owned()),
            meeting_url: Some("https://meet.acme.example/arch-review".to_owned()),
            idempotency_key: None,
        },
        CalendarEvent {
            event_id: "evt-2026-05-12-02".to_owned(),
            title: "Dinner with Maria".to_owned(),
            start_time: "2026-05-12T19:30:00+01:00".to_owned(),
            end_time: "2026-05-12T21:00:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: vec!["maria.silva@acme.example".to_owned()],
            location: Some("Taberna da Baixa".to_owned()),
            notes: None,
            meeting_url: None,
            idempotency_key: None,
        },
        CalendarEvent {
            event_id: "evt-2026-05-13-01".to_owned(),
            title: "Q3 Roadmap Sync".to_owned(),
            start_time: "2026-05-13T10:30:00+01:00".to_owned(),
            end_time: "2026-05-13T11:15:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: vec![
                "alex.rivera@acme.example".to_owned(),
                "sam.patel@acme.example".to_owned(),
            ],
            location: None,
            notes: Some("Align on Portland offsite dates and Q3 budget".to_owned()),
            meeting_url: Some("https://meet.acme.example/q3-roadmap".to_owned()),
            idempotency_key: None,
        },
        CalendarEvent {
            event_id: "evt-2026-05-14-01".to_owned(),
            title: "Flight TP451 to London".to_owned(),
            start_time: "2026-05-14T08:15:00+01:00".to_owned(),
            end_time: "2026-05-14T11:05:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: Vec::new(),
            location: Some("LIS Terminal 1".to_owned()),
            notes: Some("Booking reference PNR-94XK2".to_owned()),
            meeting_url: None,
            idempotency_key: None,
        },
        CalendarEvent {
            event_id: "evt-2026-05-15-01".to_owned(),
            title: "Vendor Contract Call".to_owned(),
            start_time: "2026-05-15T14:00:00+01:00".to_owned(),
            end_time: "2026-05-15T14:45:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: vec!["alex.morgan@partner.example".to_owned()],
            location: None,
            notes: None,
            meeting_url: Some("https://meet.partner.example/contract".to_owned()),
            idempotency_key: None,
        },
        CalendarEvent {
            event_id: "evt-2026-05-18-01".to_owned(),
            title: "Finance Close Review".to_owned(),
            start_time: "2026-05-18T16:00:00+01:00".to_owned(),
            end_time: "2026-05-18T16:30:00+01:00".to_owned(),
            timezone: "Europe/Lisbon".to_owned(),
            attendees: vec!["david.kim@acme.example".to_owned()],
            location: Some("Room 2C".to_owned()),
            notes: None,
            meeting_url: None,
            idempotency_key: None,
        },
    ]
}

fn default_emails() -> Vec<EmailMessage> {
    let large_digest = (1..=120)
        .map(|i| {
            format!(
                "Section {i:03}: Subsystem latency profile p50={}ms p95={}ms p99={}ms; cache hit ratio {:.1}%; notes on speculative scheduling.\n",
                12 + (i % 25),
                45 + (i % 60),
                110 + (i % 90),
                72.5 + ((i % 20) as f64)
            )
        })
        .collect::<String>();

    vec![
        EmailMessage {
            message_id: "msg-001".to_owned(),
            from: "alex.chen@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Architecture Review prep notes".to_owned(),
            body: "Hi, please skim file-eng-01 before our 15:00 Architecture Review in Room 4B. Focus on p95 overhead.".to_owned(),
            received_at: "2026-05-12T09:10:00Z".to_owned(),
            unread: true,
            thread_id: Some("thr-arch-01".to_owned()),
            attachments: vec!["rfc-042-summary.pdf".to_owned()],
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-002".to_owned(),
            from: "alex.rivera@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Q3 Budget Draft and Portland Offsite".to_owned(),
            body: "Attached the Q3 budget draft ($48,500 allocated for travel). Confirm whether we mean Portland OR or Portland ME.".to_owned(),
            received_at: "2026-05-12T08:40:00Z".to_owned(),
            unread: true,
            thread_id: Some("thr-q3-02".to_owned()),
            attachments: Vec::new(),
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-003".to_owned(),
            from: "bookings@airlines.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Flight TP451 Confirmation (LIS -> LHR)".to_owned(),
            body: "Confirmed: Flight TP451 departing LIS 2026-05-14 08:15, arriving LHR 11:05. Booking ref PNR-94XK2. Seat 12A.".to_owned(),
            received_at: "2026-05-11T17:20:00Z".to_owned(),
            unread: false,
            thread_id: None,
            attachments: vec!["boarding-info.txt".to_owned()],
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-004".to_owned(),
            from: "maria.silva@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Dinner tonight at Taberna da Baixa".to_owned(),
            body: "Still good for 19:30 tonight? Let me know if the weather turns rainy.".to_owned(),
            received_at: "2026-05-12T10:05:00Z".to_owned(),
            unread: true,
            thread_id: Some("thr-dinner-04".to_owned()),
            attachments: Vec::new(),
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-005".to_owned(),
            from: "alex.morgan@partner.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Invoice #4821 and Vendor Contract".to_owned(),
            body: "Following up on Invoice #4821 ($3,240 before 15% partner discount). Ready for Friday's contract call.".to_owned(),
            received_at: "2026-05-11T14:00:00Z".to_owned(),
            unread: false,
            thread_id: Some("thr-vendor-05".to_owned()),
            attachments: vec!["invoice-4821.pdf".to_owned()],
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-006".to_owned(),
            from: "sam.patel@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Springfield customer rollout".to_owned(),
            body: "Customer asked for an on-site visit in Springfield next week; double-check Illinois vs Massachusetts.".to_owned(),
            received_at: "2026-05-10T16:45:00Z".to_owned(),
            unread: false,
            thread_id: None,
            attachments: Vec::new(),
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-007".to_owned(),
            from: "david.kim@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Travel expense policy update".to_owned(),
            body: "Reminder: economy flights under $450 are auto-approved; business class needs director sign-off.".to_owned(),
            received_at: "2026-05-09T11:30:00Z".to_owned(),
            unread: false,
            thread_id: None,
            attachments: Vec::new(),
            idempotency_key: None,
        },
        EmailMessage {
            message_id: "msg-008".to_owned(),
            from: "telemetry-bot@acme.example".to_owned(),
            to: "user@acme.example".to_owned(),
            subject: "Weekly Engineering Latency Digest (Full Report)".to_owned(),
            body: large_digest,
            received_at: "2026-05-12T06:00:00Z".to_owned(),
            unread: true,
            thread_id: Some("thr-digest-08".to_owned()),
            attachments: Vec::new(),
            idempotency_key: None,
        },
    ]
}

fn default_contacts() -> Vec<ContactRecord> {
    vec![
        ContactRecord {
            contact_id: "cnt-alex-chen".to_owned(),
            name: "Alex Chen".to_owned(),
            email: "alex.chen@acme.example".to_owned(),
            phone: Some("+351-912-555-0101".to_owned()),
            role: Some("Principal Engineer".to_owned()),
            organization: Some("Acme Engineering".to_owned()),
            timezone: Some("Europe/Lisbon".to_owned()),
            notes: Some("Lead for Architecture Review and SpecFlow core".to_owned()),
        },
        ContactRecord {
            contact_id: "cnt-alex-rivera".to_owned(),
            name: "Alex Rivera".to_owned(),
            email: "alex.rivera@acme.example".to_owned(),
            phone: None,
            role: Some("Product Manager".to_owned()),
            organization: Some("Acme Product".to_owned()),
            timezone: Some("America/Los_Angeles".to_owned()),
            notes: Some("Owns Q3 roadmap and Portland offsite".to_owned()),
        },
        ContactRecord {
            contact_id: "cnt-alex-morgan".to_owned(),
            name: "Alex Morgan".to_owned(),
            email: "alex.morgan@partner.example".to_owned(),
            phone: Some("+1-415-555-0199".to_owned()),
            role: Some("Account Executive".to_owned()),
            organization: Some("PartnerCo".to_owned()),
            timezone: None,
            notes: None,
        },
        ContactRecord {
            contact_id: "cnt-maria-silva".to_owned(),
            name: "Maria Silva".to_owned(),
            email: "maria.silva@acme.example".to_owned(),
            phone: Some("+351-918-555-0142".to_owned()),
            role: Some("Staff Designer".to_owned()),
            organization: Some("Acme Design".to_owned()),
            timezone: Some("Europe/Lisbon".to_owned()),
            notes: None,
        },
        ContactRecord {
            contact_id: "cnt-sam-patel".to_owned(),
            name: "Sam Patel".to_owned(),
            email: "sam.patel@acme.example".to_owned(),
            phone: Some("+1-312-555-0177".to_owned()),
            role: Some("Solutions Architect".to_owned()),
            organization: Some("Acme Field".to_owned()),
            timezone: Some("America/Chicago".to_owned()),
            notes: None,
        },
        ContactRecord {
            contact_id: "cnt-sam-brooks".to_owned(),
            name: "Sam Brooks".to_owned(),
            email: "sam.brooks@vendor.example".to_owned(),
            phone: None,
            role: Some("Support Lead".to_owned()),
            organization: Some("CloudVendor".to_owned()),
            timezone: Some("Europe/London".to_owned()),
            notes: None,
        },
        ContactRecord {
            contact_id: "cnt-elena-costa".to_owned(),
            name: "Elena Costa".to_owned(),
            email: "elena.costa@acme.example".to_owned(),
            phone: Some("+351-913-555-0166".to_owned()),
            role: Some("Engineering Manager".to_owned()),
            organization: Some("Acme Engineering".to_owned()),
            timezone: Some("Europe/Lisbon".to_owned()),
            notes: None,
        },
        ContactRecord {
            contact_id: "cnt-david-kim".to_owned(),
            name: "David Kim".to_owned(),
            email: "david.kim@acme.example".to_owned(),
            phone: None,
            role: Some("Finance Director".to_owned()),
            organization: Some("Acme Finance".to_owned()),
            timezone: Some("America/New_York".to_owned()),
            notes: Some("Approves Q3 travel and business-class flights".to_owned()),
        },
    ]
}

fn default_files() -> Vec<MockFile> {
    let large_report = (1..=160)
        .map(|i| {
            format!(
                "[ROW {i:03}] variant=G scenario=bench-{i:03} ttf_ms={} tool_wait_ms={} cache_hit={} speculative_dispatch=true\n",
                180 + (i % 70),
                40 + (i % 120),
                i % 3 != 0
            )
        })
        .collect::<String>();

    vec![
        MockFile {
            file_id: "file-eng-01".to_owned(),
            title: "RFC-042 Speculative Tool Execution".to_owned(),
            folder: "engineering".to_owned(),
            updated_at: "2026-05-11T18:30:00Z".to_owned(),
            content: "RFC-042 summary: Read-only MCP tools may run speculatively prior to EOS when confidence >= 0.85. Write tools must prepare locally and require explicit user authorization before commit.".to_owned(),
            tags: vec!["rfc".to_owned(), "architecture".to_owned(), "specflow".to_owned()],
        },
        MockFile {
            file_id: "file-travel-01".to_owned(),
            title: "London Trip Itinerary May 2026".to_owned(),
            folder: "travel".to_owned(),
            updated_at: "2026-05-11T19:00:00Z".to_owned(),
            content: "Outbound: TP451 LIS->LHR 2026-05-14 08:15 (PNR-94XK2). Hotel: Shoreditch House, check-in 14:00. Pack rain jacket for London light rain.".to_owned(),
            tags: vec!["london".to_owned(), "flight".to_owned(), "itinerary".to_owned()],
        },
        MockFile {
            file_id: "file-fin-01".to_owned(),
            title: "Q3 2026 Budget Notes".to_owned(),
            folder: "finance".to_owned(),
            updated_at: "2026-05-12T07:50:00Z".to_owned(),
            content: "Q3 budget allocation: Engineering compute $62,000; Team travel $48,500; PartnerCo software renewal $3,240 less 15% discount ($2,754).".to_owned(),
            tags: vec!["q3".to_owned(), "budget".to_owned(), "finance".to_owned()],
        },
        MockFile {
            file_id: "file-notes-01".to_owned(),
            title: "Weekly Action Items".to_owned(),
            folder: "notes".to_owned(),
            updated_at: "2026-05-12T09:45:00Z".to_owned(),
            content: "1) Confirm dinner with Maria at 19:30. 2) Clarify Portland OR vs ME with Alex Rivera. 3) Review RFC-042 with Alex Chen at 15:00.".to_owned(),
            tags: vec!["todo".to_owned(), "notes".to_owned()],
        },
        MockFile {
            file_id: "file-notes-02".to_owned(),
            title: "Hardware Upgrade Wishlist".to_owned(),
            folder: "notes".to_owned(),
            updated_at: "2026-05-08T15:10:00Z".to_owned(),
            content: "Looking for noise-canceling headphones under $300 and a compact USB-C hub for London travel.".to_owned(),
            tags: vec!["hardware".to_owned(), "shopping".to_owned()],
        },
        MockFile {
            file_id: "file-eng-large".to_owned(),
            title: "Latency Benchmark Raw Log".to_owned(),
            folder: "engineering".to_owned(),
            updated_at: "2026-05-12T05:30:00Z".to_owned(),
            content: large_report,
            tags: vec!["benchmark".to_owned(), "large".to_owned(), "telemetry".to_owned()],
        },
    ]
}

fn default_products() -> Vec<ProductRecord> {
    vec![
        ProductRecord {
            product_id: "prod-aud-01".to_owned(),
            name: "QuietWave ANC Headphones".to_owned(),
            category: "audio".to_owned(),
            price_usd: 249.0,
            in_stock: true,
            description: "Wireless over-ear active noise-canceling headphones with 35h battery and multipoint Bluetooth.".to_owned(),
            rating: Some(4.7),
            discount_pct: Some(10),
        },
        ProductRecord {
            product_id: "prod-aud-02".to_owned(),
            name: "StudioPod USB-C Microphone".to_owned(),
            category: "audio".to_owned(),
            price_usd: 129.0,
            in_stock: true,
            description: "Cardioid condenser desk microphone with hardware mute for voice meetings.".to_owned(),
            rating: Some(4.5),
            discount_pct: None,
        },
        ProductRecord {
            product_id: "prod-aud-03".to_owned(),
            name: "Apex Pro Reference Headphones".to_owned(),
            category: "audio".to_owned(),
            price_usd: 429.0,
            in_stock: false,
            description: "Open-back studio reference headphones with planar magnetic drivers.".to_owned(),
            rating: Some(4.9),
            discount_pct: None,
        },
        ProductRecord {
            product_id: "prod-elec-01".to_owned(),
            name: "DockMini 7-in-1 USB-C Hub".to_owned(),
            category: "electronics".to_owned(),
            price_usd: 54.0,
            in_stock: true,
            description: "Compact aluminum USB-C hub with 4K HDMI, 100W PD passthrough, and Ethernet.".to_owned(),
            rating: Some(4.6),
            discount_pct: Some(15),
        },
        ProductRecord {
            product_id: "prod-elec-02".to_owned(),
            name: "UltraWide 34-inch 144Hz Monitor".to_owned(),
            category: "electronics".to_owned(),
            price_usd: 599.0,
            in_stock: true,
            description: "Curved IPS ultrawide productivity monitor with USB-C single-cable docking.".to_owned(),
            rating: Some(4.8),
            discount_pct: None,
        },
        ProductRecord {
            product_id: "prod-off-01".to_owned(),
            name: "TactileKey 75% Mechanical Keyboard".to_owned(),
            category: "office".to_owned(),
            price_usd: 139.0,
            in_stock: true,
            description: "Hot-swappable low-profile mechanical keyboard with silent tactile switches.".to_owned(),
            rating: Some(4.6),
            discount_pct: None,
        },
        ProductRecord {
            product_id: "prod-off-02".to_owned(),
            name: "ErgoLift Standing Desk Converter".to_owned(),
            category: "office".to_owned(),
            price_usd: 189.0,
            in_stock: false,
            description: "Dual-tier gas-spring standing desk converter for home offices.".to_owned(),
            rating: None,
            discount_pct: Some(5),
        },
        ProductRecord {
            product_id: "prod-trv-01".to_owned(),
            name: "AeroPack 28L Carry-On Backpack".to_owned(),
            category: "travel".to_owned(),
            price_usd: 165.0,
            in_stock: true,
            description: "Weather-resistant carry-on backpack with 16-inch laptop compartment and luggage pass-through.".to_owned(),
            rating: Some(4.8),
            discount_pct: None,
        },
        ProductRecord {
            product_id: "prod-trv-02".to_owned(),
            name: "VoltGlobe 65W GaN Travel Adapter".to_owned(),
            category: "travel".to_owned(),
            price_usd: 49.0,
            in_stock: true,
            description: "Universal EU/UK/US GaN travel charger with dual USB-C ports.".to_owned(),
            rating: Some(4.4),
            discount_pct: None,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calc_evaluator_handles_arithmetic_percentages_and_errors() {
        assert_eq!(evaluate_expression("2 + 3 * 4").unwrap(), 14.0);
        assert_eq!(evaluate_expression("(2 + 3) * 4").unwrap(), 20.0);
        assert_eq!(evaluate_expression("15% of 200").unwrap(), 30.0);
        assert_eq!(evaluate_expression("3240 * (1 - 15%)").unwrap(), 2754.0);
        assert_eq!(evaluate_expression("-5 + 2^3").unwrap(), 3.0);
        assert!(evaluate_expression("10 / 0").is_err());
        assert!(evaluate_expression("2 ^ 5000").is_err());
        assert!(evaluate_expression("1 + (2 * 3").is_err());
    }

    #[test]
    fn unit_converter_handles_temperature_and_linear_units() {
        assert_eq!(convert_units(0.0, "c", "f").unwrap().0, 32.0);
        assert_eq!(
            convert_units(212.0, "fahrenheit", "celsius").unwrap().0,
            100.0
        );
        assert_eq!(convert_units(10.0, "km", "m").unwrap().0, 10_000.0);
        assert_eq!(convert_units(1.0, "gib", "mib").unwrap().0, 1_024.0);
        assert!(convert_units(5.0, "kg", "km").is_err());
    }
}
