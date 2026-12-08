use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use reqwest::header::{HeaderName, HeaderValue};
use rmcp::handler::client::ClientHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientCapabilities, ClientConfig, ContentBlock,
    Implementation, ReadResourceRequestParams, ResourceContents, Tool,
};
use rmcp::service::{NotificationContext, Peer, RoleClient, RunningService, ServiceError};
use rmcp::transport::streamable_http_client::{
    StreamableHttpClientTransport, StreamableHttpClientTransportConfig,
};
use rmcp::transport::{IntoTransport, TokioChildProcess};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use specflow_core::clock::{Clock, SystemClock};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::traits::{BoxFuture, ToolExecutor};
use specflow_core::types::{
    CanonicalArgs, SchemaVersion, SourceVersion, ToolCallOrigin, ToolCallRequest, ToolCallResponse,
    ToolId, ToolSchema, ToolSpec, TurnRef, UpstreamId, hex_encode,
};
use tokio::process::Command;
use tokio::sync::RwLock;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StdioUpstreamConfig {
    pub command: String,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HttpUpstreamConfig {
    pub uri: String,
    pub bearer_token: Option<String>,
    pub headers: BTreeMap<String, String>,
    pub connect_timeout_ms: u64,
    pub request_timeout_ms: u64,
}

impl HttpUpstreamConfig {
    pub fn new(uri: impl Into<String>) -> Self {
        Self {
            uri: uri.into(),
            bearer_token: None,
            headers: BTreeMap::new(),
            connect_timeout_ms: 5_000,
            request_timeout_ms: 30_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum UpstreamTransportConfig {
    Stdio(StdioUpstreamConfig),
    StreamableHttp(HttpUpstreamConfig),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpstreamResource {
    pub uri: String,
    pub name: String,
    pub mime_type: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpstreamResourceContent {
    pub uri: String,
    pub mime_type: Option<String>,
    pub text: Option<String>,
    pub blob_base64: Option<String>,
}

struct CachedCatalog {
    specs: Vec<ToolSpec>,
    raw_names: BTreeMap<ToolId, String>,
    schema_versions: BTreeMap<ToolId, SchemaVersion>,
    fingerprint: String,
}

#[derive(Clone)]
struct UpstreamClientHandler {
    catalog_generation: Arc<AtomicU64>,
    cache: Arc<RwLock<Option<CachedCatalog>>>,
}

impl ClientHandler for UpstreamClientHandler {
    fn get_info(&self) -> ClientConfig {
        ClientConfig::new(
            ClientCapabilities::default(),
            Implementation::new("specflow-mcp-client", env!("CARGO_PKG_VERSION")),
        )
    }

    async fn on_tool_list_changed(&self, _context: NotificationContext<RoleClient>) {
        self.catalog_generation.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.cache.write().await;
        *guard = None;
    }
}

pub struct McpUpstreamClient {
    upstream: UpstreamId,
    namespace_tools: bool,
    clock: Arc<dyn Clock>,
    catalog_generation: Arc<AtomicU64>,
    cache: Arc<RwLock<Option<CachedCatalog>>>,
    service: Arc<RunningService<RoleClient, UpstreamClientHandler>>,
}

impl McpUpstreamClient {
    pub async fn connect(
        upstream: UpstreamId,
        config: UpstreamTransportConfig,
        namespace_tools: bool,
    ) -> Result<Self> {
        match config {
            UpstreamTransportConfig::Stdio(cfg) => {
                Self::connect_stdio(upstream, cfg, namespace_tools, Arc::new(SystemClock::new()))
                    .await
            }
            UpstreamTransportConfig::StreamableHttp(cfg) => {
                Self::connect_http(upstream, cfg, namespace_tools, Arc::new(SystemClock::new()))
                    .await
            }
        }
    }

    pub async fn connect_stdio(
        upstream: UpstreamId,
        config: StdioUpstreamConfig,
        namespace_tools: bool,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        if config.command.trim().is_empty() {
            return Err(SpecflowError::InvalidConfig(
                "stdio upstream command must not be empty".to_owned(),
            ));
        }
        let mut cmd = Command::new(&config.command);
        cmd.args(&config.args);
        cmd.envs(&config.env);
        let transport = TokioChildProcess::new(cmd).map_err(|err| {
            SpecflowError::Unavailable(format!("failed to spawn stdio upstream: {err}"))
        })?;
        Self::connect_transport(upstream, transport, namespace_tools, clock).await
    }

    pub async fn connect_http(
        upstream: UpstreamId,
        config: HttpUpstreamConfig,
        namespace_tools: bool,
        clock: Arc<dyn Clock>,
    ) -> Result<Self> {
        if config.uri.trim().is_empty() {
            return Err(SpecflowError::InvalidConfig(
                "streamable HTTP upstream uri must not be empty".to_owned(),
            ));
        }

        let http_client = reqwest::Client::builder()
            .connect_timeout(Duration::from_millis(config.connect_timeout_ms.max(100)))
            .timeout(Duration::from_millis(config.request_timeout_ms.max(100)))
            .build()
            .map_err(|err| {
                SpecflowError::InvalidConfig(format!("failed to build reqwest client: {err}"))
            })?;

        let mut transport_cfg = StreamableHttpClientTransportConfig::with_uri(config.uri);
        if let Some(token) = config.bearer_token {
            transport_cfg.auth_header = Some(token);
        }
        let mut custom_headers = HashMap::new();
        for (name, value) in config.headers {
            let header_name = HeaderName::from_bytes(name.as_bytes()).map_err(|err| {
                SpecflowError::InvalidConfig(format!("invalid header name '{name}': {err}"))
            })?;
            let header_value = HeaderValue::from_str(&value).map_err(|err| {
                SpecflowError::InvalidConfig(format!("invalid header value for '{name}': {err}"))
            })?;
            custom_headers.insert(header_name, header_value);
        }
        transport_cfg.custom_headers = custom_headers;

        let transport = StreamableHttpClientTransport::with_client(http_client, transport_cfg);
        Self::connect_transport(upstream, transport, namespace_tools, clock).await
    }

    pub async fn connect_transport<T, E, A>(
        upstream: UpstreamId,
        transport: T,
        namespace_tools: bool,
        clock: Arc<dyn Clock>,
    ) -> Result<Self>
    where
        T: IntoTransport<RoleClient, E, A>,
        E: std::error::Error + Send + Sync + 'static,
    {
        let catalog_generation = Arc::new(AtomicU64::new(1));
        let cache = Arc::new(RwLock::new(None));
        let handler = UpstreamClientHandler {
            catalog_generation: Arc::clone(&catalog_generation),
            cache: Arc::clone(&cache),
        };
        let service = rmcp::serve_client(handler, transport)
            .await
            .map_err(|err| {
                SpecflowError::Unavailable(format!("mcp client initialize failed: {err}"))
            })?;

        Ok(Self {
            upstream,
            namespace_tools,
            clock,
            catalog_generation,
            cache,
            service: Arc::new(service),
        })
    }

    pub fn upstream_id(&self) -> &UpstreamId {
        &self.upstream
    }

    pub fn catalog_version(&self) -> u64 {
        self.catalog_generation.load(Ordering::Acquire)
    }

    pub async fn invalidate_catalog(&self) {
        self.catalog_generation.fetch_add(1, Ordering::AcqRel);
        let mut guard = self.cache.write().await;
        *guard = None;
    }

    pub fn peer(&self) -> &Peer<RoleClient> {
        self.service.peer()
    }

    pub async fn refresh_tools(&self) -> Result<Vec<ToolSpec>> {
        let raw_tools = self
            .service
            .peer()
            .list_all_tools()
            .await
            .map_err(map_service_error)?;

        let catalog = self.build_catalog(&raw_tools)?;
        let specs = catalog.specs.clone();

        let mut guard = self.cache.write().await;
        if let Some(prev) = guard.as_ref()
            && prev.fingerprint != catalog.fingerprint
        {
            self.catalog_generation.fetch_add(1, Ordering::AcqRel);
        }
        *guard = Some(catalog);
        Ok(specs)
    }

    pub async fn list_resources(&self) -> Result<Vec<UpstreamResource>> {
        let resources = self
            .service
            .peer()
            .list_all_resources()
            .await
            .map_err(map_service_error)?;
        Ok(resources
            .into_iter()
            .map(|r| UpstreamResource {
                uri: r.uri,
                name: r.name,
                mime_type: r.mime_type,
                description: r.description,
            })
            .collect())
    }

    pub async fn read_resource(&self, uri: &str) -> Result<Vec<UpstreamResourceContent>> {
        let result = self
            .service
            .peer()
            .read_resource(ReadResourceRequestParams::new(uri.to_owned()))
            .await
            .map_err(map_service_error)?;

        Ok(result
            .contents
            .into_iter()
            .filter_map(|content| match content {
                ResourceContents::TextResourceContents {
                    uri,
                    mime_type,
                    text,
                    ..
                } => Some(UpstreamResourceContent {
                    uri,
                    mime_type,
                    text: Some(text),
                    blob_base64: None,
                }),
                ResourceContents::BlobResourceContents {
                    uri,
                    mime_type,
                    blob,
                    ..
                } => Some(UpstreamResourceContent {
                    uri,
                    mime_type,
                    text: None,
                    blob_base64: Some(blob),
                }),
                _ => None,
            })
            .collect())
    }

    fn build_catalog(&self, tools: &[Tool]) -> Result<CachedCatalog> {
        let mut specs = Vec::with_capacity(tools.len());
        let mut raw_names = BTreeMap::new();
        let mut schema_versions = BTreeMap::new();
        let mut catalog_hasher = Sha256::new();

        for tool in tools {
            let raw_name = tool.name.to_string();
            let tool_id = self.namespaced_tool_id(&raw_name);
            let input_schema = Value::Object(tool.input_schema.as_ref().clone());
            let output_schema = tool
                .output_schema
                .as_ref()
                .map(|s| Value::Object(s.as_ref().clone()));

            let schema_version = compute_schema_version(&raw_name, &input_schema, &output_schema)?;
            catalog_hasher.update(tool_id.as_str().as_bytes());
            catalog_hasher.update([0u8]);
            catalog_hasher.update(schema_version.as_str().as_bytes());
            catalog_hasher.update([0u8]);

            raw_names.insert(tool_id.clone(), raw_name.clone());
            schema_versions.insert(tool_id.clone(), schema_version.clone());

            specs.push(ToolSpec {
                id: tool_id,
                upstream: self.upstream.clone(),
                name: raw_name,
                description: tool.description.as_deref().unwrap_or_default().to_owned(),
                schema: ToolSchema {
                    version: schema_version,
                    input_schema,
                    output_schema,
                },
                required_scopes: BTreeSet::new(),
            });
        }

        Ok(CachedCatalog {
            specs,
            raw_names,
            schema_versions,
            fingerprint: hex_encode(&catalog_hasher.finalize()),
        })
    }

    fn namespaced_tool_id(&self, raw_name: &str) -> ToolId {
        if !self.namespace_tools {
            return ToolId::new(raw_name);
        }
        let prefix = format!("{}.", self.upstream.as_str());
        if raw_name.starts_with(&prefix) {
            ToolId::new(raw_name)
        } else {
            ToolId::new(format!("{prefix}{raw_name}"))
        }
    }

    async fn resolve_tool(&self, tool_id: &ToolId) -> Result<(String, SchemaVersion)> {
        if let Some(guard) = self.cache.read().await.as_ref()
            && let Some(raw) = guard.raw_names.get(tool_id)
        {
            let version = guard
                .schema_versions
                .get(tool_id)
                .cloned()
                .unwrap_or_else(|| SchemaVersion::new("unknown"));
            return Ok((raw.clone(), version));
        }

        let _ = self.refresh_tools().await?;
        if let Some(guard) = self.cache.read().await.as_ref()
            && let Some(raw) = guard.raw_names.get(tool_id)
        {
            let version = guard
                .schema_versions
                .get(tool_id)
                .cloned()
                .unwrap_or_else(|| SchemaVersion::new("unknown"));
            return Ok((raw.clone(), version));
        }

        let prefix = format!("{}.", self.upstream.as_str());
        let fallback_name = tool_id
            .as_str()
            .strip_prefix(&prefix)
            .unwrap_or(tool_id.as_str())
            .to_owned();
        Ok((fallback_name, SchemaVersion::new("unlisted")))
    }
}

impl ToolExecutor for McpUpstreamClient {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
        Box::pin(async move {
            if let Some(guard) = self.cache.read().await.as_ref() {
                return Ok(guard.specs.clone());
            }
            self.refresh_tools().await
        })
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
        Box::pin(async move {
            let (raw_name, schema_version) = self.resolve_tool(&req.tool).await?;
            let args_value = req.args.to_value()?;
            let arguments = match args_value {
                Value::Object(map) => Some(map),
                Value::Null => None,
                other => {
                    return Err(SpecflowError::InvalidSchema(format!(
                        "tool arguments must be a JSON object, got {other}"
                    )));
                }
            };

            let mut params = CallToolRequestParams::new(raw_name);
            if let Some(map) = arguments {
                params = params.with_arguments(map);
            }

            let call_result = self
                .service
                .peer()
                .call_tool(params)
                .await
                .map_err(map_service_error)?;

            let observed_at = self.clock.now_wall();
            let observed_mono = self.clock.now_mono();
            let is_error = call_result.is_error.unwrap_or(false);
            let payload = extract_payload(&call_result);

            Ok(ToolCallResponse {
                tool: req.tool,
                schema_version,
                source_version: SourceVersion::new(format!("cat-{}", self.catalog_version())),
                payload,
                is_error,
                observed_at,
                observed_mono,
                origin: ToolCallOrigin::Upstream,
            })
        })
    }

    fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
        Box::pin(async {})
    }

    fn health(&self) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            let _ = self
                .service
                .peer()
                .list_tools(None)
                .await
                .map_err(map_service_error)?;
            Ok(())
        })
    }
}

fn compute_schema_version(
    name: &str,
    input_schema: &Value,
    output_schema: &Option<Value>,
) -> Result<SchemaVersion> {
    let canonical_in = CanonicalArgs::from_value(input_schema)?;
    let mut hasher = Sha256::new();
    hasher.update(name.as_bytes());
    hasher.update([0u8]);
    hasher.update(canonical_in.as_bytes());
    if let Some(out) = output_schema {
        hasher.update([0u8]);
        let canonical_out = CanonicalArgs::from_value(out)?;
        hasher.update(canonical_out.as_bytes());
    }
    let digest = hex_encode(&hasher.finalize());
    Ok(SchemaVersion::new(format!("sha256:{}", &digest[..16])))
}

fn extract_payload(result: &CallToolResult) -> Value {
    if let Some(structured) = &result.structured_content {
        return structured.clone();
    }
    if result.content.len() == 1
        && let Some(text) = result.content[0].as_text()
    {
        if let Ok(parsed) = serde_json::from_str::<Value>(&text.text) {
            return parsed;
        }
        return Value::String(text.text.clone());
    }
    let blocks: Vec<Value> = result
        .content
        .iter()
        .map(|block| match block {
            ContentBlock::Text(t) => json!({ "type": "text", "text": t.text }),
            other => serde_json::to_value(other).unwrap_or(Value::Null),
        })
        .collect();
    Value::Object(Map::from_iter([(
        "content".to_owned(),
        Value::Array(blocks),
    )]))
}

fn map_service_error(err: ServiceError) -> SpecflowError {
    match err {
        ServiceError::McpError(data) => {
            SpecflowError::Protocol(format!("mcp error ({}): {}", data.code.0, data.message))
        }
        ServiceError::Timeout { timeout } => {
            SpecflowError::Timeout(format!("upstream mcp call timed out after {timeout:?}"))
        }
        ServiceError::Cancelled { reason } => SpecflowError::Cancelled(
            reason.unwrap_or_else(|| "upstream mcp call cancelled".to_owned()),
        ),
        ServiceError::TransportClosed => {
            SpecflowError::Unavailable("upstream mcp transport closed".to_owned())
        }
        other => SpecflowError::Unavailable(format!("upstream mcp error: {other}")),
    }
}
