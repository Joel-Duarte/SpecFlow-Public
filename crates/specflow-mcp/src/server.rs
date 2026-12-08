use std::collections::BTreeMap;
use std::sync::Arc;

use rmcp::ErrorData as McpError;
use rmcp::handler::server::ServerHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResponse, CallToolResult, ListResourcesResult, ListToolsResult,
    PaginatedRequestParams, ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult,
    Resource, ResourceContents, ServerCapabilities, ServerConfig, Tool,
};
use rmcp::service::{RequestContext, RoleServer};
use serde_json::{Map, Value};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::traits::{BoxFuture, ToolExecutor};
use specflow_core::types::{
    AuthContext, CanonicalArgs, SelectedOpOutcome, ToolCallRequest, ToolCallResponse, ToolId,
    ToolSpec, TurnRef,
};

use crate::client::{McpUpstreamClient, UpstreamResource, UpstreamResourceContent};

pub trait GatewayToolHandler: Send + Sync {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>>;
    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>>;

    fn list_resources(&self) -> BoxFuture<'_, Result<Vec<UpstreamResource>>> {
        Box::pin(async { Ok(Vec::new()) })
    }

    fn read_resource(&self, uri: &str) -> BoxFuture<'_, Result<Vec<UpstreamResourceContent>>> {
        let uri = uri.to_owned();
        Box::pin(async move {
            Err(SpecflowError::Unavailable(format!(
                "resource '{uri}' is not available"
            )))
        })
    }

    fn select_prepared(
        &self,
        _turn: &TurnRef,
        _ids: &[String],
        _auth: &AuthContext,
    ) -> BoxFuture<'_, Result<Vec<SelectedOpOutcome>>> {
        Box::pin(async {
            Err(SpecflowError::Unavailable(
                "prepared selector is not supported by this gateway".to_owned(),
            ))
        })
    }
}

pub struct ToolExecutorGatewayAdapter<E> {
    executor: Arc<E>,
}

impl<E: ToolExecutor + 'static> ToolExecutorGatewayAdapter<E> {
    pub fn new(executor: Arc<E>) -> Self {
        Self { executor }
    }
}

impl<E: ToolExecutor + 'static> GatewayToolHandler for ToolExecutorGatewayAdapter<E> {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
        self.executor.list_tools()
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
        self.executor.call(req)
    }
}

pub struct UpstreamGatewayAdapter {
    client: Arc<McpUpstreamClient>,
}

impl UpstreamGatewayAdapter {
    pub fn new(client: Arc<McpUpstreamClient>) -> Self {
        Self { client }
    }
}

impl GatewayToolHandler for UpstreamGatewayAdapter {
    fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
        self.client.list_tools()
    }

    fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
        self.client.call(req)
    }

    fn list_resources(&self) -> BoxFuture<'_, Result<Vec<UpstreamResource>>> {
        Box::pin(async move { self.client.list_resources().await })
    }

    fn read_resource(&self, uri: &str) -> BoxFuture<'_, Result<Vec<UpstreamResourceContent>>> {
        let uri = uri.to_owned();
        Box::pin(async move { self.client.read_resource(&uri).await })
    }
}

pub trait IdentityMapper: Send + Sync {
    fn resolve(&self, session_key: Option<&str>) -> Result<AuthContext>;
}

#[derive(Debug, Clone)]
pub struct StaticIdentityMapper {
    auth: AuthContext,
}

impl StaticIdentityMapper {
    pub fn new(auth: AuthContext) -> Result<Self> {
        if !auth.is_identified() {
            return Err(SpecflowError::InvalidConfig(
                "static identity must have non-empty tenant and principal".to_owned(),
            ));
        }
        Ok(Self { auth })
    }
}

impl IdentityMapper for StaticIdentityMapper {
    fn resolve(&self, _session_key: Option<&str>) -> Result<AuthContext> {
        if !self.auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "unidentified static principal".to_owned(),
            ));
        }
        Ok(self.auth.clone())
    }
}

#[derive(Debug, Clone, Default)]
pub struct SessionIdentityMapper {
    sessions: BTreeMap<String, AuthContext>,
}

impl SessionIdentityMapper {
    pub fn new(sessions: BTreeMap<String, AuthContext>) -> Self {
        Self { sessions }
    }

    pub fn insert(&mut self, session_key: impl Into<String>, auth: AuthContext) {
        self.sessions.insert(session_key.into(), auth);
    }
}

impl IdentityMapper for SessionIdentityMapper {
    fn resolve(&self, session_key: Option<&str>) -> Result<AuthContext> {
        let Some(key) = session_key else {
            return Err(SpecflowError::Unauthorized(
                "missing session identity mapping".to_owned(),
            ));
        };
        let Some(auth) = self.sessions.get(key) else {
            return Err(SpecflowError::Unauthorized(format!(
                "unmapped session identity '{key}'"
            )));
        };
        if !auth.is_identified() {
            return Err(SpecflowError::Unauthorized(format!(
                "incomplete principal identity for session '{key}'"
            )));
        }
        Ok(auth.clone())
    }
}

#[derive(Clone)]
pub struct SpecflowMcpServer {
    handler: Arc<dyn GatewayToolHandler>,
    identity: Arc<dyn IdentityMapper>,
    expose_resources: bool,
    expose_prepared_selector: bool,
}

impl SpecflowMcpServer {
    pub fn new(
        handler: Arc<dyn GatewayToolHandler>,
        identity: Arc<dyn IdentityMapper>,
        expose_resources: bool,
    ) -> Self {
        Self {
            handler,
            identity,
            expose_resources,
            expose_prepared_selector: false,
        }
    }

    pub fn with_prepared_selector(mut self, enabled: bool) -> Self {
        self.expose_prepared_selector = enabled;
        self
    }
}

impl ServerHandler for SpecflowMcpServer {
    fn get_info(&self) -> ServerConfig {
        let caps = if self.expose_resources {
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build()
        } else {
            ServerCapabilities::builder().enable_tools().build()
        };
        ServerConfig::new(caps)
    }

    async fn list_tools(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListToolsResult, McpError> {
        let specs = self
            .handler
            .list_tools()
            .await
            .map_err(map_specflow_error)?;
        let mut tools: Vec<Tool> = specs
            .into_iter()
            .filter(|spec| !spec.id.as_str().starts_with("specflow.internal."))
            .map(tool_spec_to_rmcp)
            .collect();
        if self.expose_prepared_selector {
            let schema = serde_json::json!({
                "type": "object",
                "properties": {
                    "ids": {
                        "type": "array",
                        "items": { "type": "string" }
                    }
                },
                "required": ["ids"]
            });
            let input_map = schema.as_object().cloned().unwrap_or_default();
            tools.push(Tool::new(
                "specflow.select_prepared",
                "Select one or more prepared operations by compact ID (e.g. p1, p2).",
                Arc::new(input_map),
            ));
        }
        Ok(ListToolsResult::with_all_items(tools))
    }

    async fn call_tool(
        &self,
        request: CallToolRequestParams,
        context: RequestContext<RoleServer>,
    ) -> std::result::Result<CallToolResponse, McpError> {
        let auth = self.identity.resolve(None).map_err(map_specflow_error)?;
        if !auth.is_identified() {
            return Err(McpError::invalid_request(
                "unauthorized: missing principal identity",
                None,
            ));
        }

        let args_value = Value::Object(request.arguments.unwrap_or_default());
        let canonical_args = CanonicalArgs::from_value(&args_value).map_err(map_specflow_error)?;

        let turn = request
            .meta
            .as_ref()
            .unwrap_or(&context.meta)
            .get("specflow.dev/turn")
            .and_then(|value| serde_json::from_value::<TurnRef>(value.clone()).ok())
            .filter(|turn| !turn.session.as_str().is_empty() && turn.session.as_str().len() <= 128);

        if self.expose_prepared_selector && request.name.as_ref() == "specflow.select_prepared" {
            let Some(turn_ref) = turn else {
                return Err(McpError::invalid_params(
                    "specflow.select_prepared requires _meta['specflow.dev/turn']",
                    None,
                ));
            };
            let Some(obj) = args_value.as_object() else {
                return Err(McpError::invalid_params(
                    "arguments must be an object",
                    None,
                ));
            };
            if obj.keys().any(|k| k != "ids") {
                return Err(McpError::invalid_params(
                    "specflow.select_prepared accepts only 'ids'",
                    None,
                ));
            }
            let Some(arr) = obj.get("ids").and_then(Value::as_array) else {
                return Err(McpError::invalid_params(
                    "missing required array 'ids'",
                    None,
                ));
            };
            let mut ids = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(McpError::invalid_params(
                        "specflow.select_prepared 'ids' must contain only strings",
                        None,
                    ));
                };
                ids.push(s.to_owned());
            }
            let outcomes = self
                .handler
                .select_prepared(&turn_ref, &ids, &auth)
                .await
                .map_err(map_specflow_error)?;
            return Ok(CallToolResult::structured(serde_json::json!({
                "outcomes": outcomes
            }))
            .into());
        }

        let call_req = ToolCallRequest {
            turn,
            auth,
            tool: ToolId::new(request.name.as_ref()),
            args: canonical_args,
            idempotency_key: None,
            deadline: None,
            speculative: false,
        };

        let response = self
            .handler
            .call(call_req)
            .await
            .map_err(map_specflow_error)?;

        let result = if response.is_error {
            CallToolResult::structured_error(response.payload)
        } else {
            CallToolResult::structured(response.payload)
        };
        Ok(result.into())
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ListResourcesResult, McpError> {
        if !self.expose_resources {
            return Err(McpError::method_not_found::<
                rmcp::model::ListResourcesRequestMethod,
            >());
        }
        let resources = self
            .handler
            .list_resources()
            .await
            .map_err(map_specflow_error)?;
        let items = resources
            .into_iter()
            .map(|r| {
                let mut res = Resource::new(r.uri, r.name);
                res.mime_type = r.mime_type;
                res.description = r.description;
                res
            })
            .collect();
        Ok(ListResourcesResult::with_all_items(items))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> std::result::Result<ReadResourceResponse, McpError> {
        if !self.expose_resources {
            return Err(McpError::method_not_found::<
                rmcp::model::ReadResourceRequestMethod,
            >());
        }
        let contents = self
            .handler
            .read_resource(&request.uri)
            .await
            .map_err(map_specflow_error)?;
        let items = contents
            .into_iter()
            .filter_map(|c| {
                if let Some(text) = c.text {
                    let mut rc = ResourceContents::text(text, c.uri);
                    if let ResourceContents::TextResourceContents { mime_type, .. } = &mut rc {
                        *mime_type = c.mime_type;
                    }
                    Some(rc)
                } else {
                    c.blob_base64
                        .map(|blob| ResourceContents::BlobResourceContents {
                            uri: c.uri,
                            mime_type: c.mime_type,
                            blob,
                            meta: None,
                        })
                }
            })
            .collect();
        Ok(ReadResourceResult::new(items).into())
    }
}

fn tool_spec_to_rmcp(spec: ToolSpec) -> Tool {
    let input_map = match spec.schema.input_schema {
        Value::Object(map) => map,
        _ => Map::new(),
    };
    Tool::new(spec.id.0, spec.description, Arc::new(input_map))
}

fn map_specflow_error(err: SpecflowError) -> McpError {
    match err {
        SpecflowError::Unauthorized(msg) => {
            McpError::invalid_request(format!("unauthorized: {msg}"), None)
        }
        SpecflowError::InvalidSchema(msg) => McpError::invalid_params(msg, None),
        SpecflowError::Protocol(msg) => McpError::internal_error(msg, None),
        SpecflowError::Timeout(msg) => McpError::internal_error(format!("timeout: {msg}"), None),
        SpecflowError::Unavailable(msg) => {
            McpError::internal_error(format!("unavailable: {msg}"), None)
        }
        other => McpError::internal_error(other.to_string(), None),
    }
}
