pub mod client;
pub mod fault_proxy;
pub mod faults;
pub mod mock_server;
pub mod mock_services;
pub mod server;
pub mod transport;

pub use client::{
    HttpUpstreamConfig, McpUpstreamClient, StdioUpstreamConfig, UpstreamResource,
    UpstreamResourceContent, UpstreamTransportConfig,
};
pub use fault_proxy::{
    FaultProxyConfig, LoopbackFaultProxy, ProxyControlHandle, ProxyDirection, ProxyFaultMode,
    ProxyStats, UnavailableWindowRequest,
};
pub use faults::{
    CorrelatedFaultGroup, DeterministicRng, FaultCallKey, FaultDecision, FaultKind, FaultProfile,
    FaultRule, LatencyDecision, LatencyProfile,
};
pub use mock_server::{CommittedEmail, MockMcpServer, MockServerConfig, MockToolConfig};
pub use mock_services::{
    AdminAckResponse, AdminMutateRequest, AdminResetRequest, AuditLogEntry, AuditLogResponse,
    CalendarEvent, ContactRecord, EmailMessage, MockFile, ProductRecord, StatefulMockMcpServer,
    WeatherOverride, WorldStateSnapshot,
};
pub use server::{
    GatewayToolHandler, IdentityMapper, SessionIdentityMapper, SpecflowMcpServer,
    StaticIdentityMapper, ToolExecutorGatewayAdapter, UpstreamGatewayAdapter,
};
pub use specflow_core;
pub use transport::{
    HttpBindConfig, RunningHttpServer, build_http_router, serve_stdio, spawn_http_server,
};
