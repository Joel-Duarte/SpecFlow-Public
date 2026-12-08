use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::Arc;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::Response;
use rmcp::handler::server::ServerHandler;
use rmcp::transport::streamable_http_server::session::local::LocalSessionManager;
use rmcp::transport::streamable_http_server::{StreamableHttpServerConfig, StreamableHttpService};
use specflow_core::error::{Result, SpecflowError};
use tokio::net::TcpListener;
use tokio::sync::oneshot;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpBindConfig {
    pub bind_addr: SocketAddr,
    pub endpoint_path: String,
    pub bearer_token: Option<String>,
}

impl Default for HttpBindConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 8787),
            endpoint_path: "/mcp".to_owned(),
            bearer_token: None,
        }
    }
}

impl HttpBindConfig {
    pub fn loopback_ephemeral() -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            ..Self::default()
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.endpoint_path.starts_with('/') {
            return Err(SpecflowError::InvalidConfig(format!(
                "endpoint_path '{}' must start with '/'",
                self.endpoint_path
            )));
        }
        if !self.bind_addr.ip().is_loopback() {
            return Err(SpecflowError::InvalidConfig(format!(
                "research alpha restricts HTTP MCP bind address '{}' to loopback for single-user deployment",
                self.bind_addr
            )));
        }
        Ok(())
    }
}

pub async fn serve_stdio<S>(server: S) -> Result<()>
where
    S: ServerHandler + Send + 'static,
{
    let running = rmcp::serve_server(server, rmcp::transport::stdio())
        .await
        .map_err(|err| SpecflowError::Unavailable(format!("stdio server failed: {err}")))?;
    running
        .waiting()
        .await
        .map_err(|err| SpecflowError::Unavailable(format!("stdio server task failed: {err}")))?;
    Ok(())
}

pub fn build_http_router<S>(
    server_factory: impl Fn() -> std::io::Result<S> + Send + Sync + 'static,
    config: &HttpBindConfig,
) -> Result<Router>
where
    S: ServerHandler + Send + 'static,
{
    config.validate()?;
    let service = StreamableHttpService::new(
        server_factory,
        Arc::new(LocalSessionManager::default()),
        StreamableHttpServerConfig::default(),
    );
    let mut router = Router::new().nest_service(&config.endpoint_path, service);

    if let Some(token) = config.bearer_token.clone() {
        let expected = Arc::new(format!("Bearer {token}"));
        router = router.layer(middleware::from_fn(
            move |req: Request<Body>, next: Next| {
                let expected = Arc::clone(&expected);
                async move {
                    let authorized = req
                        .headers()
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v == expected.as_str());
                    if authorized {
                        next.run(req).await
                    } else {
                        Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .body(Body::from("unauthorized"))
                            .unwrap_or_else(|_| Response::new(Body::empty()))
                    }
                }
            },
        ));
    }

    Ok(router)
}

pub struct RunningHttpServer {
    pub addr: SocketAddr,
    pub endpoint_url: String,
    cancel_http: Option<Box<dyn FnOnce() + Send>>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    handle: tokio::task::JoinHandle<Result<()>>,
}

impl RunningHttpServer {
    pub async fn shutdown(mut self) -> Result<()> {
        if let Some(cancel) = self.cancel_http.take() {
            cancel();
        }
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        self.handle
            .await
            .map_err(|err| SpecflowError::Unavailable(format!("http server join error: {err}")))?
    }
}

pub async fn spawn_http_server<S>(server: S, config: HttpBindConfig) -> Result<RunningHttpServer>
where
    S: ServerHandler + Clone + Send + Sync + 'static,
{
    config.validate()?;
    let http_cfg = StreamableHttpServerConfig::default();
    let cancel_token = http_cfg.cancellation_token.clone();
    let service = StreamableHttpService::new(
        move || Ok(server.clone()),
        Arc::new(LocalSessionManager::default()),
        http_cfg,
    );
    let mut router = Router::new().nest_service(&config.endpoint_path, service);
    if let Some(token) = config.bearer_token.clone() {
        let expected = Arc::new(format!("Bearer {token}"));
        router = router.layer(middleware::from_fn(
            move |req: Request<Body>, next: Next| {
                let expected = Arc::clone(&expected);
                async move {
                    let authorized = req
                        .headers()
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .is_some_and(|v| v == expected.as_str());
                    if authorized {
                        next.run(req).await
                    } else {
                        Response::builder()
                            .status(StatusCode::UNAUTHORIZED)
                            .body(Body::from("unauthorized"))
                            .unwrap_or_else(|_| Response::new(Body::empty()))
                    }
                }
            },
        ));
    }

    let listener = TcpListener::bind(config.bind_addr).await.map_err(|err| {
        SpecflowError::Unavailable(format!(
            "failed to bind HTTP MCP server on {}: {err}",
            config.bind_addr
        ))
    })?;
    let addr = listener
        .local_addr()
        .map_err(|err| SpecflowError::Unavailable(format!("failed to read local_addr: {err}")))?;
    let endpoint_url = format!("http://{addr}{}", config.endpoint_path);

    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        axum::serve(listener, router)
            .with_graceful_shutdown(async {
                let _ = shutdown_rx.await;
            })
            .await
            .map_err(|err| SpecflowError::Unavailable(format!("axum serve error: {err}")))
    });

    Ok(RunningHttpServer {
        addr,
        endpoint_url,
        cancel_http: Some(Box::new(move || cancel_token.cancel())),
        shutdown_tx: Some(shutdown_tx),
        handle,
    })
}
