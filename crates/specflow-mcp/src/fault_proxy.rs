use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use specflow_core::error::{Result, SpecflowError};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot, watch};

use crate::faults::DeterministicRng;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProxyDirection {
    ClientToUpstream,
    UpstreamToClient,
    Both,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ProxyFaultMode {
    #[default]
    PassThrough,
    Reset {
        #[serde(default = "default_one")]
        probability: f64,
        #[serde(default = "default_seed")]
        seed: u64,
    },
    MidStreamTruncate {
        after_bytes: usize,
        #[serde(default = "default_direction")]
        direction: ProxyDirection,
    },
    Throttle {
        bytes_per_sec: u64,
        #[serde(default = "default_chunk_bytes")]
        chunk_bytes: usize,
    },
}

fn default_one() -> f64 {
    1.0
}

fn default_seed() -> u64 {
    42
}

fn default_direction() -> ProxyDirection {
    ProxyDirection::UpstreamToClient
}

fn default_chunk_bytes() -> usize {
    1024
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FaultProxyConfig {
    pub bind_addr: SocketAddr,
    pub upstream_addr: SocketAddr,
    #[serde(default)]
    pub mode: ProxyFaultMode,
}

impl FaultProxyConfig {
    pub fn loopback_ephemeral(upstream_addr: SocketAddr) -> Self {
        Self {
            bind_addr: SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 0),
            upstream_addr,
            mode: ProxyFaultMode::PassThrough,
        }
    }

    pub fn validate(&self) -> Result<()> {
        if !self.bind_addr.ip().is_loopback() {
            return Err(SpecflowError::InvalidConfig(format!(
                "fault proxy bind_addr '{}' must be loopback",
                self.bind_addr
            )));
        }
        if !self.upstream_addr.ip().is_loopback() {
            return Err(SpecflowError::InvalidConfig(format!(
                "fault proxy upstream_addr '{}' must be loopback",
                self.upstream_addr
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProxyStats {
    pub connections_accepted: u64,
    pub active_connections: u64,
    pub connections_reset: u64,
    pub connections_truncated: u64,
    pub unavailable_windows: u64,
    pub bytes_client_to_upstream: u64,
    pub bytes_upstream_to_client: u64,
    pub currently_unavailable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnavailableWindowRequest {
    pub duration_ms: u64,
}

struct ProxyMetrics {
    connections_accepted: AtomicU64,
    active_connections: AtomicU64,
    connections_reset: AtomicU64,
    connections_truncated: AtomicU64,
    unavailable_windows: AtomicU64,
    bytes_client_to_upstream: AtomicU64,
    bytes_upstream_to_client: AtomicU64,
    currently_unavailable: AtomicBool,
}

impl ProxyMetrics {
    fn new() -> Self {
        Self {
            connections_accepted: AtomicU64::new(0),
            active_connections: AtomicU64::new(0),
            connections_reset: AtomicU64::new(0),
            connections_truncated: AtomicU64::new(0),
            unavailable_windows: AtomicU64::new(0),
            bytes_client_to_upstream: AtomicU64::new(0),
            bytes_upstream_to_client: AtomicU64::new(0),
            currently_unavailable: AtomicBool::new(false),
        }
    }

    fn snapshot(&self) -> ProxyStats {
        ProxyStats {
            connections_accepted: self.connections_accepted.load(Ordering::Acquire),
            active_connections: self.active_connections.load(Ordering::Acquire),
            connections_reset: self.connections_reset.load(Ordering::Acquire),
            connections_truncated: self.connections_truncated.load(Ordering::Acquire),
            unavailable_windows: self.unavailable_windows.load(Ordering::Acquire),
            bytes_client_to_upstream: self.bytes_client_to_upstream.load(Ordering::Acquire),
            bytes_upstream_to_client: self.bytes_upstream_to_client.load(Ordering::Acquire),
            currently_unavailable: self.currently_unavailable.load(Ordering::Acquire),
        }
    }
}

enum ProxyCommand {
    DropActiveConnections {
        done_tx: Option<oneshot::Sender<()>>,
    },
    UnavailableWindow {
        duration: Duration,
        started_tx: oneshot::Sender<()>,
    },
    Shutdown,
}

#[derive(Clone)]
pub struct ProxyControlHandle {
    mode: Arc<Mutex<ProxyFaultMode>>,
    metrics: Arc<ProxyMetrics>,
    cmd_tx: mpsc::Sender<ProxyCommand>,
}

impl ProxyControlHandle {
    pub fn set_mode(&self, mode: ProxyFaultMode) {
        let should_drop_active = matches!(mode, ProxyFaultMode::Reset { .. });
        *self.mode.lock().expect("proxy mode lock poisoned") = mode;
        if should_drop_active {
            let _ = self
                .cmd_tx
                .try_send(ProxyCommand::DropActiveConnections { done_tx: None });
        }
    }

    pub async fn set_mode_and_apply(&self, mode: ProxyFaultMode) {
        let should_drop_active = matches!(mode, ProxyFaultMode::Reset { .. });
        *self.mode.lock().expect("proxy mode lock poisoned") = mode;
        if should_drop_active {
            let (done_tx, done_rx) = oneshot::channel();
            if self
                .cmd_tx
                .send(ProxyCommand::DropActiveConnections {
                    done_tx: Some(done_tx),
                })
                .await
                .is_ok()
            {
                let _ = done_rx.await;
            }
        }
    }

    pub fn mode(&self) -> ProxyFaultMode {
        self.mode.lock().expect("proxy mode lock poisoned").clone()
    }

    pub fn stats(&self) -> ProxyStats {
        self.metrics.snapshot()
    }

    pub async fn trigger_unavailable_window(&self, duration: Duration) -> Result<()> {
        let (started_tx, started_rx) = oneshot::channel();
        self.cmd_tx
            .send(ProxyCommand::UnavailableWindow {
                duration,
                started_tx,
            })
            .await
            .map_err(|_| SpecflowError::Unavailable("fault proxy task stopped".to_owned()))?;
        let _ = started_rx.await;
        Ok(())
    }

    pub fn build_control_router(&self) -> Router {
        Router::new()
            .route("/proxy/mode", post(handle_proxy_mode))
            .route("/proxy/unavailable", post(handle_proxy_unavailable))
            .route("/proxy/stats", get(handle_proxy_stats))
            .with_state(self.clone())
    }
}

async fn handle_proxy_mode(
    State(ctrl): State<ProxyControlHandle>,
    Json(mode): Json<ProxyFaultMode>,
) -> (StatusCode, Json<ProxyFaultMode>) {
    ctrl.set_mode_and_apply(mode.clone()).await;
    (StatusCode::OK, Json(mode))
}

async fn handle_proxy_unavailable(
    State(ctrl): State<ProxyControlHandle>,
    Json(req): Json<UnavailableWindowRequest>,
) -> StatusCode {
    if ctrl
        .trigger_unavailable_window(Duration::from_millis(req.duration_ms))
        .await
        .is_ok()
    {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}

async fn handle_proxy_stats(
    State(ctrl): State<ProxyControlHandle>,
) -> (StatusCode, Json<ProxyStats>) {
    (StatusCode::OK, Json(ctrl.stats()))
}

pub struct LoopbackFaultProxy {
    pub listen_addr: SocketAddr,
    pub upstream_addr: SocketAddr,
    control: ProxyControlHandle,
    handle: tokio::task::JoinHandle<Result<()>>,
}

impl LoopbackFaultProxy {
    pub async fn spawn(config: FaultProxyConfig) -> Result<Self> {
        config.validate()?;
        let listener = TcpListener::bind(config.bind_addr).await.map_err(|err| {
            SpecflowError::Unavailable(format!(
                "failed to bind loopback fault proxy on {}: {err}",
                config.bind_addr
            ))
        })?;
        let listen_addr = listener.local_addr().map_err(|err| {
            SpecflowError::Unavailable(format!("failed to read proxy local_addr: {err}"))
        })?;

        let mode = Arc::new(Mutex::new(config.mode));
        let metrics = Arc::new(ProxyMetrics::new());
        let (cmd_tx, cmd_rx) = mpsc::channel::<ProxyCommand>(16);
        let control = ProxyControlHandle {
            mode: Arc::clone(&mode),
            metrics: Arc::clone(&metrics),
            cmd_tx,
        };

        let upstream_addr = config.upstream_addr;
        let handle = tokio::spawn(run_proxy_loop(
            listener,
            listen_addr,
            upstream_addr,
            mode,
            metrics,
            cmd_rx,
        ));

        Ok(Self {
            listen_addr,
            upstream_addr,
            control,
            handle,
        })
    }

    pub fn control(&self) -> ProxyControlHandle {
        self.control.clone()
    }

    pub fn set_mode(&self, mode: ProxyFaultMode) {
        self.control.set_mode(mode);
    }

    pub fn mode(&self) -> ProxyFaultMode {
        self.control.mode()
    }

    pub fn stats(&self) -> ProxyStats {
        self.control.stats()
    }

    pub async fn trigger_unavailable_window(&self, duration: Duration) -> Result<()> {
        self.control.trigger_unavailable_window(duration).await
    }

    pub fn build_control_router(&self) -> Router {
        self.control.build_control_router()
    }

    pub async fn shutdown(self) -> Result<()> {
        let _ = self.control.cmd_tx.send(ProxyCommand::Shutdown).await;
        self.handle
            .await
            .map_err(|err| SpecflowError::Unavailable(format!("proxy join error: {err}")))?
    }
}

async fn run_proxy_loop(
    mut listener: TcpListener,
    listen_addr: SocketAddr,
    upstream_addr: SocketAddr,
    mode: Arc<Mutex<ProxyFaultMode>>,
    metrics: Arc<ProxyMetrics>,
    mut cmd_rx: mpsc::Receiver<ProxyCommand>,
) -> Result<()> {
    let (mut drop_tx, mut drop_rx) = watch::channel(false);

    loop {
        tokio::select! {
            cmd = cmd_rx.recv() => {
                match cmd {
                    Some(ProxyCommand::Shutdown) | None => {
                        let _ = drop_tx.send(true);
                        return Ok(());
                    }
                    Some(ProxyCommand::DropActiveConnections { done_tx }) => {
                        let active = metrics.active_connections.load(Ordering::Acquire);
                        if active > 0 {
                            metrics.connections_reset.fetch_add(active, Ordering::AcqRel);
                        }
                        let _ = drop_tx.send(true);
                        let (next_tx, next_rx) = watch::channel(false);
                        drop_tx = next_tx;
                        drop_rx = next_rx;
                        if let Some(tx) = done_tx {
                            let _ = tx.send(());
                        }
                    }
                    Some(ProxyCommand::UnavailableWindow { duration, started_tx }) => {
                        metrics.unavailable_windows.fetch_add(1, Ordering::AcqRel);
                        metrics.currently_unavailable.store(true, Ordering::Release);
                        let _ = drop_tx.send(true);
                        drop(listener);
                        let _ = started_tx.send(());

                        let sleep_fut = tokio::time::sleep(duration);
                        tokio::pin!(sleep_fut);
                        let mut shutdown_during_window = false;
                        loop {
                            tokio::select! {
                                () = &mut sleep_fut => break,
                                nested = cmd_rx.recv() => {
                                    match nested {
                                        Some(ProxyCommand::Shutdown) | None => {
                                            shutdown_during_window = true;
                                            break;
                                        }
                                        Some(ProxyCommand::DropActiveConnections { done_tx }) => {
                                            if let Some(tx) = done_tx {
                                                let _ = tx.send(());
                                            }
                                        }
                                        Some(ProxyCommand::UnavailableWindow { started_tx: tx, .. }) => {
                                            let _ = tx.send(());
                                        }
                                    }
                                }
                            }
                        }
                        if shutdown_during_window {
                            metrics.currently_unavailable.store(false, Ordering::Release);
                            return Ok(());
                        }

                        let mut rebound = None;
                        for _ in 0..20 {
                            match TcpListener::bind(listen_addr).await {
                                Ok(l) => {
                                    rebound = Some(l);
                                    break;
                                }
                                Err(_) => {
                                    tokio::time::sleep(Duration::from_millis(10)).await;
                                }
                            }
                        }
                        let Some(new_listener) = rebound else {
                            metrics.currently_unavailable.store(false, Ordering::Release);
                            return Err(SpecflowError::Unavailable(format!(
                                "failed to rebind loopback fault proxy on {listen_addr}"
                            )));
                        };
                        listener = new_listener;
                        let (next_tx, next_rx) = watch::channel(false);
                        drop_tx = next_tx;
                        drop_rx = next_rx;
                        metrics.currently_unavailable.store(false, Ordering::Release);
                    }
                }
            }
            accepted = listener.accept() => {
                let (client_stream, _) = match accepted {
                    Ok(pair) => pair,
                    Err(_) => continue,
                };
                let conn_seq = metrics.connections_accepted.fetch_add(1, Ordering::AcqRel) + 1;
                let current_mode = mode.lock().expect("proxy mode lock poisoned").clone();
                let conn_metrics = Arc::clone(&metrics);
                let conn_drop_rx = drop_rx.clone();
                tokio::spawn(async move {
                    handle_connection(
                        client_stream,
                        upstream_addr,
                        conn_seq,
                        current_mode,
                        conn_metrics,
                        conn_drop_rx,
                    )
                    .await;
                });
            }
        }
    }
}

struct ActiveConnGuard {
    metrics: Arc<ProxyMetrics>,
}

impl Drop for ActiveConnGuard {
    fn drop(&mut self) {
        self.metrics
            .active_connections
            .fetch_sub(1, Ordering::AcqRel);
    }
}

async fn handle_connection(
    client_stream: TcpStream,
    upstream_addr: SocketAddr,
    conn_seq: u64,
    mode: ProxyFaultMode,
    metrics: Arc<ProxyMetrics>,
    mut drop_rx: watch::Receiver<bool>,
) {
    metrics.active_connections.fetch_add(1, Ordering::AcqRel);
    let _active_guard = ActiveConnGuard {
        metrics: Arc::clone(&metrics),
    };

    if let ProxyFaultMode::Reset { probability, seed } = mode {
        let prob = probability.clamp(0.0, 1.0);
        let should_reset = if prob >= 1.0 {
            true
        } else if prob <= 0.0 {
            false
        } else {
            let mut rng =
                DeterministicRng::new(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ conn_seq);
            rng.next_unit_f64() < prob
        };
        if should_reset {
            metrics.connections_reset.fetch_add(1, Ordering::AcqRel);
            drop(client_stream);
            return;
        }
    }

    let Ok(upstream_stream) = TcpStream::connect(upstream_addr).await else {
        drop(client_stream);
        return;
    };

    let (mut c_read, mut c_write) = client_stream.into_split();
    let (mut u_read, mut u_write) = upstream_stream.into_split();

    let (c2u_limit, u2c_limit) = match mode {
        ProxyFaultMode::MidStreamTruncate {
            after_bytes,
            direction,
        } => match direction {
            ProxyDirection::ClientToUpstream => (Some(after_bytes), None),
            ProxyDirection::UpstreamToClient => (None, Some(after_bytes)),
            ProxyDirection::Both => (Some(after_bytes), Some(after_bytes)),
        },
        _ => (None, None),
    };

    let throttle = match mode {
        ProxyFaultMode::Throttle {
            bytes_per_sec,
            chunk_bytes,
        } => Some((bytes_per_sec.max(1), chunk_bytes.clamp(16, 65_536))),
        _ => None,
    };

    let c2u_metrics = Arc::clone(&metrics);
    let u2c_metrics = Arc::clone(&metrics);

    let c2u = async move {
        pump_bytes(
            &mut c_read,
            &mut u_write,
            c2u_limit,
            throttle,
            &c2u_metrics.bytes_client_to_upstream,
            &c2u_metrics.connections_truncated,
        )
        .await
    };

    let u2c = async move {
        pump_bytes(
            &mut u_read,
            &mut c_write,
            u2c_limit,
            throttle,
            &u2c_metrics.bytes_upstream_to_client,
            &u2c_metrics.connections_truncated,
        )
        .await
    };

    tokio::select! {
        _ = drop_rx.changed() => {}
        (r1, r2) = async {
            if c2u_limit.is_some() || u2c_limit.is_some() {
                tokio::select! {
                    r = c2u => (Some(r), None),
                    r = u2c => (None, Some(r)),
                }
            } else {
                let (a, b) = tokio::join!(c2u, u2c);
                (Some(a), Some(b))
            }
        } => {
            let _ = (r1, r2);
        }
    }
}

async fn pump_bytes<R, W>(
    reader: &mut R,
    writer: &mut W,
    truncate_after: Option<usize>,
    throttle: Option<(u64, usize)>,
    byte_counter: &AtomicU64,
    truncation_counter: &AtomicU64,
) -> bool
where
    R: AsyncReadExt + Unpin,
    W: AsyncWriteExt + Unpin,
{
    let buf_len = throttle.map(|(_, chunk)| chunk).unwrap_or(8_192);
    let mut buf = vec![0u8; buf_len];
    let mut remaining = truncate_after;

    loop {
        let max_read = match remaining {
            Some(0) => {
                truncation_counter.fetch_add(1, Ordering::AcqRel);
                return true;
            }
            Some(rem) => rem.min(buf.len()),
            None => buf.len(),
        };

        let n = match reader.read(&mut buf[..max_read]).await {
            Ok(0) | Err(_) => {
                let _ = writer.shutdown().await;
                return false;
            }
            Ok(n) => n,
        };

        if let Some((bps, _)) = throttle {
            let delay_us = ((n as u128) * 1_000_000) / u128::from(bps);
            if delay_us > 0 {
                tokio::time::sleep(Duration::from_micros(delay_us.min(5_000_000) as u64)).await;
            }
        }

        if writer.write_all(&buf[..n]).await.is_err() {
            return false;
        }
        byte_counter.fetch_add(n as u64, Ordering::AcqRel);

        if let Some(rem) = &mut remaining {
            *rem = rem.saturating_sub(n);
            if *rem == 0 {
                let _ = writer.flush().await;
                truncation_counter.fetch_add(1, Ordering::AcqRel);
                return true;
            }
        }
    }
}
