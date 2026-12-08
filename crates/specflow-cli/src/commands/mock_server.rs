use std::net::SocketAddr;

use clap::{Args, ValueEnum};
use specflow_mcp::{
    FaultProfile, FaultProxyConfig, HttpBindConfig, LatencyProfile, LoopbackFaultProxy,
    ProxyFaultMode, StatefulMockMcpServer,
};
use tokio::net::TcpListener;
use tracing::info;

use crate::commands::serve::shutdown_signal;
use crate::commands::{CliError, CliResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum LatencyProfileArg {
    Zero,
    Instant,
    Fast,
    Normal,
    Slow,
    HeavyTailed,
}

impl LatencyProfileArg {
    fn to_profile(self) -> LatencyProfile {
        match self {
            Self::Zero => LatencyProfile::Zero,
            Self::Instant => LatencyProfile::Instant,
            Self::Fast => LatencyProfile::Fast,
            Self::Normal => LatencyProfile::Normal,
            Self::Slow => LatencyProfile::Slow,
            Self::HeavyTailed => LatencyProfile::HeavyTailed,
        }
    }
}

#[derive(Debug, Args)]
pub struct MockServerArgs {
    #[arg(long, default_value = "127.0.0.1:8790")]
    pub bind: SocketAddr,
    #[arg(long, default_value = "/mcp")]
    pub endpoint_path: String,
    #[arg(long)]
    pub proxy_bind: Option<SocketAddr>,
    #[arg(long, default_value = "default")]
    pub scenario_id: String,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    #[arg(long, value_enum, default_value_t = LatencyProfileArg::Zero)]
    pub latency_profile: LatencyProfileArg,
    #[arg(long)]
    pub fixed_latency_ms: Option<u64>,
    #[arg(long)]
    pub max_concurrency: Option<usize>,
    #[arg(long)]
    pub auth_token: Option<String>,
}

pub async fn run(args: MockServerArgs) -> CliResult<()> {
    if !args.bind.ip().is_loopback() {
        return Err(CliError::Message(format!(
            "mock-server --bind must be a loopback address, got {}",
            args.bind
        )));
    }

    let default_latency = match args.fixed_latency_ms {
        Some(ms) => LatencyProfile::Fixed { ms },
        None => args.latency_profile.to_profile(),
    };
    let fault_profile = FaultProfile {
        default_latency,
        max_concurrency: args.max_concurrency,
        ..FaultProfile::default()
    };

    let mock = StatefulMockMcpServer::new(args.scenario_id.clone(), args.seed, fault_profile);
    let listener = TcpListener::bind(args.bind).await?;
    let bound_addr = listener.local_addr()?;

    let http_cfg = HttpBindConfig {
        bind_addr: bound_addr,
        endpoint_path: args.endpoint_path.clone(),
        bearer_token: args
            .auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned),
    };
    let mut router = mock.build_combined_http_router(&http_cfg)?;

    let proxy = if let Some(proxy_bind) = args.proxy_bind {
        let proxy_cfg = FaultProxyConfig {
            bind_addr: proxy_bind,
            upstream_addr: bound_addr,
            mode: ProxyFaultMode::PassThrough,
        };
        let spawned = LoopbackFaultProxy::spawn(proxy_cfg).await?;
        router = router.merge(spawned.build_control_router());
        info!(
            proxy_mcp_url = %format!("http://{}{}", spawned.listen_addr, args.endpoint_path),
            proxy_control_url = %format!("http://{bound_addr}/proxy"),
            "loopback TCP fault proxy listening"
        );
        Some(spawned)
    } else {
        None
    };

    info!(
        mcp_url = %format!("http://{bound_addr}{}", args.endpoint_path),
        admin_url = %format!("http://{bound_addr}/admin"),
        scenario_id = %args.scenario_id,
        seed = args.seed,
        "stateful mock MCP server listening"
    );

    axum::serve(listener, router)
        .with_graceful_shutdown(shutdown_signal())
        .await?;

    if let Some(proxy) = proxy {
        let _ = proxy.shutdown().await;
    }

    Ok(())
}
