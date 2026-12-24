use std::{error::Error, net::SocketAddr, sync::Arc};

use multicu_computer_use::{
    application::ComputerUseApplication, backend::ComputerBackend, control::ControlRegistry,
    platform, server::ComputerServer,
};
use rmcp::transport::{
    StreamableHttpServerConfig,
    streamable_http_server::{session::local::LocalSessionManager, tower::StreamableHttpService},
};
use tracing_subscriber::EnvFilter;

const DEFAULT_LISTEN_ADDRESS: &str = "127.0.0.1:17880";

/// Read an optional comma-separated list of addresses/URLs from the environment.
fn env_list(name: &str) -> Vec<String> {
    std::env::var(name)
        .ok()
        .map(|value| {
            value
                .split(',')
                .map(str::trim)
                .filter(|item| !item.is_empty())
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let address: SocketAddr = std::env::var("MULTICU_LISTEN_ADDR")
        .unwrap_or_else(|_| DEFAULT_LISTEN_ADDRESS.into())
        .parse()?;
    // Loopback remains the zero-config default. Non-loopback listeners and
    // remote ICE candidates require the explicit MULTICU_ALLOW_REMOTE=1 opt-in.
    let allow_remote = std::env::var("MULTICU_ALLOW_REMOTE")
        .map(|value| value == "1" || value.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    if !address.ip().is_loopback() && !allow_remote {
        return Err(
            "MCP HTTP listener must use a loopback address unless MULTICU_ALLOW_REMOTE=1".into(),
        );
    }

    let controls = Arc::new(ControlRegistry::default());
    let backend: Arc<dyn ComputerBackend> = platform::backend();
    let application = Arc::new(ComputerUseApplication::new(controls, backend));
    let reaper_application = Arc::clone(&application);
    let reaper_controls = application.control_registry();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(std::time::Duration::from_secs(5));
        loop {
            interval.tick().await;
            if !reaper_controls.has_expired_lease() {
                continue;
            }
            let application = Arc::clone(&reaper_application);
            match tokio::task::spawn_blocking(move || application.expire_control_lease()).await {
                Ok(true) => {
                    tracing::warn!("expired lease cleanup failed; synthetic touch device was reset")
                }
                Ok(false) => {}
                Err(error) => tracing::error!(%error, "expired lease cleanup worker failed"),
            }
        }
    });
    let shared_application = Arc::clone(&application);
    #[cfg(all(windows, feature = "media-codecs"))]
    let realtime = {
        let mut config = multicu_computer_use::realtime::session::RealtimeSessionConfig::default();
        let udp_addrs = env_list("MULTICU_UDP_ADDRS");
        if !udp_addrs.is_empty() {
            config.udp_addrs = udp_addrs;
        } else if allow_remote {
            config.udp_addrs = vec!["0.0.0.0:0".to_owned()];
        }
        config.ice_servers = env_list("MULTICU_ICE_SERVERS");
        if std::env::var("MULTICU_HANDSHAKE")
            .map(|value| value.eq_ignore_ascii_case("warp"))
            .unwrap_or(false)
        {
            config.handshake = multicu_computer_use::realtime::session::HandshakeMode::Warp;
        }
        let remote_explicit = allow_remote
            || config.udp_addrs.iter().any(|addr| {
                addr.parse::<SocketAddr>()
                    .map(|addr| !addr.ip().is_loopback())
                    .unwrap_or(true)
            });
        config.allow_remote_candidates = remote_explicit;
        Arc::new(
            multicu_computer_use::realtime::desktop::manager_with_config(
                Arc::clone(&application),
                config,
            )?,
        )
    };
    #[cfg(all(windows, feature = "media-codecs"))]
    let shared_realtime = Arc::clone(&realtime);
    let listen_text: Arc<str> = Arc::from(address.to_string());
    // Loopback keeps the strict Host/Origin checks. Remote (opt-in) deployments
    // need the bind host (and/or MULTICU_ALLOWED_HOSTS) in the Host allowlist,
    // and remote clients may send an Origin header; MULTICU_ALLOWED_ORIGINS
    // lists them explicitly, otherwise Origin validation is disabled for the
    // remote listener (loopback remains strict).
    let mut allowed_hosts = vec![
        "localhost".to_owned(),
        "127.0.0.1".to_owned(),
        "::1".to_owned(),
    ];
    if !allow_remote {
        allowed_hosts.push(address.ip().to_string());
    } else {
        if !address.ip().is_unspecified() {
            allowed_hosts.push(address.ip().to_string());
        }
        allowed_hosts.extend(env_list("MULTICU_ALLOWED_HOSTS"));
    }
    let allowed_origins = env_list("MULTICU_ALLOWED_ORIGINS");
    let mut http_server_config = StreamableHttpServerConfig::default()
        .with_sse_keep_alive(Some(std::time::Duration::from_secs(15)))
        .with_allowed_hosts(allowed_hosts);
    if allow_remote {
        if allowed_origins.is_empty() {
            tracing::warn!(
                "MULTICU_ALLOW_REMOTE is enabled without MULTICU_ALLOWED_ORIGINS; disabling Origin validation for the remote listener"
            );
            http_server_config = http_server_config.disable_allowed_origins();
        } else {
            http_server_config = http_server_config
                .with_allowed_origins(allowed_origins)
                .enforce_origin_validation();
        }
    } else {
        http_server_config = http_server_config.enforce_origin_validation();
    }
    let service: StreamableHttpService<ComputerServer, LocalSessionManager> =
        StreamableHttpService::new(
            move || {
                #[cfg(all(windows, feature = "media-codecs"))]
                {
                    Ok(ComputerServer::with_realtime(
                        Arc::clone(&shared_application),
                        Arc::clone(&shared_realtime),
                    )
                    .with_listen_address_shared(Arc::clone(&listen_text)))
                }
                #[cfg(not(all(windows, feature = "media-codecs")))]
                {
                    Ok(ComputerServer::new(Arc::clone(&shared_application))
                        .with_listen_address_shared(Arc::clone(&listen_text)))
                }
            },
            Default::default(),
            http_server_config,
        );
    let router = axum::Router::new().route_service("/mcp", service);
    let listener = tokio::net::TcpListener::bind(address).await?;
    tracing::info!(%address, path = "/mcp", "computer-use MCP endpoint listening");

    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            if let Err(error) = tokio::signal::ctrl_c().await {
                tracing::error!(%error, "failed to listen for shutdown signal");
            }
        })
        .await?;
    #[cfg(all(windows, feature = "media-codecs"))]
    realtime.close_all().await;
    Ok(())
}
