use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use kimi_serve::cli::{Args, ParseOutcome};
use kimi_serve::ffi::{FastEngine, InitParams, KimiFastLib};
use kimi_serve::http::{AppState, handle_request};
use kimi_serve::tokenizer::KimiTokenizer;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, watch};
use tokio::task::JoinSet;

const SHUTDOWN_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);
const OVERLOAD_WRITE_TIMEOUT: Duration = Duration::from_millis(250);
const MAX_OVERLOAD_RESPONDERS: usize = 64;

#[cfg(test)]
const OVERLOAD_BODY: &str =
    r#"{"error":{"message":"server overloaded: too many connections","type":"overloaded"}}"#;
const OVERLOAD_HTTP_503: &[u8] = concat!(
    "HTTP/1.1 503 Service Unavailable\r\n",
    "Content-Type: application/json\r\n",
    "Connection: close\r\n",
    "Content-Length: 83\r\n",
    "\r\n",
    "{\"error\":{\"message\":\"server overloaded: too many connections\",\"type\":\"overloaded\"}}",
)
.as_bytes();

fn main() {
    if let Err(err) = run() {
        eprintln!("kimi-serve: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = match Args::parse_env_outcome()? {
        ParseOutcome::Run(args) => *args,
        ParseOutcome::Help(help) => {
            print!("{help}");
            return Ok(());
        }
    };

    if args.enable_ec_mxfp8 {
        eprintln!(
            "kimi-serve: WARNING: --ec-mxfp8 is deprecated and ignored (engine uses raw L1 MXFP8 / pack_v6)"
        );
    }

    // Forward optional draft/tree/NVMe-L2-cache configuration before `kimi_fast_init`.
    if let Some(draft) = &args.draft {
        // Safety: invoked once on the main thread before any worker threads spawn.
        unsafe { std::env::set_var("KIMI_FAST_DSPARK", draft) };
    }
    if let Some(budget) = args.tree_budget {
        // Safety: invoked once on the main thread before any worker threads spawn.
        unsafe { std::env::set_var("KIMI_FAST_SPEC_BUDGET", budget.to_string()) };
    }
    if let Some(dir) = &args.nvme_cache_dir {
        // Safety: invoked once on the main thread before any worker threads spawn.
        unsafe {
            std::env::set_var("KIMI_FAST_NVME_CACHE_DIR", dir);
            std::env::set_var(
                "KIMI_FAST_NVME_CACHE_MAX_GIB",
                args.nvme_cache_max_gib.to_string(),
            );
        }
    } else if args.nvme_cache_max_gib != 200 {
        // Safety: invoked once on the main thread before any worker threads spawn.
        unsafe {
            std::env::set_var(
                "KIMI_FAST_NVME_CACHE_MAX_GIB",
                args.nvme_cache_max_gib.to_string(),
            );
        }
    }
    let use_dspark =
        args.draft.is_some() || std::env::var("KIMI_FAST_DSPARK").is_ok_and(|v| !v.is_empty());

    let lib = KimiFastLib::load(args.lib.as_deref())?;
    let world_size = args.world_size();
    let engine = FastEngine::open_with_turbo(
        lib,
        &InitParams {
            rank: args.rank,
            world_size,
            max_context: args.kv_cache_tokens,
            max_batch_rows: args.max_batch_rows,
            enable_ec_mxfp8: false,
            enable_dspark: use_dspark,
            enable_l2_prefetch: args.enable_l2_prefetch,
            pack_path: &args.model,
            rdma_devs: &args.verbs,
            peers: &args.peers,
            spec_len: args.spec_len,
            tree_budget: args.tree_budget,
        },
        args.enable_turbo,
    )?;

    if args.rank > 0 {
        eprintln!(
            "kimi-serve: rank {}/{world_size} initialized, entering follower loop",
            args.rank
        );
        return engine.run_follower();
    }

    let tokenizer = KimiTokenizer::open_dir(&args.model)?;
    let state = Arc::new(AppState::new(
        args.model_id.clone(),
        args.max_model_len,
        args.kv_cache_tokens,
        engine,
        tokenizer,
    ));

    let addr: SocketAddr = format!("{}:{}", args.host, args.port)
        .parse()
        .map_err(|e| format!("invalid listen address {}:{}: {e}", args.host, args.port))?;
    if addr.ip().is_unspecified() {
        eprintln!(
            "kimi-serve: WARNING: binding to {} exposes the server on all network interfaces without authentication",
            addr.ip()
        );
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("tokio runtime: {e}"))?;

    let res = rt.block_on(serve_http(addr, state, args.kv_cache_tokens));
    rt.shutdown_timeout(Duration::from_secs(5));
    res
}

async fn write_overload_503(stream: TcpStream) {
    let _ = tokio::time::timeout(OVERLOAD_WRITE_TIMEOUT, async move {
        let mut written = 0usize;
        while written < OVERLOAD_HTTP_503.len() {
            if stream.writable().await.is_err() {
                break;
            }
            match stream.try_write(&OVERLOAD_HTTP_503[written..]) {
                Ok(0) => break,
                Ok(n) => written += n,
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => continue,
                Err(_) => break,
            }
        }
    })
    .await;
}

async fn serve_http(
    addr: SocketAddr,
    state: Arc<AppState>,
    kv_cache_tokens: u32,
) -> Result<(), String> {
    let listener = TcpListener::bind(addr)
        .await
        .map_err(|e| format!("bind {addr}: {e}"))?;
    let max_in_flight = state.max_in_flight();
    let max_connections = max_in_flight.saturating_mul(2);
    let conn_permits = Arc::new(Semaphore::new(max_connections));
    let overload_permits = Arc::new(Semaphore::new(MAX_OVERLOAD_RESPONDERS));
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let mut connections: JoinSet<()> = JoinSet::new();
    eprintln!(
        "kimi-serve: listening on http://{addr} (model={}, max_model_len={}, kv_pool_tokens={}, max_concurrency={}, max_in_flight={}, batching={}, t_gt_0={})",
        state.model_id,
        state.max_model_len,
        state
            .engine
            .caps
            .kv_pool_tokens
            .max(u64::from(kv_cache_tokens)),
        state.engine.caps.max_concurrency,
        max_in_flight,
        state.engine.supports_batching(),
        state.engine.caps.supports_t_gt_0,
    );

    #[cfg(unix)]
    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .map_err(|e| format!("install SIGTERM handler: {e}"))?;

    let shutdown = async {
        #[cfg(unix)]
        {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => "SIGINT",
                _ = sigterm.recv() => "SIGTERM",
            }
        }
        #[cfg(not(unix))]
        {
            let _ = tokio::signal::ctrl_c().await;
            "SIGINT"
        }
    };
    tokio::pin!(shutdown);

    loop {
        tokio::select! {
            sig = &mut shutdown => {
                eprintln!("kimi-serve: received {sig}, draining {} active connection(s)", connections.len());
                break;
            }
            Some(_) = connections.join_next(), if !connections.is_empty() => {}
            accepted = listener.accept() => {
                let (stream, _) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("kimi-serve: accept error: {e}");
                        continue;
                    }
                };
                let Ok(conn_permit) = conn_permits.clone().try_acquire_owned() else {
                    if let Ok(ov_permit) = overload_permits.clone().try_acquire_owned() {
                        connections.spawn(async move {
                            let _ov_permit = ov_permit;
                            write_overload_503(stream).await;
                        });
                    } else {
                        drop(stream);
                    }
                    continue;
                };
                let _ = stream.set_nodelay(true);
                let st = state.clone();
                let mut conn_shutdown = shutdown_rx.clone();
                connections.spawn(async move {
                    let _conn_permit = conn_permit;
                    struct ConnGuard(Arc<AppState>);
                    impl Drop for ConnGuard {
                        fn drop(&mut self) {
                            self.0.metrics.dec_conn();
                        }
                    }
                    st.metrics.inc_conn();
                    let _conn = ConnGuard(st.clone());
                    let io = TokioIo::new(stream);
                    let svc = service_fn(move |req| handle_request(req, st.clone()));
                    let conn = http1::Builder::new().serve_connection(io, svc);
                    tokio::pin!(conn);
                    tokio::select! {
                        res = &mut conn => {
                            if let Err(e) = res {
                                eprintln!("kimi-serve: connection error: {e}");
                            }
                        }
                        _ = conn_shutdown.changed() => {
                            conn.as_mut().graceful_shutdown();
                            if let Err(e) = conn.await {
                                eprintln!("kimi-serve: connection error during shutdown: {e}");
                            }
                        }
                    }
                });
            }
        }
    }

    // Stop accepting new connections and allow in-flight connections to drain up to 5s.
    drop(listener);
    let _ = shutdown_tx.send(true);
    let drain = tokio::time::timeout(SHUTDOWN_DRAIN_TIMEOUT, async {
        while connections.join_next().await.is_some() {}
    });
    if drain.await.is_err() {
        eprintln!(
            "kimi-serve: shutdown drain timed out after {}s with {} active connection(s); aborting remaining",
            SHUTDOWN_DRAIN_TIMEOUT.as_secs(),
            connections.len()
        );
        connections.abort_all();
        while connections.join_next().await.is_some() {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overload_503_content_length_matches_body() {
        let header = format!("Content-Length: {}\r\n", OVERLOAD_BODY.len());
        let raw = std::str::from_utf8(OVERLOAD_HTTP_503).unwrap();
        assert!(raw.contains(&header), "header mismatch in {raw:?}");
        assert!(raw.ends_with(OVERLOAD_BODY));
    }
}
