//! iroh-perf — iperf3-like throughput tester using iroh P2P connections.
//!
//! # Usage
//!
//! **Server** (receiver):
//! ```
//! iroh-perf server
//! ```
//! The server prints its `PublicKey`. Give that string to the client.
//!
//! **Client** (sender):
//! ```
//! iroh-perf client "<ENDPOINT_ADDR>" [--time 10] [--parallel 4] [--reverse]
//! ```
//!
//! ## Wire protocol (per bidirectional QUIC stream)
//!
//! Client → Server header (9 bytes):
//!   [u64 le]  duration_secs
//!   [u8]      flags  (bit 0 = REVERSE: server sends, client receives)
//!
//! After transfer, the **receiver** (whichever side that is) sends back:
//!   [u64 le]  bytes_received
//!   [u64 le]  elapsed_nanos
//!
//! This mirrors how iperf3 cross-checks sender vs. receiver counts.

use std::{
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use iroh::{
    endpoint::{presets, Connection, RecvStream, SendStream},
    Endpoint, EndpointAddr, PublicKey,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

// ── Constants ─────────────────────────────────────────────────────────────────

/// ALPN identifier for this application protocol.
const ALPN: &[u8] = b"iroh-perf/0";

/// Write payload is all zeros — we only care about throughput, not content.
const CHUNK_SIZE: usize = 128 * 1024; // 128 KiB

/// Bit flag: reverse mode (server → client data flow).
const FLAG_REVERSE: u8 = 0x01;

// ── CLI ───────────────────────────────────────────────────────────────────────

#[derive(Parser)]
#[command(
    name = "iroh-perf",
    about = "iperf3-like bandwidth tester over iroh P2P QUIC connections"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,

    /// Enable verbose tracing (or set RUST_LOG env var for fine-grained control)
    #[arg(short, long, global = true)]
    verbose: bool,
}

#[derive(Subcommand)]
enum Commands {
    /// Start in server/receiver mode and print the endpoint address to share
    Server,

    /// Connect to a server and run a throughput test
    Client {
        /// Full EndpointAddr printed by `iroh-perf server` (quote it in your shell)
        server_key: PublicKey,

        /// Duration of the test in seconds
        #[arg(short, long, default_value = "10", value_name = "SECS")]
        time: u64,

        /// Number of parallel QUIC streams
        #[arg(short, long, default_value = "1", value_name = "N")]
        parallel: usize,

        /// Reverse mode: server → client (client becomes the receiver)
        #[arg(short = 'R', long)]
        reverse: bool,
    },
}

// ── Entry point ───────────────────────────────────────────────────────────────

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    // Logging: RUST_LOG overrides --verbose
    let default_level = if cli.verbose {
        "iroh_perf=debug,iroh=info"
    } else {
        "warn"
    };
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new(default_level)),
        )
        .init();

    match cli.command {
        Commands::Server => run_server().await,
        Commands::Client {
            server_key,
            time,
            parallel,
            reverse,
        } => run_client(server_key, time, parallel, reverse).await,
    }
}

// ── Server ────────────────────────────────────────────────────────────────────

async fn run_server() -> Result<()> {
    let endpoint = Endpoint::builder(presets::N0)
        .alpns(vec![ALPN.to_vec()])
        .bind()
        .await
        .context("failed to bind iroh endpoint")?;

    // Wait until the relay has registered us so our address is routable.
    endpoint.online().await;

    let addr = endpoint.id();
    println!("------------------------------------------------------------");
    println!("  iroh-perf server ready");
    println!();
    println!("  Endpoint address (give this to your client):");
    println!();
    println!("    {addr}");
    println!();
    println!("  Example client command:");
    println!("    iroh-perf client {addr}");
    println!("------------------------------------------------------------\n");

    loop {
        // `accept()` returns None when the endpoint has been closed.
        let incoming = match endpoint.accept().await {
            Some(i) => i,
            None => {
                println!("Endpoint closed — shutting down.");
                break;
            }
        };

        // First await: accept the incoming attempt.
        // Second await: complete the QUIC/TLS handshake.
        let conn = match incoming.await {
            Ok(c) => c,
            Err(e) => {
                eprintln!("Handshake error: {e}");
                continue;
            }
        };

        // Log the connecting peer's public key (= their iroh node ID).
        let peer = conn.remote_id();
        println!("Connection from peer {peer}");

        // Handle this connection in a background task so the server can
        // continue accepting new connections.
        tokio::spawn(async move {
            if let Err(e) = handle_server_connection(conn).await {
                eprintln!("Connection handler error: {e:#}");
            }
        });
    }

    Ok(())
}

/// Drive all parallel streams opened by one client connection.
async fn handle_server_connection(conn: Connection) -> Result<()> {
    let mut tasks = Vec::new();

    // Accept streams until the connection is closed (client opens them all at
    // the start; once all are done the connection closes).
    while let Ok((send, recv)) = conn.accept_bi().await {
        tasks.push(tokio::spawn(handle_server_stream(send, recv)));
    }

    // Aggregate across all streams for a [SUM] line, iperf3-style.
    let mut grand_bytes: u64 = 0;
    let mut grand_elapsed = Duration::ZERO;

    for t in tasks {
        if let Ok(Ok((bytes, elapsed))) = t.await {
            grand_bytes += bytes;
            if elapsed > grand_elapsed {
                grand_elapsed = elapsed;
            }
        }
    }

    if grand_elapsed.as_nanos() > 0 {
        let bitrate = (grand_bytes as f64 * 8.0) / grand_elapsed.as_secs_f64();
        println!("------------------------------------------------------------");
        println!(
            "[SUM]   0.00-{:.2} sec   {}   {}   receiver",
            grand_elapsed.as_secs_f64(),
            fmt_bytes(grand_bytes),
            fmt_bits(bitrate),
        );
        println!("------------------------------------------------------------\n");
    }

    Ok(())
}

/// Handle one bidirectional QUIC stream: read header, dispatch to the right role.
async fn handle_server_stream(
    mut send: SendStream,
    mut recv: RecvStream,
) -> Result<(u64, Duration)> {
    let duration_secs = recv
        .read_u64_le()
        .await
        .context("read header: duration_secs")?;
    let flags = recv.read_u8().await.context("read header: flags")?;

    if flags & FLAG_REVERSE != 0 {
        server_send(&mut send, &mut recv, duration_secs).await
    } else {
        server_recv(&mut send, &mut recv, duration_secs).await
    }
}

/// Normal mode — server is the **receiver**.
async fn server_recv(
    send: &mut SendStream,
    recv: &mut RecvStream,
    duration_secs: u64,
) -> Result<(u64, Duration)> {
    println!(
        "  {:>5}  {:^22}  {:>14}  Bitrate",
        "[ID]", "Interval", "Transfer"
    );

    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut total_bytes: u64 = 0;
    let start = Instant::now();
    let mut last_report = start;
    let mut last_bytes: u64 = 0;
    let mut iv: u32 = 0;

    println!("  Receiving ({}s)…", duration_secs);

    loop {
        match recv.read(&mut buf).await? {
            Some(0) | None => break,
            Some(n) => {
                total_bytes += n as u64;
                let now = Instant::now();
                if now.duration_since(last_report) >= Duration::from_secs(1) {
                    print_interval(
                        iv,
                        last_report.duration_since(start),
                        now.duration_since(start),
                        total_bytes - last_bytes,
                    );
                    last_report = now;
                    last_bytes = total_bytes;
                    iv += 1;
                }
            }
        }
    }

    let elapsed = start.elapsed();
    // Reply with our stats so the client can print a receiver line.
    send.write_u64_le(total_bytes).await?;
    send.write_u64_le(elapsed.as_nanos() as u64).await?;
    send.finish()?;

    Ok((total_bytes, elapsed))
}

/// Reverse mode — server is the **sender**.
async fn server_send(
    send: &mut SendStream,
    recv: &mut RecvStream,
    duration_secs: u64,
) -> Result<(u64, Duration)> {
    println!("  Reverse mode: server sending ({}s)…", duration_secs);

    let chunk = vec![0u8; CHUNK_SIZE];
    let total_sent = Arc::new(AtomicU64::new(0));
    let counter = total_sent.clone();

    let start = Instant::now();
    let deadline = start + Duration::from_secs(duration_secs);

    loop {
        if Instant::now() >= deadline {
            break;
        }
        send.write_all(&chunk).await?;
        counter.fetch_add(chunk.len() as u64, Ordering::Relaxed);
    }
    send.finish()?;

    let elapsed = start.elapsed();
    let bytes_sent = total_sent.load(Ordering::Relaxed);

    // Read client-side received stats (client sends them back after the stream ends).
    let _client_bytes = recv.read_u64_le().await.unwrap_or(0);
    let _client_nanos = recv.read_u64_le().await.unwrap_or(0);

    Ok((bytes_sent, elapsed))
}

// ── Client ────────────────────────────────────────────────────────────────────

async fn run_client(
    server_key: PublicKey,
    duration_secs: u64,
    parallel: usize,
    reverse: bool,
) -> Result<()> {
    let addr = EndpointAddr::new(server_key);

    println!("Binding local iroh endpoint…");
    let endpoint = Endpoint::bind(presets::N0)
        .await
        .context("failed to bind local endpoint")?;

    endpoint.online().await;

    println!("Connecting to server…");
    let conn = endpoint.connect(addr, ALPN).await.context(
        "failed to connect (check that the server is running and the address is correct)",
    )?;

    let peer = conn.remote_id();
    println!("Connected to {peer}\n");
    println!(
        "Test: {} parallel stream(s), {}s{}",
        parallel,
        duration_secs,
        if reverse {
            ", reverse (server→client)"
        } else {
            ""
        }
    );
    println!("------------------------------------------------------------");
    println!(
        "  {:>5}  {:^22}  {:>14}  Bitrate",
        "[ID]", "Interval", "Transfer"
    );

    // Open all streams concurrently.
    let mut tasks = Vec::with_capacity(parallel);
    for stream_id in 0..parallel {
        let c = conn.clone();
        tasks.push(tokio::spawn(client_stream(
            c,
            stream_id as u32,
            duration_secs,
            reverse,
        )));
    }

    // Collect results and print aggregate.
    let mut total_sent: u64 = 0;
    let mut total_received: u64 = 0;
    let mut max_elapsed = Duration::ZERO;

    for task in tasks {
        match task.await? {
            Ok(r) => {
                total_sent += r.bytes_sent;
                total_received += r.bytes_received;
                if r.elapsed > max_elapsed {
                    max_elapsed = r.elapsed;
                }
            }
            Err(e) => eprintln!("Stream error: {e:#}"),
        }
    }

    println!("------------------------------------------------------------");
    if !reverse {
        let s = (total_sent as f64 * 8.0) / max_elapsed.as_secs_f64();
        println!(
            "[SUM]   0.00-{:.2} sec   {}   {}   sender",
            max_elapsed.as_secs_f64(),
            fmt_bytes(total_sent),
            fmt_bits(s),
        );
        if total_received > 0 {
            let r = (total_received as f64 * 8.0) / max_elapsed.as_secs_f64();
            println!(
                "[SUM]   0.00-{:.2} sec   {}   {}   receiver (server-side)",
                max_elapsed.as_secs_f64(),
                fmt_bytes(total_received),
                fmt_bits(r),
            );
        }
    } else {
        let r = (total_received as f64 * 8.0) / max_elapsed.as_secs_f64();
        println!(
            "[SUM]   0.00-{:.2} sec   {}   {}   receiver",
            max_elapsed.as_secs_f64(),
            fmt_bytes(total_received),
            fmt_bits(r),
        );
    }
    println!("------------------------------------------------------------\n");

    conn.close(0u32.into(), b"done");
    endpoint.close().await;
    Ok(())
}

struct StreamResult {
    bytes_sent: u64,
    bytes_received: u64,
    elapsed: Duration,
}

async fn client_stream(
    conn: Connection,
    stream_id: u32,
    duration_secs: u64,
    reverse: bool,
) -> Result<StreamResult> {
    let (mut send, mut recv) = conn.open_bi().await.context("open_bi")?;

    // Send 9-byte header.
    send.write_u64_le(duration_secs).await?;
    send.write_u8(if reverse { FLAG_REVERSE } else { 0 })
        .await?;

    if reverse {
        client_recv_stream(&mut send, &mut recv, stream_id).await
    } else {
        client_send_stream(&mut send, &mut recv, stream_id, duration_secs).await
    }
}

/// Normal mode — client is the **sender**.
async fn client_send_stream(
    send: &mut SendStream,
    recv: &mut RecvStream,
    stream_id: u32,
    duration_secs: u64,
) -> Result<StreamResult> {
    let chunk = vec![0u8; CHUNK_SIZE];
    let start = Instant::now();
    let deadline = start + Duration::from_secs(duration_secs);

    let mut total_bytes: u64 = 0;
    let mut last_report = start;
    let mut last_bytes: u64 = 0;
    let mut iv: u32 = 0;

    loop {
        if Instant::now() >= deadline {
            break;
        }
        send.write_all(&chunk).await?;
        total_bytes += chunk.len() as u64;

        let now = Instant::now();
        if now.duration_since(last_report) >= Duration::from_secs(1) {
            print_interval(
                iv,
                last_report.duration_since(start),
                now.duration_since(start),
                total_bytes - last_bytes,
            );
            last_report = now;
            last_bytes = total_bytes;
            iv += 1;
        }
    }

    let elapsed = start.elapsed();
    send.finish()?;

    // Read server-side received count.
    let server_bytes = recv.read_u64_le().await.unwrap_or(0);
    let server_nanos = recv.read_u64_le().await.unwrap_or(0);
    let server_elapsed = Duration::from_nanos(server_nanos);

    // Per-stream summary lines.
    let s = (total_bytes as f64 * 8.0) / elapsed.as_secs_f64();
    println!(
        "  [{stream_id:>3}]  0.00-{:.2} sec   {}   {}   sender",
        elapsed.as_secs_f64(),
        fmt_bytes(total_bytes),
        fmt_bits(s),
    );
    if server_bytes > 0 {
        let r = (server_bytes as f64 * 8.0) / server_elapsed.as_secs_f64();
        println!(
            "  [{stream_id:>3}]  0.00-{:.2} sec   {}   {}   receiver (server)",
            server_elapsed.as_secs_f64(),
            fmt_bytes(server_bytes),
            fmt_bits(r),
        );
    }

    Ok(StreamResult {
        bytes_sent: total_bytes,
        bytes_received: server_bytes,
        elapsed,
    })
}

/// Reverse mode — client is the **receiver**.
async fn client_recv_stream(
    send: &mut SendStream,
    recv: &mut RecvStream,
    stream_id: u32,
) -> Result<StreamResult> {
    let mut buf = vec![0u8; CHUNK_SIZE];
    let mut total_bytes: u64 = 0;
    let start = Instant::now();
    let mut last_report = start;
    let mut last_bytes: u64 = 0;
    let mut iv: u32 = 0;

    loop {
        match recv.read(&mut buf).await? {
            Some(0) | None => break,
            Some(n) => {
                total_bytes += n as u64;
                let now = Instant::now();
                if now.duration_since(last_report) >= Duration::from_secs(1) {
                    print_interval(
                        iv,
                        last_report.duration_since(start),
                        now.duration_since(start),
                        total_bytes - last_bytes,
                    );
                    last_report = now;
                    last_bytes = total_bytes;
                    iv += 1;
                }
            }
        }
    }

    let elapsed = start.elapsed();

    // Send our counts back to the server.
    send.write_u64_le(total_bytes).await?;
    send.write_u64_le(elapsed.as_nanos() as u64).await?;
    send.finish()?;

    let r = (total_bytes as f64 * 8.0) / elapsed.as_secs_f64();
    println!(
        "  [{stream_id:>3}]  0.00-{:.2} sec   {}   {}   receiver",
        elapsed.as_secs_f64(),
        fmt_bytes(total_bytes),
        fmt_bits(r),
    );

    Ok(StreamResult {
        bytes_sent: 0,
        bytes_received: total_bytes,
        elapsed,
    })
}

// ── Output helpers ────────────────────────────────────────────────────────────

fn print_interval(iv: u32, t_start: Duration, t_end: Duration, bytes: u64) {
    let secs = (t_end - t_start).as_secs_f64();
    let bitrate = (bytes as f64 * 8.0) / secs;
    println!(
        "  [{iv:>3}]  {:.2}-{:.2} sec   {}   {}",
        t_start.as_secs_f64(),
        t_end.as_secs_f64(),
        fmt_bytes(bytes),
        fmt_bits(bitrate),
    );
}

fn fmt_bytes(bytes: u64) -> String {
    const GIB: f64 = 1_073_741_824.0;
    const MIB: f64 = 1_048_576.0;
    const KIB: f64 = 1_024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:>7.2} GBytes", b / GIB)
    } else if b >= MIB {
        format!("{:>7.2} MBytes", b / MIB)
    } else if b >= KIB {
        format!("{:>7.2} KBytes", b / KIB)
    } else {
        format!("{bytes:>7}  Bytes")
    }
}

fn fmt_bits(bps: f64) -> String {
    if bps >= 1e9 {
        format!("{:.2} Gbits/sec", bps / 1e9)
    } else if bps >= 1e6 {
        format!("{:.2} Mbits/sec", bps / 1e6)
    } else if bps >= 1e3 {
        format!("{:.2} Kbits/sec", bps / 1e3)
    } else {
        format!("{bps:.2} bits/sec")
    }
}
