use std::fs::{File, OpenOptions};
use std::io::{BufRead, BufReader, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, mpsc};
use std::time::Duration;

use clap::{Args, ValueEnum};
use serde_json::{Value, json};
use specflow_core::telemetry::EventTrace;
use tokio::task::JoinHandle;
use tracing::warn;

use crate::commands::CliResult;

pub fn export(
    trace: Arc<EventTrace>,
    path: &Path,
    bytes: usize,
) -> std::io::Result<(mpsc::Sender<()>, JoinHandle<CliResult<()>>)> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let file = options.open(path)?;
    let (stop, waiter) = mpsc::channel();
    let task = tokio::task::spawn_blocking(move || {
        let result = write_trace(trace, file, bytes, waiter);
        if let Err(ref err) = result {
            warn!(error = %err, "trace writer stopped");
        }
        result
    });
    Ok((stop, task))
}

fn write_trace(
    trace: Arc<EventTrace>,
    file: File,
    capacity: usize,
    stop: mpsc::Receiver<()>,
) -> CliResult<()> {
    let mut out = BufWriter::new(file);
    let mut size = 0;
    let mut after = 0;
    let mut last_losses = (0, 0);
    let mut backlog = false;
    let mut stopping = false;
    loop {
        if !stopping {
            stopping = if backlog {
                stop.try_recv() != Err(mpsc::TryRecvError::Empty)
            } else {
                stop.recv_timeout(Duration::from_millis(100))
                    != Err(mpsc::RecvTimeoutError::Timeout)
            };
        }
        let batch = trace.read(after, 64);
        let losses = (batch.producer_dropped, batch.overwritten);
        let mut lines = Vec::new();
        for event in &batch.events {
            serde_json::to_writer(&mut lines, event)?;
            lines.push(b'\n');
        }
        let reset = size + lines.len() + 256 > capacity;
        if reset {
            out.flush()?;
            out.get_mut().set_len(0)?;
            out.rewind()?;
            size = 0;
        }
        if size == 0 || last_losses != losses || batch.cursor_gap {
            let status = serde_json::to_vec(&json!({
                "version": 1, "kind": "trace_status", "previous_cursor": after,
                "oldest_sequence": batch.oldest_sequence, "producer_dropped": losses.0,
                "overwritten": losses.1, "cursor_gap": batch.cursor_gap, "file_rotated": reset,
            }))?;
            out.write_all(&status)?;
            out.write_all(b"\n")?;
            size += status.len() + 1;
        }
        out.write_all(&lines)?;
        out.flush()?;
        size += lines.len();
        last_losses = losses;
        after = batch.next_after;
        backlog = batch.events.len() == 64;
        if stopping && !backlog {
            return Ok(());
        }
    }
}

#[derive(Debug, Args)]
pub struct TraceViewArgs {
    pub input: PathBuf,
    #[arg(long, value_enum)]
    pub format: TraceFormat,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum TraceFormat {
    Perfetto,
    Dot,
}

pub fn view(args: TraceViewArgs) -> CliResult<()> {
    let mut out = BufWriter::new(std::io::stdout().lock());
    let mut first = true;
    match args.format {
        TraceFormat::Perfetto => write!(out, "{{\"traceEvents\":[")?,
        TraceFormat::Dot => writeln!(out, "digraph specflow {{")?,
    }
    for line in BufReader::new(File::open(args.input)?).lines() {
        let event: Value = serde_json::from_str(&line?)?;
        let kind = event["kind"].as_str().unwrap_or("unknown");
        match args.format {
            TraceFormat::Perfetto => {
                let Some(ns) = event["mono_ns"].as_u64() else {
                    continue;
                };
                if !first {
                    write!(out, ",")?;
                }
                first = false;
                serde_json::to_writer(
                    &mut out,
                    &json!({
                        "name": kind, "ph": "i", "s": "t",
                        "ts": ns as f64 / 1000.0, "pid": 1, "tid": 1, "args": event,
                    }),
                )?;
            }
            TraceFormat::Dot => {
                let edges: &[(&str, &str, &str, &str)] = match kind {
                    "hypothesis" => &[("intent", "intent", "hypothesis", "hypothesis")],
                    "dispatch" => &[
                        ("hypothesis", "hypothesis", "execution", "spec"),
                        ("operation", "operation", "execution", "spec"),
                        ("execution", "spec", "cache_key", "cache"),
                    ],
                    "transition_prediction" => &[("parent", "operation", "child", "operation")],
                    "context_evidence" => &[("execution", "spec", "turn", "turn")],
                    "agent_cache_key" => &[("cache_key", "cache", "execution", "agent")],
                    _ => &[],
                };
                if kind == "dispatch"
                    && let (Some(parent), Some(child)) =
                        (event["predecessor"].as_u64(), event["execution"].as_u64())
                {
                    writeln!(out, "  \"spec:{parent}\" -> \"spec:{child}\";")?;
                }
                for &(from, from_kind, to, to_kind) in edges {
                    let from = serde_json::to_string(&format!("{from_kind}:{}", event[from]))?;
                    let to = serde_json::to_string(&format!("{to_kind}:{}", event[to]))?;
                    writeln!(out, "  {from} -> {to};")?;
                }
            }
        }
    }
    match args.format {
        TraceFormat::Perfetto => writeln!(out, "]}}")?,
        TraceFormat::Dot => writeln!(out, "}}")?,
    }
    out.flush()?;
    Ok(())
}
