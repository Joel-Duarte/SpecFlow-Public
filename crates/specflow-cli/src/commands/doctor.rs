use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use chrono::{Duration, Utc};
use clap::{Args, ValueEnum};
use serde::Serialize;
use serde_json::json;
use specflow_core::traits::{KnowledgeQuery, KnowledgeRecord, LocalKnowledgeStore};
use specflow_core::types::{AuthContext, PolicyEpoch, PrincipalId, SourceVersion, TenantId};
use specflow_memory::{SqliteKnowledgeStore, SyncSourceConfig, SyncSourceStatus};

use crate::commands::{CliError, CliResult, load_config, load_policy, resolve_policy_path};

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeviceArg {
    Cpu,
    Gpu,
}

#[derive(Debug, Args)]
pub struct DoctorArgs {
    #[arg(long, value_enum, default_value_t = DeviceArg::Cpu)]
    pub device: DeviceArg,
    #[arg(long)]
    pub config: Option<PathBuf>,
    #[arg(long)]
    pub policy: Option<PathBuf>,
    #[arg(long)]
    pub json: bool,
}

#[derive(Debug, Serialize)]
pub struct DoctorReport {
    pub requested_device: DeviceArg,
    pub cpu_only_active: bool,
    pub build_profile: String,
    pub cpu_cores: usize,
    pub total_ram_mib: Option<u64>,
    pub available_ram_mib: Option<u64>,
    pub gpu_detected_readonly: bool,
    pub sqlite_fts5_ok: bool,
    pub config_ok: Option<bool>,
    pub policy_ok: Option<bool>,
    pub notes: Vec<String>,
}

pub async fn run(args: DoctorArgs) -> CliResult<()> {
    let report = run_diagnostics(&args).await?;
    if args.json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("SpecFlow Doctor");
    println!("  build_profile:         {}", report.build_profile);
    println!("  requested_device:      {:?}", report.requested_device);
    println!("  cpu_only_active:       {}", report.cpu_only_active);
    println!("  cpu_cores:             {}", report.cpu_cores);
    if let Some(total) = report.total_ram_mib {
        let avail = report.available_ram_mib.unwrap_or(0);
        println!("  memory_mib:            {avail} available / {total} total");
    }
    println!(
        "  gpu_detected_readonly: {} (no VRAM allocated)",
        report.gpu_detected_readonly
    );
    println!(
        "  sqlite_fts5_self_test: {}",
        if report.sqlite_fts5_ok {
            "ok"
        } else {
            "failed"
        }
    );
    if let Some(ok) = report.config_ok {
        println!(
            "  config_validation:     {}",
            if ok { "ok" } else { "failed" }
        );
    }
    if let Some(ok) = report.policy_ok {
        println!(
            "  policy_validation:     {}",
            if ok { "ok" } else { "failed" }
        );
    }
    for note in &report.notes {
        println!("  note: {note}");
    }

    Ok(())
}

pub async fn run_diagnostics(args: &DoctorArgs) -> CliResult<DoctorReport> {
    let cpu_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let (total_ram_mib, available_ram_mib) = read_meminfo_mib();
    let gpu_detected_readonly = detect_gpu_readonly();
    let build_profile = if cfg!(debug_assertions) {
        "debug".to_owned()
    } else {
        "release".to_owned()
    };

    let mut notes = Vec::new();
    if args.device == DeviceArg::Gpu {
        notes.push(
            "micro profile runs CPU-only; GPU execution is deferred and no VRAM was allocated"
                .to_owned(),
        );
    }

    let sqlite_fts5_ok = run_sqlite_fts5_self_test().await?;

    let mut config_ok = None;
    let mut policy_ok = None;

    let mut resolved_policy = args.policy.clone();
    if let Some(cfg_path) = args.config.as_deref() {
        let cfg = load_config(cfg_path)?;
        config_ok = Some(true);
        if resolved_policy.is_none() {
            resolved_policy = Some(resolve_policy_path(
                Some(cfg_path),
                &cfg.speculation.policy_file,
            ));
        }
    }

    if let Some(policy_path) = resolved_policy.as_deref() {
        let _ = load_policy(policy_path)?;
        policy_ok = Some(true);
    }

    Ok(DoctorReport {
        requested_device: args.device,
        cpu_only_active: true,
        build_profile,
        cpu_cores,
        total_ram_mib,
        available_ram_mib,
        gpu_detected_readonly,
        sqlite_fts5_ok,
        config_ok,
        policy_ok,
        notes,
    })
}

async fn run_sqlite_fts5_self_test() -> CliResult<bool> {
    let store = SqliteKnowledgeStore::open_in_memory()?;
    store
        .register_source(SyncSourceConfig {
            source_id: "doctor".to_owned(),
            allowed_fields: vec!["status".to_owned()],
            status: SyncSourceStatus::Active,
        })
        .await?;

    let auth = AuthContext {
        tenant: TenantId::new("doctor"),
        principal: PrincipalId::new("self-test"),
        scopes: BTreeSet::from(["doctor.read".to_owned()]),
        policy_epoch: PolicyEpoch(1),
        locale: "en-US".to_owned(),
        timezone: "UTC".to_owned(),
    };
    let now = Utc::now();
    let rec = KnowledgeRecord {
        tenant: auth.tenant.clone(),
        principal: auth.principal.clone(),
        scope_fingerprint: auth.scope_fingerprint(),
        source_id: "doctor".to_owned(),
        record_id: "fts-probe".to_owned(),
        provenance: "doctor://self-test".to_owned(),
        source_version: SourceVersion::new("1"),
        policy_epoch: auth.policy_epoch,
        observed_at: now,
        expires_at: now + Duration::seconds(60),
        payload: json!({ "status": "healthy" }),
        searchable_text: "specflow sqlite fts5 probe".to_owned(),
    };
    store
        .upsert_records("doctor".to_owned(), vec![rec], None)
        .await?;

    let hits = store
        .query_view(KnowledgeQuery {
            auth,
            source_id: Some("doctor".to_owned()),
            text_query: Some("fts5 probe".to_owned()),
            limit: 5,
            now_wall: Utc::now(),
        })
        .await?;

    if hits.len() != 1 {
        return Err(CliError::Message(format!(
            "sqlite fts5 self-test expected 1 hit, got {}",
            hits.len()
        )));
    }
    Ok(true)
}

fn read_meminfo_mib() -> (Option<u64>, Option<u64>) {
    let Ok(raw) = std::fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = parse_kib(rest);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = parse_kib(rest);
        }
    }
    (total_kib.map(|k| k / 1024), avail_kib.map(|k| k / 1024))
}

fn parse_kib(rest: &str) -> Option<u64> {
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

fn detect_gpu_readonly() -> bool {
    if Path::new("/dev/nvidia0").exists() {
        return true;
    }
    Path::new("/sys/class/drm/card0/device/vendor").exists()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn doctor_self_test_passes_on_cpu() {
        let args = DoctorArgs {
            device: DeviceArg::Cpu,
            config: None,
            policy: None,
            json: false,
        };
        let report = run_diagnostics(&args).await.expect("doctor diagnostics");
        assert!(report.cpu_only_active);
        assert!(report.cpu_cores >= 1);
        assert!(report.sqlite_fts5_ok);
    }
}
