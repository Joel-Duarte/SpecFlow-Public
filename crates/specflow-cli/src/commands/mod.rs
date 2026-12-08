pub mod doctor;
pub mod eval_predictor;
pub mod inspect;
pub mod mock_server;
pub mod serve;
pub mod tools;
pub mod train;

use std::path::{Path, PathBuf};

use specflow_core::config::SpecflowConfig;
use specflow_core::policy::PolicyEngine;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum CliError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("specflow error: {0}")]
    Core(#[from] specflow_core::error::SpecflowError),
    #[error("sidecar error: {0}")]
    Sidecar(#[from] crate::sidecar_ipc::SidecarError),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("{0}")]
    Message(String),
}

pub type CliResult<T> = std::result::Result<T, CliError>;

pub fn load_config(path: &Path) -> CliResult<SpecflowConfig> {
    let raw = std::fs::read_to_string(path)?;
    Ok(SpecflowConfig::from_toml_str(&raw)?)
}

pub fn resolve_policy_path(config_path: Option<&Path>, policy_file: &Path) -> PathBuf {
    if policy_file.is_absolute() || policy_file.exists() {
        return policy_file.to_path_buf();
    }
    if let Some(cfg_dir) = config_path.and_then(Path::parent) {
        let candidate = cfg_dir.join(policy_file);
        if candidate.exists() {
            return candidate;
        }
    }
    policy_file.to_path_buf()
}

pub fn load_policy(path: &Path) -> CliResult<PolicyEngine> {
    let raw = std::fs::read_to_string(path)?;
    Ok(PolicyEngine::from_toml_str(&raw)?)
}
