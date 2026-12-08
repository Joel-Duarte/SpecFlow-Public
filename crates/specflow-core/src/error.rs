use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpecflowError {
    #[error("unauthorized: {0}")]
    Unauthorized(String),
    #[error("unavailable: {0}")]
    Unavailable(String),
    #[error("stale: {0}")]
    Stale(String),
    #[error("invalid schema: {0}")]
    InvalidSchema(String),
    #[error("timeout: {0}")]
    Timeout(String),
    #[error("cancelled: {0}")]
    Cancelled(String),
    #[error("budget exhausted: {0}")]
    BudgetExhausted(String),
    #[error("unknown commit outcome for action {action_id}: {reason}")]
    UnknownCommitOutcome { action_id: String, reason: String },
    #[error("invalid config: {0}")]
    InvalidConfig(String),
    #[error("storage error: {0}")]
    Storage(String),
    #[error("protocol error: {0}")]
    Protocol(String),
}

pub type Result<T> = std::result::Result<T, SpecflowError>;
