use std::collections::BTreeMap;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::error::{Result, SpecflowError};
use crate::telemetry::TraceLevel;

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpecflowConfig {
    pub engine: EngineConfig,
    pub audio: AudioConfig,
    pub prediction: PredictionConfig,
    pub speculation: SpeculationConfig,
    pub memory: MemoryConfig,
    pub context: ContextConfig,
    pub mcp: McpConfig,
    pub telemetry: TelemetryConfig,
}

impl SpecflowConfig {
    pub fn from_toml_str(input: &str) -> Result<Self> {
        let cfg: Self = toml::from_str(input)
            .map_err(|err| SpecflowError::InvalidConfig(format!("toml parse error: {err}")))?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if !(64..=65_536).contains(&self.telemetry.trace_capacity)
            || !(65_536..=1_073_741_824).contains(&self.telemetry.trace_file_bytes)
            || (self.telemetry.trace_jsonl.is_some()
                && self.telemetry.trace_level == TraceLevel::Off)
        {
            return Err(SpecflowError::InvalidConfig(
                "invalid telemetry trace capacity, file limit or export level".to_owned(),
            ));
        }
        if self.engine.max_parallel_tools == 0 {
            return Err(SpecflowError::InvalidConfig(
                "engine.max_parallel_tools must be >= 1".to_owned(),
            ));
        }
        if self.engine.profile == ComputeProfile::Micro && self.engine.device != ComputeDevice::Cpu
        {
            return Err(SpecflowError::InvalidConfig(
                "engine.profile = \"micro\" requires engine.device = \"cpu\"".to_owned(),
            ));
        }
        if self.engine.allow_oracle_prefetch && self.engine.mode == OperationMode::Observe {
            return Err(SpecflowError::InvalidConfig(
                "engine.allow_oracle_prefetch cannot be enabled in observe mode".to_owned(),
            ));
        }
        if !matches!(
            self.prediction.backend.as_str(),
            "rules_then_sparse" | "schema_only"
        ) {
            return Err(SpecflowError::InvalidConfig(
                "prediction.backend must be rules_then_sparse or schema_only".to_owned(),
            ));
        }
        if self.prediction.max_candidates == 0 {
            return Err(SpecflowError::InvalidConfig(
                "prediction.max_candidates must be >= 1".to_owned(),
            ));
        }
        if self.speculation.transparent_beam && !(1..=32).contains(&self.prediction.max_candidates)
        {
            return Err(SpecflowError::InvalidConfig(
                "transparent beam width must be in 1..=32".to_owned(),
            ));
        }
        if self.speculation.dependent_prediction != DependentPrediction::Fixed
            && (!self.speculation.transparent_beam || self.engine.mode == OperationMode::Observe)
        {
            return Err(SpecflowError::InvalidConfig(
                "adaptive dependent prediction requires beam mode with speculation enabled"
                    .to_owned(),
            ));
        }
        if self.speculation.dependent_dispatch == DependentDispatch::FreshnessAware
            && self.speculation.dependent_prediction != DependentPrediction::Continuous
        {
            return Err(SpecflowError::InvalidConfig(
                "freshness-aware dependent dispatch requires continuous prediction".to_owned(),
            ));
        }
        if !(0.0..=1.0).contains(&self.prediction.min_joint_confidence) {
            return Err(SpecflowError::InvalidConfig(
                "prediction.min_joint_confidence must be in [0.0, 1.0]".to_owned(),
            ));
        }
        if self.speculation.max_calls_per_turn == 0 {
            return Err(SpecflowError::InvalidConfig(
                "speculation.max_calls_per_turn must be >= 1".to_owned(),
            ));
        }
        if self.memory.max_cache_mib == 0 {
            return Err(SpecflowError::InvalidConfig(
                "memory.max_cache_mib must be >= 1".to_owned(),
            ));
        }
        if self.memory.encrypt_at_rest {
            return Err(SpecflowError::InvalidConfig(
                "memory.encrypt_at_rest is not supported without a configured cipher".to_owned(),
            ));
        }
        if self.memory.persist_private_data && self.memory.storage_path.is_none() {
            return Err(SpecflowError::InvalidConfig(
                "memory.persist_private_data = true requires memory.storage_path".to_owned(),
            ));
        }
        if self.context.max_tokens == 0 {
            return Err(SpecflowError::InvalidConfig(
                "context.max_tokens must be >= 1".to_owned(),
            ));
        }
        if let Some(ref_date) = self.engine.reference_date.as_deref()
            && chrono::NaiveDate::parse_from_str(ref_date.trim(), "%Y-%m-%d").is_err()
        {
            return Err(SpecflowError::InvalidConfig(
                "engine.reference_date must be YYYY-MM-DD".to_owned(),
            ));
        }
        if self.mcp.transport == McpTransport::StreamableHttp
            && !is_loopback_addr(&self.mcp.bind_addr)
        {
            return Err(SpecflowError::InvalidConfig(
                "research alpha restricts Streamable HTTP mcp.bind_addr to loopback addresses (127.0.0.1, ::1, localhost) for single-user deployment".to_owned(),
            ));
        }
        Ok(())
    }
}

fn is_loopback_addr(addr: &str) -> bool {
    let host = addr
        .rsplit_once(':')
        .map(|(h, _)| h)
        .unwrap_or(addr)
        .trim_matches(|c| c == '[' || c == ']');
    matches!(host, "127.0.0.1" | "::1" | "localhost")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeProfile {
    Micro,
    Turbo,
    Adaptive,
    Native,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComputeDevice {
    Cpu,
    Gpu,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationMode {
    Observe,
    Transparent,
    Inject,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineConfig {
    pub profile: ComputeProfile,
    pub device: ComputeDevice,
    pub mode: OperationMode,
    pub max_parallel_tools: usize,
    pub fail_open_for_agent_audio: bool,
    pub allow_oracle_prefetch: bool,
    pub reference_date: Option<String>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            profile: ComputeProfile::Micro,
            device: ComputeDevice::Cpu,
            mode: OperationMode::Transparent,
            max_parallel_tools: 3,
            fail_open_for_agent_audio: true,
            allow_oracle_prefetch: false,
            reference_date: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AudioConfig {
    pub source: String,
    pub observe_input: bool,
    pub observe_output: bool,
    pub modify_output: bool,
    pub store_raw_audio: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            source: "host_events".to_owned(),
            observe_input: true,
            observe_output: true,
            modify_output: false,
            store_raw_audio: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PredictionConfig {
    pub backend: String,
    pub schema_slot_extraction: bool,
    pub max_candidates: usize,
    pub min_joint_confidence: f32,
    pub adaptive_utility: bool,
    pub parallel_arg_hypotheses: bool,
    pub weights_path: Option<PathBuf>,
    pub argument_candidates: BTreeMap<String, BTreeMap<String, Vec<serde_json::Value>>>,
}

impl Default for PredictionConfig {
    fn default() -> Self {
        Self {
            backend: "rules_then_sparse".to_owned(),
            schema_slot_extraction: false,
            max_candidates: 3,
            min_joint_confidence: 0.85,
            adaptive_utility: true,
            parallel_arg_hypotheses: true,
            weights_path: None,
            argument_candidates: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependentPrediction {
    #[default]
    Fixed,
    Adaptive,
    Historical,
    Continuous,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DependentDispatch {
    #[default]
    Immediate,
    FreshnessAware,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeculationPolicyProfile {
    Conservative,
    Balanced,
    Aggressive,
    Adaptive,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpeculationConfig {
    pub policy_file: PathBuf,
    pub coalesce_requests: bool,
    pub require_valid_arguments: bool,
    pub transparent_beam: bool,
    pub dependent_prediction: DependentPrediction,
    pub dependent_dispatch: DependentDispatch,
    pub max_calls_per_turn: usize,
    pub max_cost_units_per_turn: Option<f64>,
    pub policy_profile: Option<SpeculationPolicyProfile>,
}

impl Default for SpeculationConfig {
    fn default() -> Self {
        Self {
            policy_file: PathBuf::from("tool-policy.toml"),
            coalesce_requests: true,
            require_valid_arguments: true,
            transparent_beam: false,
            dependent_prediction: DependentPrediction::Fixed,
            dependent_dispatch: DependentDispatch::Immediate,
            max_calls_per_turn: 4,
            max_cost_units_per_turn: None,
            policy_profile: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct MemoryConfig {
    pub sync_enabled: bool,
    pub max_cache_mib: usize,
    pub persist_private_data: bool,
    pub encrypt_at_rest: bool,
    pub storage_path: Option<PathBuf>,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            sync_enabled: false,
            max_cache_mib: 64,
            persist_private_data: false,
            encrypt_at_rest: false,
            storage_path: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextConfig {
    pub enabled: bool,
    pub wait_for_evidence: bool,
    pub max_tokens: usize,
    pub fallback_to_normal_tools: bool,
}

impl Default for ContextConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            wait_for_evidence: true,
            max_tokens: 384,
            fallback_to_normal_tools: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum McpTransport {
    Stdio,
    StreamableHttp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct McpConfig {
    pub transport: McpTransport,
    pub bind_addr: String,
    pub auth_token: Option<String>,
    pub expose_prepared_selector: bool,
}

impl Default for McpConfig {
    fn default() -> Self {
        Self {
            transport: McpTransport::Stdio,
            bind_addr: "127.0.0.1:8787".to_owned(),
            auth_token: None,
            expose_prepared_selector: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TelemetryConfig {
    pub redact: bool,
    pub record_audio: bool,
    pub trace_level: TraceLevel,
    pub trace_capacity: usize,
    pub trace_jsonl: Option<PathBuf>,
    pub trace_file_bytes: usize,
}

impl Default for TelemetryConfig {
    fn default() -> Self {
        Self {
            redact: true,
            record_audio: false,
            trace_level: TraceLevel::Off,
            trace_capacity: 4096,
            trace_jsonl: None,
            trace_file_bytes: 8 * 1024 * 1024,
        }
    }
}
