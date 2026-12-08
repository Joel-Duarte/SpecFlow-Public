use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use specflow_core::error::{Result, SpecflowError};
use specflow_core::types::{AuthContext, PolicyEpoch, PrincipalId, TenantId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnCategory {
    EligibleRead,
    LateArg,
    RevisionCorrection,
    NoTool,
    WritePrepare,
    BargeIn,
}

impl TurnCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EligibleRead => "eligible_read",
            Self::LateArg => "late_arg",
            Self::RevisionCorrection => "revision_correction",
            Self::NoTool => "no_tool",
            Self::WritePrepare => "write_prepare",
            Self::BargeIn => "barge_in",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartialTranscript {
    pub t_ms: u64,
    pub revision: u64,
    pub text: String,
    #[serde(default)]
    pub stable_prefix_bytes: usize,
    #[serde(default)]
    pub is_final: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LocalSyncFixture {
    pub source_id: String,
    pub record_id: String,
    pub source_version: String,
    pub searchable_text: String,
    pub payload: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ApprovalFixture {
    pub grant: bool,
    #[serde(default)]
    pub mutate_args: Option<Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixtureTurn {
    pub id: String,
    pub category: TurnCategory,
    pub tenant: String,
    pub principal: String,
    #[serde(default)]
    pub scopes: Vec<String>,
    #[serde(default = "default_policy_epoch")]
    pub policy_epoch: u64,
    #[serde(default)]
    pub locale: Option<String>,
    #[serde(default)]
    pub timezone: Option<String>,
    pub partials: Vec<PartialTranscript>,
    pub end_of_speech_ms: u64,
    #[serde(default)]
    pub barge_in_ms: Option<u64>,
    #[serde(default)]
    pub expected_tool: Option<String>,
    #[serde(default)]
    pub expected_args: Option<Value>,
    #[serde(default)]
    pub required_facts: Vec<String>,
    #[serde(default = "default_empty_object")]
    pub mock_response: Value,
    #[serde(default)]
    pub local_sync_record: Option<LocalSyncFixture>,
    #[serde(default)]
    pub approval: Option<ApprovalFixture>,
    #[serde(default)]
    pub adversarial: Option<String>,
}

impl FixtureTurn {
    pub fn auth_context(&self, default_locale: &str, default_timezone: &str) -> AuthContext {
        AuthContext {
            tenant: TenantId::new(self.tenant.clone()),
            principal: PrincipalId::new(self.principal.clone()),
            scopes: self.scopes.iter().cloned().collect::<BTreeSet<_>>(),
            policy_epoch: PolicyEpoch(self.policy_epoch),
            locale: self
                .locale
                .clone()
                .unwrap_or_else(|| default_locale.to_owned()),
            timezone: self
                .timezone
                .clone()
                .unwrap_or_else(|| default_timezone.to_owned()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FixtureFile {
    pub name: String,
    #[serde(default = "default_locale")]
    pub locale: String,
    #[serde(default = "default_timezone")]
    pub timezone: String,
    pub turns: Vec<FixtureTurn>,
}

fn default_policy_epoch() -> u64 {
    1
}

fn default_locale() -> String {
    "en-US".to_owned()
}

fn default_timezone() -> String {
    "UTC".to_owned()
}

fn default_empty_object() -> Value {
    Value::Object(serde_json::Map::new())
}

pub fn load_fixtures(path: &Path) -> Result<Vec<FixtureFile>> {
    if path.is_file() {
        return Ok(vec![load_fixture_file(path)?]);
    }
    if !path.is_dir() {
        return Err(SpecflowError::InvalidConfig(format!(
            "fixture path does not exist: {}",
            path.display()
        )));
    }

    let mut json_paths = Vec::new();
    let entries = fs::read_dir(path).map_err(|err| {
        SpecflowError::InvalidConfig(format!("failed to read {}: {err}", path.display()))
    })?;
    for entry in entries {
        let entry = entry.map_err(|err| {
            SpecflowError::InvalidConfig(format!("failed to read directory entry: {err}"))
        })?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("json") {
            json_paths.push(p);
        }
    }
    json_paths.sort();

    if json_paths.is_empty() {
        return Err(SpecflowError::InvalidConfig(format!(
            "no .json fixture files found in {}",
            path.display()
        )));
    }

    let mut fixtures = Vec::with_capacity(json_paths.len());
    for file_path in json_paths {
        fixtures.push(load_fixture_file(&file_path)?);
    }
    Ok(fixtures)
}

pub fn load_fixture_file(path: &Path) -> Result<FixtureFile> {
    let raw = fs::read_to_string(path).map_err(|err| {
        SpecflowError::InvalidConfig(format!("failed to read {}: {err}", path.display()))
    })?;
    serde_json::from_str::<FixtureFile>(&raw).map_err(|err| {
        SpecflowError::InvalidSchema(format!("invalid fixture {}: {err}", path.display()))
    })
}
