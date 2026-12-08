use std::cmp::Ordering;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::types::SourceVersion;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SyncSourceStatus {
    Active,
    ResyncRequired,
    Stale,
    Revoked,
}

impl SyncSourceStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::ResyncRequired => "resync_required",
            Self::Stale => "stale",
            Self::Revoked => "revoked",
        }
    }

    pub fn parse(raw: &str) -> Result<Self> {
        match raw {
            "active" => Ok(Self::Active),
            "resync_required" => Ok(Self::ResyncRequired),
            "stale" => Ok(Self::Stale),
            "revoked" => Ok(Self::Revoked),
            other => Err(SpecflowError::Storage(format!(
                "unknown sync source status '{other}'"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SyncSourceConfig {
    pub source_id: String,
    pub allowed_fields: Vec<String>,
    pub status: SyncSourceStatus,
}

pub(crate) fn compare_versions(a: &SourceVersion, b: &SourceVersion) -> Ordering {
    let a_str = a.as_str();
    let b_str = b.as_str();
    match (a_str.parse::<u64>(), b_str.parse::<u64>()) {
        (Ok(an), Ok(bn)) => an.cmp(&bn),
        _ => a_str.cmp(b_str),
    }
}

pub(crate) fn is_older_version(incoming: &SourceVersion, current: &SourceVersion) -> bool {
    if current.as_str().is_empty() {
        return false;
    }
    compare_versions(incoming, current) == Ordering::Less
}

pub(crate) fn project_allowed_fields(payload: &Value, allowed_fields: &[String]) -> Value {
    if allowed_fields.is_empty() {
        return payload.clone();
    }
    let Value::Object(map) = payload else {
        return payload.clone();
    };
    let mut filtered = Map::new();
    for field in allowed_fields {
        if let Some(val) = map.get(field) {
            filtered.insert(field.clone(), val.clone());
        }
    }
    Value::Object(filtered)
}

const FTS_STOPWORDS: &[&str] = &[
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "do", "does", "for", "from",
    "get", "have", "how", "i", "in", "is", "it", "me", "my", "of", "on", "or", "please", "tell",
    "that", "the", "this", "to", "what", "when", "where", "who", "will", "with", "would", "you",
    "your", "o", "os", "as", "um", "uma", "de", "do", "da", "dos", "das", "em", "no", "na", "nos",
    "nas", "e", "é", "qual", "quais", "quando", "onde", "como", "que", "minha", "meu", "meus",
    "minhas", "para", "por", "com", "se", "pode", "podes",
];

pub(crate) fn sanitize_fts_query(raw: &str) -> Option<String> {
    let cleaned_tokens: Vec<String> = raw
        .split_whitespace()
        .filter_map(|part| {
            let cleaned: String = part
                .chars()
                .filter(|c| c.is_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            if cleaned.is_empty() {
                None
            } else {
                Some(cleaned)
            }
        })
        .collect();

    if cleaned_tokens.is_empty() {
        return None;
    }

    let content_tokens: Vec<String> = cleaned_tokens
        .iter()
        .filter(|tok| {
            let lower = tok.to_lowercase();
            lower.chars().count() > 1 && !FTS_STOPWORDS.contains(&lower.as_str())
        })
        .map(|tok| format!("\"{tok}\""))
        .collect();

    if !content_tokens.is_empty() {
        Some(content_tokens.join(" OR "))
    } else {
        Some(
            cleaned_tokens
                .into_iter()
                .map(|tok| format!("\"{tok}\""))
                .collect::<Vec<_>>()
                .join(" OR "),
        )
    }
}
