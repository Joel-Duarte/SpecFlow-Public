use std::collections::BTreeMap;
use std::path::Path;

use chrono::Utc;
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::traits::{ActionState, BoxFuture, PreparedActionRecord, WriteLedger};
use specflow_core::types::{
    ActionId, CanonicalArgs, PolicyEpoch, PrincipalId, SchemaVersion, SourceVersion, TenantId,
    ToolId,
};

use crate::{SqliteWorker, format_ts, parse_ts, sqlite_err};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecoveryReport {
    pub expired_drafts: Vec<ActionId>,
    pub unknown_outcomes: Vec<ActionId>,
}

#[derive(Debug, Clone)]
pub struct SqliteWriteLedger {
    worker: SqliteWorker,
}

impl SqliteWriteLedger {
    pub fn open_in_memory() -> Result<Self> {
        Ok(Self {
            worker: SqliteWorker::open_in_memory()?,
        })
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Ok(Self {
            worker: SqliteWorker::open(path)?,
        })
    }

    pub fn from_worker(worker: SqliteWorker) -> Self {
        Self { worker }
    }

    pub fn worker(&self) -> &SqliteWorker {
        &self.worker
    }

    pub async fn recover_on_startup(&self) -> Result<RecoveryReport> {
        self.worker
            .execute(move |conn| {
                set_synchronous_full(conn)?;
                let tx = conn.transaction().map_err(sqlite_err)?;
                let now = format_ts(Utc::now());

                let mut expired_drafts = Vec::new();
                {
                    let mut stmt = tx
                        .prepare(
                            "SELECT action_id, state FROM prepared_actions
                             WHERE state IN ('draft', 'prepared')",
                        )
                        .map_err(sqlite_err)?;
                    let rows = stmt
                        .query_map([], |row| {
                            Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?))
                        })
                        .map_err(sqlite_err)?;
                    for row in rows {
                        let (id, prev_state) = row.map_err(sqlite_err)?;
                        expired_drafts.push((ActionId::new(id), prev_state));
                    }
                }

                for (action_id, prev_state) in &expired_drafts {
                    let detail = "expired on startup recovery";
                    tx.execute(
                        "UPDATE prepared_actions
                         SET state = 'expired', detail = ?1, updated_at = ?2
                         WHERE action_id = ?3",
                        params![detail, now, action_id.as_str()],
                    )
                    .map_err(sqlite_err)?;
                    tx.execute(
                        "INSERT INTO action_audit_log (action_id, from_state, to_state, detail, recorded_at)
                         VALUES (?1, ?2, 'expired', ?3, ?4)",
                        params![action_id.as_str(), prev_state, detail, now],
                    )
                    .map_err(sqlite_err)?;
                }

                let mut unknown_outcomes = Vec::new();
                {
                    let mut stmt = tx
                        .prepare(
                            "SELECT action_id FROM prepared_actions WHERE state = 'committing'",
                        )
                        .map_err(sqlite_err)?;
                    let rows = stmt
                        .query_map([], |row| row.get::<_, String>(0))
                        .map_err(sqlite_err)?;
                    for row in rows {
                        unknown_outcomes.push(ActionId::new(row.map_err(sqlite_err)?));
                    }
                }

                for action_id in &unknown_outcomes {
                    let detail = "in-flight commit interrupted by restart; reconciliation required";
                    tx.execute(
                        "UPDATE prepared_actions
                         SET state = 'unknown_outcome', detail = ?1, updated_at = ?2
                         WHERE action_id = ?3",
                        params![detail, now, action_id.as_str()],
                    )
                    .map_err(sqlite_err)?;
                    tx.execute(
                        "INSERT INTO action_audit_log (action_id, from_state, to_state, detail, recorded_at)
                         VALUES (?1, 'committing', 'unknown_outcome', ?2, ?3)",
                        params![action_id.as_str(), detail, now],
                    )
                    .map_err(sqlite_err)?;
                }

                tx.commit().map_err(sqlite_err)?;

                Ok(RecoveryReport {
                    expired_drafts: expired_drafts.into_iter().map(|(id, _)| id).collect(),
                    unknown_outcomes,
                })
            })
            .await
    }
}

impl WriteLedger for SqliteWriteLedger {
    fn create_draft(&self, record: PreparedActionRecord) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let source_versions_json =
                        serde_json::to_string(&record.source_versions).map_err(|err| {
                            SpecflowError::Storage(format!(
                                "failed to serialize source_versions: {err}"
                            ))
                        })?;
                    let state_str = action_state_to_str(record.state);
                    let now = format_ts(Utc::now());

                    let tx = conn.transaction().map_err(sqlite_err)?;
                    tx.execute(
                        "INSERT INTO prepared_actions (
                            action_id, tenant_id, principal_id, tool_id, schema_version,
                            canonical_args, human_preview, plan_hash, source_versions_json,
                            policy_epoch, idempotency_key, state, created_at, expires_at,
                            detail, updated_at
                         ) VALUES (
                            ?1, ?2, ?3, ?4, ?5,
                            ?6, ?7, ?8, ?9,
                            ?10, ?11, ?12, ?13, ?14,
                            ?15, ?16
                         )",
                        params![
                            record.action_id.as_str(),
                            record.tenant.as_str(),
                            record.principal.as_str(),
                            record.tool.as_str(),
                            record.schema_version.as_str(),
                            record.canonical_args.as_str(),
                            record.human_preview,
                            record.plan_hash,
                            source_versions_json,
                            record.policy_epoch.0 as i64,
                            record.idempotency_key,
                            state_str,
                            format_ts(record.created_at),
                            format_ts(record.expires_at),
                            record.detail,
                            now,
                        ],
                    )
                    .map_err(sqlite_err)?;

                    tx.execute(
                        "INSERT INTO action_audit_log (action_id, from_state, to_state, detail, recorded_at)
                         VALUES (?1, NULL, ?2, ?3, ?4)",
                        params![record.action_id.as_str(), state_str, record.detail, now],
                    )
                    .map_err(sqlite_err)?;

                    tx.commit().map_err(sqlite_err)?;
                    Ok(())
                })
                .await
        })
    }

    fn transition(
        &self,
        action_id: ActionId,
        from: ActionState,
        to: ActionState,
        detail: Option<String>,
    ) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    if is_durable_commit_state(to) {
                        set_synchronous_full(conn)?;
                    }
                    let from_str = action_state_to_str(from);
                    let to_str = action_state_to_str(to);
                    let now = format_ts(Utc::now());

                    let tx = conn.transaction().map_err(sqlite_err)?;
                    let updated = tx
                        .execute(
                            "UPDATE prepared_actions
                             SET state = ?1, detail = ?2, updated_at = ?3
                             WHERE action_id = ?4 AND state = ?5",
                            params![to_str, detail, now, action_id.as_str(), from_str],
                        )
                        .map_err(sqlite_err)?;

                    if updated == 0 {
                        return Err(SpecflowError::Stale(format!(
                            "action '{}' not in expected state '{}'",
                            action_id, from_str
                        )));
                    }

                    tx.execute(
                        "INSERT INTO action_audit_log (action_id, from_state, to_state, detail, recorded_at)
                         VALUES (?1, ?2, ?3, ?4, ?5)",
                        params![action_id.as_str(), from_str, to_str, detail, now],
                    )
                    .map_err(sqlite_err)?;

                    tx.commit().map_err(sqlite_err)?;
                    Ok(())
                })
                .await
        })
    }

    fn get(&self, action_id: ActionId) -> BoxFuture<'_, Result<Option<PreparedActionRecord>>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let row = conn
                        .query_row(
                            "SELECT action_id, tenant_id, principal_id, tool_id, schema_version,
                                    canonical_args, human_preview, plan_hash, source_versions_json,
                                    policy_epoch, idempotency_key, state, created_at, expires_at,
                                    detail
                             FROM prepared_actions
                             WHERE action_id = ?1",
                            params![action_id.as_str()],
                            row_to_action,
                        )
                        .optional()
                        .map_err(sqlite_err)?;

                    row.transpose()
                })
                .await
        })
    }

    fn list_unresolved(&self) -> BoxFuture<'_, Result<Vec<PreparedActionRecord>>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let mut stmt = conn
                        .prepare(
                            "SELECT action_id, tenant_id, principal_id, tool_id, schema_version,
                                    canonical_args, human_preview, plan_hash, source_versions_json,
                                    policy_epoch, idempotency_key, state, created_at, expires_at,
                                    detail
                             FROM prepared_actions
                             WHERE state IN (
                                'draft', 'prepared', 'intent_verified',
                                'authorized', 'committing', 'unknown_outcome'
                             )
                             ORDER BY created_at ASC",
                        )
                        .map_err(sqlite_err)?;
                    let rows = stmt.query_map([], row_to_action).map_err(sqlite_err)?;
                    let mut out = Vec::new();
                    for row in rows {
                        out.push(row.map_err(sqlite_err)??);
                    }
                    Ok(out)
                })
                .await
        })
    }

    fn mark_unknown_outcome(
        &self,
        action_id: ActionId,
        reason: String,
    ) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    set_synchronous_full(conn)?;
                    let tx = conn.transaction().map_err(sqlite_err)?;
                    let current: Option<String> = tx
                        .query_row(
                            "SELECT state FROM prepared_actions WHERE action_id = ?1",
                            params![action_id.as_str()],
                            |row| row.get(0),
                        )
                        .optional()
                        .map_err(sqlite_err)?;

                    let Some(prev_state) = current else {
                        return Err(SpecflowError::Stale(format!(
                            "action '{}' not found",
                            action_id
                        )));
                    };

                    let now = format_ts(Utc::now());
                    tx.execute(
                        "UPDATE prepared_actions
                         SET state = 'unknown_outcome', detail = ?1, updated_at = ?2
                         WHERE action_id = ?3",
                        params![reason, now, action_id.as_str()],
                    )
                    .map_err(sqlite_err)?;

                    tx.execute(
                        "INSERT INTO action_audit_log (action_id, from_state, to_state, detail, recorded_at)
                         VALUES (?1, ?2, 'unknown_outcome', ?3, ?4)",
                        params![action_id.as_str(), prev_state, reason, now],
                    )
                    .map_err(sqlite_err)?;

                    tx.commit().map_err(sqlite_err)?;
                    Ok(())
                })
                .await
        })
    }

    fn reconcile(
        &self,
        action_id: ActionId,
        final_state: ActionState,
        detail: String,
    ) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            match final_state {
                ActionState::Committed
                | ActionState::Failed
                | ActionState::Cancelled
                | ActionState::Rejected => {}
                other => {
                    return Err(SpecflowError::InvalidConfig(format!(
                        "cannot reconcile action '{}' to non-terminal state '{:?}'",
                        action_id, other
                    )));
                }
            }

            self.transition(
                action_id,
                ActionState::UnknownOutcome,
                final_state,
                Some(detail),
            )
            .await
        })
    }
}

fn set_synchronous_full(conn: &Connection) -> Result<()> {
    conn.execute_batch("PRAGMA synchronous = FULL;")
        .map_err(sqlite_err)
}

fn is_durable_commit_state(state: ActionState) -> bool {
    matches!(
        state,
        ActionState::Committing | ActionState::Committed | ActionState::UnknownOutcome
    )
}

fn action_state_to_str(state: ActionState) -> &'static str {
    match state {
        ActionState::Draft => "draft",
        ActionState::Prepared => "prepared",
        ActionState::IntentVerified => "intent_verified",
        ActionState::Authorized => "authorized",
        ActionState::Committing => "committing",
        ActionState::Committed => "committed",
        ActionState::Revised => "revised",
        ActionState::Expired => "expired",
        ActionState::Rejected => "rejected",
        ActionState::Cancelled => "cancelled",
        ActionState::Failed => "failed",
        ActionState::UnknownOutcome => "unknown_outcome",
    }
}

fn parse_action_state(raw: &str) -> Result<ActionState> {
    match raw {
        "draft" => Ok(ActionState::Draft),
        "prepared" => Ok(ActionState::Prepared),
        "intent_verified" => Ok(ActionState::IntentVerified),
        "authorized" => Ok(ActionState::Authorized),
        "committing" => Ok(ActionState::Committing),
        "committed" => Ok(ActionState::Committed),
        "revised" => Ok(ActionState::Revised),
        "expired" => Ok(ActionState::Expired),
        "rejected" => Ok(ActionState::Rejected),
        "cancelled" => Ok(ActionState::Cancelled),
        "failed" => Ok(ActionState::Failed),
        "unknown_outcome" => Ok(ActionState::UnknownOutcome),
        other => Err(SpecflowError::Storage(format!(
            "unknown action state '{other}'"
        ))),
    }
}

fn row_to_action(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<PreparedActionRecord>> {
    let action_id: String = row.get(0)?;
    let tenant: String = row.get(1)?;
    let principal: String = row.get(2)?;
    let tool: String = row.get(3)?;
    let schema_version: String = row.get(4)?;
    let canonical_args_raw: String = row.get(5)?;
    let human_preview: String = row.get(6)?;
    let plan_hash: String = row.get(7)?;
    let source_versions_json: String = row.get(8)?;
    let policy_epoch: i64 = row.get(9)?;
    let idempotency_key: String = row.get(10)?;
    let state_raw: String = row.get(11)?;
    let created_at: String = row.get(12)?;
    let expires_at: String = row.get(13)?;
    let detail: Option<String> = row.get(14)?;

    let parsed = (|| -> Result<PreparedActionRecord> {
        let args_val: serde_json::Value = serde_json::from_str(&canonical_args_raw)
            .map_err(|err| SpecflowError::Storage(format!("invalid canonical_args: {err}")))?;
        let canonical_args = CanonicalArgs::from_value(&args_val)?;
        let source_versions: BTreeMap<String, SourceVersion> =
            serde_json::from_str(&source_versions_json).map_err(|err| {
                SpecflowError::Storage(format!("invalid source_versions_json: {err}"))
            })?;

        Ok(PreparedActionRecord {
            action_id: ActionId::new(action_id),
            tenant: TenantId::new(tenant),
            principal: PrincipalId::new(principal),
            tool: ToolId::new(tool),
            schema_version: SchemaVersion::new(schema_version),
            canonical_args,
            human_preview,
            plan_hash,
            source_versions,
            policy_epoch: PolicyEpoch(u64::try_from(policy_epoch).unwrap_or(0)),
            idempotency_key,
            state: parse_action_state(&state_raw)?,
            created_at: parse_ts(&created_at)?,
            expires_at: parse_ts(&expires_at)?,
            detail,
        })
    })();

    Ok(parsed)
}
