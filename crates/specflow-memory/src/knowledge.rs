use std::path::Path;

use chrono::Utc;
use rusqlite::{OptionalExtension, Transaction, params};
use specflow_core::error::{Result, SpecflowError};
use specflow_core::traits::{
    BoxFuture, KnowledgeQuery, KnowledgeRecord, LocalKnowledgeStore, SyncCursor, SyncDelta,
};
use specflow_core::types::{PolicyEpoch, PrincipalId, SourceVersion, TenantId};

use crate::sync::{
    SyncSourceConfig, SyncSourceStatus, is_older_version, project_allowed_fields,
    sanitize_fts_query,
};
use crate::{SqliteWorker, format_ts, parse_ts, sqlite_err};

#[derive(Debug, Clone)]
pub struct SqliteKnowledgeStore {
    worker: SqliteWorker,
}

impl SqliteKnowledgeStore {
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

    pub async fn register_source(&self, config: SyncSourceConfig) -> Result<()> {
        self.worker
            .execute(move |conn| {
                let allowed_json = serde_json::to_string(&config.allowed_fields).map_err(|e| {
                    SpecflowError::Storage(format!("failed to serialize allowed_fields: {e}"))
                })?;
                let now = format_ts(Utc::now());
                conn.execute(
                    "INSERT INTO sync_sources (source_id, allowed_fields_json, status, updated_at)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(source_id) DO UPDATE SET
                         allowed_fields_json = excluded.allowed_fields_json,
                         status = excluded.status,
                         updated_at = excluded.updated_at",
                    params![config.source_id, allowed_json, config.status.as_str(), now],
                )
                .map_err(sqlite_err)?;
                Ok(())
            })
            .await
    }

    pub async fn source_status(&self, source_id: String) -> Result<Option<SyncSourceStatus>> {
        self.worker
            .execute(move |conn| {
                let raw: Option<String> = conn
                    .query_row(
                        "SELECT status FROM sync_sources WHERE source_id = ?1",
                        params![source_id],
                        |row| row.get(0),
                    )
                    .optional()
                    .map_err(sqlite_err)?;
                raw.map(|s| SyncSourceStatus::parse(&s)).transpose()
            })
            .await
    }

    pub async fn bootstrap_snapshot(
        &self,
        source_id: String,
        records: Vec<KnowledgeRecord>,
        cursor: SyncCursor,
    ) -> Result<usize> {
        self.worker
            .execute(move |conn| {
                let tx = conn.transaction().map_err(sqlite_err)?;
                let allowed_fields = load_or_create_source(&tx, &source_id)?;
                tx.execute(
                    "DELETE FROM knowledge_records WHERE source_id = ?1",
                    params![source_id],
                )
                .map_err(sqlite_err)?;

                let mut written = 0usize;
                for record in records {
                    if record.source_id != source_id {
                        return Err(SpecflowError::InvalidConfig(format!(
                            "record source_id '{}' does not match snapshot source '{}'",
                            record.source_id, source_id
                        )));
                    }
                    upsert_record_tx(&tx, &record, &allowed_fields)?;
                    written += 1;
                }

                update_cursor_tx(&tx, &source_id, &cursor, SyncSourceStatus::Active)?;
                tx.commit().map_err(sqlite_err)?;
                Ok(written)
            })
            .await
    }

    pub async fn delete_record(&self, source_id: String, record_id: String) -> Result<usize> {
        self.worker
            .execute(move |conn| {
                let removed = conn
                    .execute(
                        "DELETE FROM knowledge_records WHERE source_id = ?1 AND record_id = ?2",
                        params![source_id, record_id],
                    )
                    .map_err(sqlite_err)?;
                Ok(removed)
            })
            .await
    }

    pub async fn purge_source(&self, source_id: String) -> Result<usize> {
        self.delete_source(source_id).await
    }
}

impl LocalKnowledgeStore for SqliteKnowledgeStore {
    fn query_view(&self, query: KnowledgeQuery) -> BoxFuture<'_, Result<Vec<KnowledgeRecord>>> {
        Box::pin(async move {
            if !query.auth.is_identified() {
                return Err(SpecflowError::Unauthorized(
                    "missing tenant or principal identity".to_owned(),
                ));
            }
            let scope_fp = query.auth.scope_fingerprint();
            let now_str = format_ts(query.now_wall);
            let limit = i64::try_from(query.limit.max(1)).unwrap_or(100);

            self.worker
                .execute(move |conn| {
                    if let Some(ref src) = query.source_id {
                        let status: Option<String> = conn
                            .query_row(
                                "SELECT status FROM sync_sources WHERE source_id = ?1",
                                params![src],
                                |row| row.get(0),
                            )
                            .optional()
                            .map_err(sqlite_err)?;
                        match status.as_deref() {
                            Some("active") => {}
                            Some("revoked") => {
                                return Err(SpecflowError::Unauthorized(format!(
                                    "source '{src}' is revoked"
                                )));
                            }
                            Some("resync_required") | Some("stale") => {
                                return Err(SpecflowError::Stale(format!(
                                    "source '{src}' requires resync or is stale"
                                )));
                            }
                            Some(other) => {
                                return Err(SpecflowError::Storage(format!(
                                    "unknown source status '{other}'"
                                )));
                            }
                            None => return Ok(Vec::new()),
                        }
                    }

                    let fts_query = query.text_query.as_deref().and_then(sanitize_fts_query);

                    let mut records = Vec::new();
                    match (&query.source_id, fts_query) {
                        (Some(src), Some(fts)) => {
                            let mut stmt = conn
                                .prepare(
                                    "SELECT r.tenant_id, r.principal_id, r.scope_fingerprint,
                                            r.source_id, r.record_id, r.provenance,
                                            r.source_version, r.policy_epoch, r.observed_at,
                                            r.expires_at, r.payload_json, r.searchable_text
                                     FROM knowledge_records r
                                     JOIN sync_sources s ON s.source_id = r.source_id
                                     JOIN knowledge_fts f ON f.rowid = r.id
                                     WHERE r.tenant_id = ?1
                                       AND r.principal_id = ?2
                                       AND r.scope_fingerprint = ?3
                                       AND r.policy_epoch = ?4
                                       AND r.expires_at > ?5
                                       AND s.status = 'active'
                                       AND r.source_id = ?6
                                       AND knowledge_fts MATCH ?7
                                     ORDER BY bm25(knowledge_fts)
                                     LIMIT ?8",
                                )
                                .map_err(sqlite_err)?;
                            let rows = stmt
                                .query_map(
                                    params![
                                        query.auth.tenant.as_str(),
                                        query.auth.principal.as_str(),
                                        scope_fp,
                                        query.auth.policy_epoch.0 as i64,
                                        now_str,
                                        src,
                                        fts,
                                        limit
                                    ],
                                    row_to_record,
                                )
                                .map_err(sqlite_err)?;
                            for row in rows {
                                records.push(row.map_err(sqlite_err)??);
                            }
                        }
                        (None, Some(fts)) => {
                            let mut stmt = conn
                                .prepare(
                                    "SELECT r.tenant_id, r.principal_id, r.scope_fingerprint,
                                            r.source_id, r.record_id, r.provenance,
                                            r.source_version, r.policy_epoch, r.observed_at,
                                            r.expires_at, r.payload_json, r.searchable_text
                                     FROM knowledge_records r
                                     JOIN sync_sources s ON s.source_id = r.source_id
                                     JOIN knowledge_fts f ON f.rowid = r.id
                                     WHERE r.tenant_id = ?1
                                       AND r.principal_id = ?2
                                       AND r.scope_fingerprint = ?3
                                       AND r.policy_epoch = ?4
                                       AND r.expires_at > ?5
                                       AND s.status = 'active'
                                       AND knowledge_fts MATCH ?6
                                     ORDER BY bm25(knowledge_fts)
                                     LIMIT ?7",
                                )
                                .map_err(sqlite_err)?;
                            let rows = stmt
                                .query_map(
                                    params![
                                        query.auth.tenant.as_str(),
                                        query.auth.principal.as_str(),
                                        scope_fp,
                                        query.auth.policy_epoch.0 as i64,
                                        now_str,
                                        fts,
                                        limit
                                    ],
                                    row_to_record,
                                )
                                .map_err(sqlite_err)?;
                            for row in rows {
                                records.push(row.map_err(sqlite_err)??);
                            }
                        }
                        (Some(src), None) => {
                            let mut stmt = conn
                                .prepare(
                                    "SELECT r.tenant_id, r.principal_id, r.scope_fingerprint,
                                            r.source_id, r.record_id, r.provenance,
                                            r.source_version, r.policy_epoch, r.observed_at,
                                            r.expires_at, r.payload_json, r.searchable_text
                                     FROM knowledge_records r
                                     JOIN sync_sources s ON s.source_id = r.source_id
                                     WHERE r.tenant_id = ?1
                                       AND r.principal_id = ?2
                                       AND r.scope_fingerprint = ?3
                                       AND r.policy_epoch = ?4
                                       AND r.expires_at > ?5
                                       AND s.status = 'active'
                                       AND r.source_id = ?6
                                     ORDER BY r.observed_at DESC
                                     LIMIT ?7",
                                )
                                .map_err(sqlite_err)?;
                            let rows = stmt
                                .query_map(
                                    params![
                                        query.auth.tenant.as_str(),
                                        query.auth.principal.as_str(),
                                        scope_fp,
                                        query.auth.policy_epoch.0 as i64,
                                        now_str,
                                        src,
                                        limit
                                    ],
                                    row_to_record,
                                )
                                .map_err(sqlite_err)?;
                            for row in rows {
                                records.push(row.map_err(sqlite_err)??);
                            }
                        }
                        (None, None) => {
                            let mut stmt = conn
                                .prepare(
                                    "SELECT r.tenant_id, r.principal_id, r.scope_fingerprint,
                                            r.source_id, r.record_id, r.provenance,
                                            r.source_version, r.policy_epoch, r.observed_at,
                                            r.expires_at, r.payload_json, r.searchable_text
                                     FROM knowledge_records r
                                     JOIN sync_sources s ON s.source_id = r.source_id
                                     WHERE r.tenant_id = ?1
                                       AND r.principal_id = ?2
                                       AND r.scope_fingerprint = ?3
                                       AND r.policy_epoch = ?4
                                       AND r.expires_at > ?5
                                       AND s.status = 'active'
                                     ORDER BY r.observed_at DESC
                                     LIMIT ?6",
                                )
                                .map_err(sqlite_err)?;
                            let rows = stmt
                                .query_map(
                                    params![
                                        query.auth.tenant.as_str(),
                                        query.auth.principal.as_str(),
                                        scope_fp,
                                        query.auth.policy_epoch.0 as i64,
                                        now_str,
                                        limit
                                    ],
                                    row_to_record,
                                )
                                .map_err(sqlite_err)?;
                            for row in rows {
                                records.push(row.map_err(sqlite_err)??);
                            }
                        }
                    }

                    Ok(records)
                })
                .await
        })
    }

    fn upsert_records(
        &self,
        source_id: String,
        records: Vec<KnowledgeRecord>,
        cursor: Option<SyncCursor>,
    ) -> BoxFuture<'_, Result<usize>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let tx = conn.transaction().map_err(sqlite_err)?;
                    let allowed_fields = load_or_create_source(&tx, &source_id)?;
                    let mut written = 0usize;
                    for record in records {
                        if record.source_id != source_id {
                            return Err(SpecflowError::InvalidConfig(format!(
                                "record source_id '{}' does not match target '{}'",
                                record.source_id, source_id
                            )));
                        }
                        upsert_record_tx(&tx, &record, &allowed_fields)?;
                        written += 1;
                    }
                    if let Some(cursor) = cursor {
                        update_cursor_tx(&tx, &source_id, &cursor, SyncSourceStatus::Active)?;
                    }
                    tx.commit().map_err(sqlite_err)?;
                    Ok(written)
                })
                .await
        })
    }

    fn apply_delta(&self, delta: SyncDelta) -> BoxFuture<'_, Result<usize>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let tx = conn.transaction().map_err(sqlite_err)?;
                    let allowed_fields = load_or_create_source(&tx, &delta.source_id)?;

                    let (current_cursor, current_version): (Option<String>, String) = tx
                        .query_row(
                            "SELECT cursor, source_version FROM sync_sources WHERE source_id = ?1",
                            params![delta.source_id],
                            |row| Ok((row.get(0)?, row.get(1)?)),
                        )
                        .map_err(sqlite_err)?;

                    if let Some(ref expected) = delta.expected_cursor
                        && current_cursor.as_deref() != Some(expected.as_str())
                    {
                        tx.execute(
                            "UPDATE sync_sources SET status = ?1, updated_at = ?2 WHERE source_id = ?3",
                            params![
                                SyncSourceStatus::ResyncRequired.as_str(),
                                format_ts(Utc::now()),
                                delta.source_id
                            ],
                        )
                        .map_err(sqlite_err)?;
                        tx.commit().map_err(sqlite_err)?;
                        return Err(SpecflowError::Stale(format!(
                            "invalid cursor for source '{}': expected '{}', found '{:?}'; full resync required",
                            delta.source_id, expected, current_cursor
                        )));
                    }

                    let current_ver = SourceVersion::new(current_version);
                    if is_older_version(&delta.next_cursor.source_version, &current_ver) {
                        return Err(SpecflowError::Stale(format!(
                            "out-of-order delta version '{}' older than current '{}' for source '{}'",
                            delta.next_cursor.source_version, current_ver, delta.source_id
                        )));
                    }

                    let mut applied = 0usize;
                    for record_id in &delta.deletes {
                        let deleted = tx
                            .execute(
                                "DELETE FROM knowledge_records WHERE source_id = ?1 AND record_id = ?2",
                                params![delta.source_id, record_id],
                            )
                            .map_err(sqlite_err)?;
                        applied += deleted;
                    }

                    for record in &delta.upserts {
                        if record.source_id != delta.source_id {
                            return Err(SpecflowError::InvalidConfig(format!(
                                "delta record source_id '{}' does not match '{}'",
                                record.source_id, delta.source_id
                            )));
                        }
                        if upsert_record_if_newer_tx(&tx, record, &allowed_fields)? {
                            applied += 1;
                        }
                    }

                    update_cursor_tx(
                        &tx,
                        &delta.source_id,
                        &delta.next_cursor,
                        SyncSourceStatus::Active,
                    )?;
                    tx.commit().map_err(sqlite_err)?;
                    Ok(applied)
                })
                .await
        })
    }

    fn revoke_principal(
        &self,
        tenant: TenantId,
        principal: PrincipalId,
    ) -> BoxFuture<'_, Result<usize>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let removed = conn
                        .execute(
                            "DELETE FROM knowledge_records WHERE tenant_id = ?1 AND principal_id = ?2",
                            params![tenant.as_str(), principal.as_str()],
                        )
                        .map_err(sqlite_err)?;
                    Ok(removed)
                })
                .await
        })
    }

    fn delete_source(&self, source_id: String) -> BoxFuture<'_, Result<usize>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let tx = conn.transaction().map_err(sqlite_err)?;
                    let removed = tx
                        .execute(
                            "DELETE FROM knowledge_records WHERE source_id = ?1",
                            params![source_id],
                        )
                        .map_err(sqlite_err)?;
                    tx.execute(
                        "DELETE FROM sync_sources WHERE source_id = ?1",
                        params![source_id],
                    )
                    .map_err(sqlite_err)?;
                    tx.commit().map_err(sqlite_err)?;
                    Ok(removed)
                })
                .await
        })
    }

    fn cursor(&self, source_id: String) -> BoxFuture<'_, Result<Option<SyncCursor>>> {
        Box::pin(async move {
            self.worker
                .execute(move |conn| {
                    let row: Option<(Option<String>, Option<String>, String, String)> = conn
                        .query_row(
                            "SELECT cursor, etag, source_version, updated_at
                             FROM sync_sources
                             WHERE source_id = ?1",
                            params![source_id],
                            |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
                        )
                        .optional()
                        .map_err(sqlite_err)?;

                    let Some((Some(cursor), etag, source_version, updated_at)) = row else {
                        return Ok(None);
                    };

                    Ok(Some(SyncCursor {
                        source_id,
                        cursor,
                        etag,
                        source_version: SourceVersion::new(source_version),
                        updated_at: parse_ts(&updated_at)?,
                    }))
                })
                .await
        })
    }
}

fn load_or_create_source(tx: &Transaction<'_>, source_id: &str) -> Result<Vec<String>> {
    let existing: Option<String> = tx
        .query_row(
            "SELECT allowed_fields_json FROM sync_sources WHERE source_id = ?1",
            params![source_id],
            |row| row.get(0),
        )
        .optional()
        .map_err(sqlite_err)?;

    match existing {
        Some(json) => serde_json::from_str(&json).map_err(|err| {
            SpecflowError::Storage(format!(
                "invalid allowed_fields_json for '{source_id}': {err}"
            ))
        }),
        None => {
            tx.execute(
                "INSERT INTO sync_sources (source_id, allowed_fields_json, status, updated_at)
                 VALUES (?1, '[]', 'active', ?2)",
                params![source_id, format_ts(Utc::now())],
            )
            .map_err(sqlite_err)?;
            Ok(Vec::new())
        }
    }
}

fn upsert_record_tx(
    tx: &Transaction<'_>,
    record: &KnowledgeRecord,
    allowed_fields: &[String],
) -> Result<()> {
    let projected = project_allowed_fields(&record.payload, allowed_fields);
    let payload_json = serde_json::to_string(&projected)
        .map_err(|err| SpecflowError::Storage(format!("failed to serialize payload: {err}")))?;

    tx.execute(
        "INSERT INTO knowledge_records (
            tenant_id, principal_id, scope_fingerprint, source_id, record_id,
            provenance, source_version, policy_epoch, observed_at, expires_at,
            payload_json, searchable_text
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12)
         ON CONFLICT(tenant_id, principal_id, scope_fingerprint, source_id, record_id)
         DO UPDATE SET
            provenance = excluded.provenance,
            source_version = excluded.source_version,
            policy_epoch = excluded.policy_epoch,
            observed_at = excluded.observed_at,
            expires_at = excluded.expires_at,
            payload_json = excluded.payload_json,
            searchable_text = excluded.searchable_text",
        params![
            record.tenant.as_str(),
            record.principal.as_str(),
            record.scope_fingerprint,
            record.source_id,
            record.record_id,
            record.provenance,
            record.source_version.as_str(),
            record.policy_epoch.0 as i64,
            format_ts(record.observed_at),
            format_ts(record.expires_at),
            payload_json,
            record.searchable_text,
        ],
    )
    .map_err(sqlite_err)?;
    Ok(())
}

fn upsert_record_if_newer_tx(
    tx: &Transaction<'_>,
    record: &KnowledgeRecord,
    allowed_fields: &[String],
) -> Result<bool> {
    let existing_ver: Option<String> = tx
        .query_row(
            "SELECT source_version FROM knowledge_records
             WHERE tenant_id = ?1 AND principal_id = ?2 AND scope_fingerprint = ?3
               AND source_id = ?4 AND record_id = ?5",
            params![
                record.tenant.as_str(),
                record.principal.as_str(),
                record.scope_fingerprint,
                record.source_id,
                record.record_id,
            ],
            |row| row.get(0),
        )
        .optional()
        .map_err(sqlite_err)?;

    if let Some(existing) = existing_ver
        && is_older_version(&record.source_version, &SourceVersion::new(existing))
    {
        return Ok(false);
    }

    upsert_record_tx(tx, record, allowed_fields)?;
    Ok(true)
}

fn update_cursor_tx(
    tx: &Transaction<'_>,
    source_id: &str,
    cursor: &SyncCursor,
    status: SyncSourceStatus,
) -> Result<()> {
    let updated = format_ts(cursor.updated_at);
    tx.execute(
        "UPDATE sync_sources
         SET cursor = ?1, etag = ?2, source_version = ?3, status = ?4,
             last_synced_at = ?5, updated_at = ?5
         WHERE source_id = ?6",
        params![
            cursor.cursor,
            cursor.etag,
            cursor.source_version.as_str(),
            status.as_str(),
            updated,
            source_id,
        ],
    )
    .map_err(sqlite_err)?;
    Ok(())
}

fn row_to_record(row: &rusqlite::Row<'_>) -> rusqlite::Result<Result<KnowledgeRecord>> {
    let tenant: String = row.get(0)?;
    let principal: String = row.get(1)?;
    let scope_fingerprint: String = row.get(2)?;
    let source_id: String = row.get(3)?;
    let record_id: String = row.get(4)?;
    let provenance: String = row.get(5)?;
    let source_version: String = row.get(6)?;
    let policy_epoch: i64 = row.get(7)?;
    let observed_at: String = row.get(8)?;
    let expires_at: String = row.get(9)?;
    let payload_json: String = row.get(10)?;
    let searchable_text: String = row.get(11)?;

    let parsed = (|| -> Result<KnowledgeRecord> {
        let payload = serde_json::from_str(&payload_json)
            .map_err(|err| SpecflowError::Storage(format!("invalid payload_json: {err}")))?;
        Ok(KnowledgeRecord {
            tenant: TenantId::new(tenant),
            principal: PrincipalId::new(principal),
            scope_fingerprint,
            source_id,
            record_id,
            provenance,
            source_version: SourceVersion::new(source_version),
            policy_epoch: PolicyEpoch(u64::try_from(policy_epoch).unwrap_or(0)),
            observed_at: parse_ts(&observed_at)?,
            expires_at: parse_ts(&expires_at)?,
            payload,
            searchable_text,
        })
    })();

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use chrono::{Duration, Utc};
    use serde_json::json;
    use specflow_core::traits::{KnowledgeQuery, KnowledgeRecord, LocalKnowledgeStore};
    use specflow_core::types::{AuthContext, PolicyEpoch, PrincipalId, SourceVersion, TenantId};

    use super::SqliteKnowledgeStore;
    use crate::sync::{SyncSourceConfig, SyncSourceStatus};

    fn test_auth(tenant: &str, principal: &str, locale: &str) -> AuthContext {
        AuthContext {
            tenant: TenantId::new(tenant),
            principal: PrincipalId::new(principal),
            scopes: BTreeSet::from(["calendar.read".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: locale.to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    fn calendar_record(
        auth: &AuthContext,
        record_id: &str,
        searchable_text: &str,
        payload: serde_json::Value,
    ) -> KnowledgeRecord {
        let now = Utc::now();
        KnowledgeRecord {
            tenant: auth.tenant.clone(),
            principal: auth.principal.clone(),
            scope_fingerprint: auth.scope_fingerprint(),
            source_id: "calendar".to_owned(),
            record_id: record_id.to_owned(),
            provenance: format!("mcp://calendar/{record_id}"),
            source_version: SourceVersion::new("v1"),
            policy_epoch: auth.policy_epoch,
            observed_at: now,
            expires_at: now + Duration::seconds(3600),
            payload,
            searchable_text: searchable_text.to_owned(),
        }
    }

    #[tokio::test]
    async fn natural_language_en_query_matches_calendar_record_via_fts5() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open store");
        store
            .register_source(SyncSourceConfig {
                source_id: "calendar".to_owned(),
                allowed_fields: vec![
                    "title".to_owned(),
                    "start".to_owned(),
                    "location".to_owned(),
                ],
                status: SyncSourceStatus::Active,
            })
            .await
            .expect("register source");

        let auth = test_auth("tenant-a", "user-1", "en-US");
        let rec = calendar_record(
            &auth,
            "evt-design-review",
            "next meeting Design Review today 14:00 Room 4B",
            json!({
                "title": "Design Review",
                "start": "2026-12-04T14:00:00Z",
                "location": "Room 4B"
            }),
        );
        store
            .upsert_records("calendar".to_owned(), vec![rec], None)
            .await
            .expect("upsert");

        let hits = store
            .query_view(KnowledgeQuery {
                auth: auth.clone(),
                source_id: Some("calendar".to_owned()),
                text_query: Some("when is my next meeting today?".to_owned()),
                limit: 3,
                now_wall: Utc::now(),
            })
            .await
            .expect("en query");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record_id, "evt-design-review");
        assert_eq!(hits[0].payload["title"], "Design Review");

        let unrelated = store
            .query_view(KnowledgeQuery {
                auth: auth.clone(),
                source_id: Some("calendar".to_owned()),
                text_query: Some("please book a flight to Tokyo".to_owned()),
                limit: 3,
                now_wall: Utc::now(),
            })
            .await
            .expect("unrelated en query");
        assert!(unrelated.is_empty());

        let stopword_only = store
            .query_view(KnowledgeQuery {
                auth,
                source_id: Some("calendar".to_owned()),
                text_query: Some("what is my".to_owned()),
                limit: 3,
                now_wall: Utc::now(),
            })
            .await
            .expect("stopword only query should not error");
        assert!(stopword_only.is_empty());
    }

    #[tokio::test]
    async fn natural_language_pt_query_matches_calendar_record_via_fts5() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open store");
        store
            .register_source(SyncSourceConfig {
                source_id: "calendar".to_owned(),
                allowed_fields: vec![
                    "title".to_owned(),
                    "start".to_owned(),
                    "location".to_owned(),
                ],
                status: SyncSourceStatus::Active,
            })
            .await
            .expect("register source");

        let auth = test_auth("tenant-pt", "user-pt-1", "pt-PT");
        let rec = calendar_record(
            &auth,
            "evt-sprint-pt",
            "próxima reunião Planeamento Sprint hoje 15:30 Sala 2",
            json!({
                "title": "Planeamento Sprint",
                "start": "2026-12-04T15:30:00Z",
                "location": "Sala 2"
            }),
        );
        store
            .upsert_records("calendar".to_owned(), vec![rec], None)
            .await
            .expect("upsert");

        let hits = store
            .query_view(KnowledgeQuery {
                auth: auth.clone(),
                source_id: Some("calendar".to_owned()),
                text_query: Some("qual é a minha próxima reunião hoje?".to_owned()),
                limit: 3,
                now_wall: Utc::now(),
            })
            .await
            .expect("pt query");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record_id, "evt-sprint-pt");
        assert_eq!(hits[0].payload["title"], "Planeamento Sprint");

        let unrelated = store
            .query_view(KnowledgeQuery {
                auth,
                source_id: Some("calendar".to_owned()),
                text_query: Some("qual é o voo para Tóquio".to_owned()),
                limit: 3,
                now_wall: Utc::now(),
            })
            .await
            .expect("unrelated pt query");
        assert!(unrelated.is_empty());
    }
}
