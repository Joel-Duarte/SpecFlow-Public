pub mod knowledge;
pub mod ledger;
pub mod sync;

use std::path::{Path, PathBuf};
use std::thread;

use chrono::{DateTime, SecondsFormat, Utc};
use rusqlite::Connection;
use specflow_core::error::{Result, SpecflowError};
use tokio::sync::{mpsc, oneshot};

pub use knowledge::SqliteKnowledgeStore;
pub use ledger::{RecoveryReport, SqliteWriteLedger};
pub use sync::{SyncSourceConfig, SyncSourceStatus};

const DEFAULT_CHANNEL_CAPACITY: usize = 256;
const SCHEMA_SQL: &str = include_str!("schema.sql");

type DbTask = Box<dyn FnOnce(&mut Connection) + Send + 'static>;

#[derive(Debug, Clone)]
pub enum DbTarget {
    Memory,
    File(PathBuf),
}

#[derive(Clone)]
pub struct SqliteWorker {
    tx: mpsc::Sender<DbTask>,
}

impl std::fmt::Debug for SqliteWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteWorker").finish_non_exhaustive()
    }
}

impl SqliteWorker {
    pub fn open_in_memory() -> Result<Self> {
        Self::open_target(DbTarget::Memory)
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        Self::open_target(DbTarget::File(path.as_ref().to_path_buf()))
    }

    pub fn open_target(target: DbTarget) -> Result<Self> {
        let (tx, mut rx) = mpsc::channel::<DbTask>(DEFAULT_CHANNEL_CAPACITY);
        let (init_tx, init_rx) = std::sync::mpsc::sync_channel::<Result<()>>(1);

        thread::Builder::new()
            .name("specflow-sqlite".to_owned())
            .spawn(move || {
                let mut conn = match init_connection(&target) {
                    Ok(conn) => {
                        let _ = init_tx.send(Ok(()));
                        conn
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };

                while let Some(task) = rx.blocking_recv() {
                    task(&mut conn);
                }
            })
            .map_err(|err| {
                SpecflowError::Storage(format!("failed to spawn sqlite thread: {err}"))
            })?;

        init_rx.recv().map_err(|err| {
            SpecflowError::Storage(format!("sqlite init channel closed: {err}"))
        })??;

        Ok(Self { tx })
    }

    pub async fn execute<F, T>(&self, f: F) -> Result<T>
    where
        F: FnOnce(&mut Connection) -> Result<T> + Send + 'static,
        T: Send + 'static,
    {
        let (reply_tx, reply_rx) = oneshot::channel();
        let task: DbTask = Box::new(move |conn| {
            let _ = reply_tx.send(f(conn));
        });

        self.tx
            .send(task)
            .await
            .map_err(|_| SpecflowError::Storage("sqlite worker channel closed".to_owned()))?;

        reply_rx
            .await
            .map_err(|_| SpecflowError::Storage("sqlite worker dropped reply".to_owned()))?
    }
}

fn init_connection(target: &DbTarget) -> Result<Connection> {
    let conn = match target {
        DbTarget::Memory => Connection::open_in_memory(),
        DbTarget::File(path) => {
            if let Some(parent) = path.parent()
                && !parent.as_os_str().is_empty()
            {
                std::fs::create_dir_all(parent).map_err(|err| {
                    SpecflowError::Storage(format!("failed to create db directory: {err}"))
                })?;
            }
            Connection::open(path)
        }
    }
    .map_err(sqlite_err)?;

    conn.execute_batch(
        "PRAGMA foreign_keys = ON;
         PRAGMA busy_timeout = 5000;",
    )
    .map_err(sqlite_err)?;

    if let DbTarget::File(path) = target {
        conn.execute_batch(
            "PRAGMA journal_mode = WAL;
             PRAGMA synchronous = NORMAL;",
        )
        .map_err(sqlite_err)?;
        enforce_private_permissions(path)?;
    }

    conn.execute_batch(SCHEMA_SQL).map_err(sqlite_err)?;

    if let DbTarget::File(path) = target {
        enforce_private_permissions(path)?;
    }

    Ok(conn)
}

#[cfg(unix)]
fn enforce_private_permissions(path: &Path) -> Result<()> {
    use std::os::unix::fs::PermissionsExt;

    let perms = std::fs::Permissions::from_mode(0o600);
    if path.exists() {
        std::fs::set_permissions(path, perms.clone()).map_err(|err| {
            SpecflowError::Storage(format!("failed to set 0600 on {}: {err}", path.display()))
        })?;
    }
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        let sidecar_path = PathBuf::from(sidecar);
        if sidecar_path.exists() {
            let _ = std::fs::set_permissions(&sidecar_path, perms.clone());
        }
    }
    Ok(())
}

#[cfg(not(unix))]
fn enforce_private_permissions(_path: &Path) -> Result<()> {
    Ok(())
}

pub(crate) fn sqlite_err(err: rusqlite::Error) -> SpecflowError {
    SpecflowError::Storage(err.to_string())
}

pub(crate) fn format_ts(ts: DateTime<Utc>) -> String {
    ts.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

pub(crate) fn parse_ts(raw: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| SpecflowError::Storage(format!("invalid timestamp '{raw}': {err}")))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::atomic::{AtomicU64, Ordering};

    use chrono::{Duration, Utc};
    use serde_json::json;
    use specflow_core::error::SpecflowError;
    use specflow_core::traits::{
        ActionState, KnowledgeQuery, KnowledgeRecord, LocalKnowledgeStore, PreparedActionRecord,
        SyncCursor, SyncDelta, WriteLedger,
    };
    use specflow_core::types::{
        ActionId, AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, SchemaVersion,
        SourceVersion, TenantId, ToolId,
    };

    use super::*;

    static TEST_DB_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn unique_db_path(label: &str) -> PathBuf {
        let id = TEST_DB_COUNTER.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "specflow-memory-test-{}-{}-{}.sqlite3",
            std::process::id(),
            label,
            id
        ))
    }

    fn cleanup_db_files(path: &Path) {
        let _ = std::fs::remove_file(path);
        for suffix in ["-wal", "-shm"] {
            let mut sidecar = path.as_os_str().to_os_string();
            sidecar.push(suffix);
            let _ = std::fs::remove_file(PathBuf::from(sidecar));
        }
    }

    fn auth(tenant: &str, principal: &str, scopes: &[&str], epoch: u64) -> AuthContext {
        AuthContext {
            tenant: TenantId::new(tenant),
            principal: PrincipalId::new(principal),
            scopes: scopes
                .iter()
                .map(|s| (*s).to_owned())
                .collect::<BTreeSet<_>>(),
            policy_epoch: PolicyEpoch(epoch),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    fn sample_record(
        ctx: &AuthContext,
        source_id: &str,
        record_id: &str,
        version: &str,
        searchable_text: &str,
        payload: serde_json::Value,
        ttl_secs: i64,
    ) -> KnowledgeRecord {
        let now = Utc::now();
        KnowledgeRecord {
            tenant: ctx.tenant.clone(),
            principal: ctx.principal.clone(),
            scope_fingerprint: ctx.scope_fingerprint(),
            source_id: source_id.to_owned(),
            record_id: record_id.to_owned(),
            provenance: format!("mcp://{source_id}/{record_id}"),
            source_version: SourceVersion::new(version),
            policy_epoch: ctx.policy_epoch,
            observed_at: now,
            expires_at: now + Duration::seconds(ttl_secs),
            payload,
            searchable_text: searchable_text.to_owned(),
        }
    }

    fn sample_action(id: &str, state: ActionState) -> PreparedActionRecord {
        let now = Utc::now();
        PreparedActionRecord {
            action_id: ActionId::new(id),
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            tool: ToolId::new("email.send"),
            schema_version: SchemaVersion::new("v1"),
            canonical_args: CanonicalArgs::from_value(&json!({
                "to": "alice@example.com",
                "subject": "Hello",
                "body": "Test"
            }))
            .expect("canonical args"),
            human_preview: "Send email to alice@example.com".to_owned(),
            plan_hash: format!("hash-{id}"),
            source_versions: BTreeMap::from([("contacts".to_owned(), SourceVersion::new("1"))]),
            policy_epoch: PolicyEpoch(1),
            idempotency_key: format!("idem-{id}"),
            state,
            created_at: now,
            expires_at: now + Duration::seconds(300),
            detail: None,
        }
    }

    #[tokio::test]
    async fn fts5_lookup_and_allowed_fields_projection() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open memory store");
        let ctx = auth("t1", "u1", &["calendar:read"], 1);

        store
            .register_source(SyncSourceConfig {
                source_id: "calendar".to_owned(),
                allowed_fields: vec!["title".to_owned(), "start".to_owned()],
                status: SyncSourceStatus::Active,
            })
            .await
            .expect("register source");

        let rec = sample_record(
            &ctx,
            "calendar",
            "evt-1",
            "1",
            "Dentist appointment Porto tomorrow morning",
            json!({
                "title": "Dentist appointment",
                "start": "2026-05-01T09:00:00Z",
                "secret_notes": "should be stripped"
            }),
            3600,
        );
        store
            .upsert_records("calendar".to_owned(), vec![rec], None)
            .await
            .expect("upsert");

        let hits = store
            .query_view(KnowledgeQuery {
                auth: ctx.clone(),
                source_id: Some("calendar".to_owned()),
                text_query: Some("Dentist Porto".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await
            .expect("query");

        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record_id, "evt-1");
        assert_eq!(
            hits[0].payload.get("title"),
            Some(&json!("Dentist appointment"))
        );
        assert!(hits[0].payload.get("secret_notes").is_none());

        let misses = store
            .query_view(KnowledgeQuery {
                auth: ctx,
                source_id: Some("calendar".to_owned()),
                text_query: Some("Lisbon".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await
            .expect("query miss");
        assert!(misses.is_empty());
    }

    #[tokio::test]
    async fn cross_tenant_principal_scope_and_expiry_isolation() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open");
        let ctx_a = auth("tenant-a", "alice", &["calendar:read"], 1);
        let ctx_b = auth("tenant-b", "alice", &["calendar:read"], 1);
        let ctx_other_scope = auth("tenant-a", "alice", &["calendar:read", "mail:read"], 1);
        let ctx_other_epoch = auth("tenant-a", "alice", &["calendar:read"], 2);

        let fresh = sample_record(
            &ctx_a,
            "calendar",
            "evt-fresh",
            "1",
            "Quarterly roadmap review",
            json!({"title": "Roadmap"}),
            3600,
        );
        let expired = sample_record(
            &ctx_a,
            "calendar",
            "evt-expired",
            "1",
            "Quarterly roadmap old",
            json!({"title": "Old"}),
            -10,
        );
        store
            .upsert_records("calendar".to_owned(), vec![fresh, expired], None)
            .await
            .expect("upsert");

        let now = Utc::now();
        let res_a = store
            .query_view(KnowledgeQuery {
                auth: ctx_a,
                source_id: Some("calendar".to_owned()),
                text_query: Some("Quarterly".to_owned()),
                limit: 10,
                now_wall: now,
            })
            .await
            .expect("query a");
        assert_eq!(res_a.len(), 1);
        assert_eq!(res_a[0].record_id, "evt-fresh");

        for other_ctx in [ctx_b, ctx_other_scope, ctx_other_epoch] {
            let res = store
                .query_view(KnowledgeQuery {
                    auth: other_ctx,
                    source_id: Some("calendar".to_owned()),
                    text_query: Some("Quarterly".to_owned()),
                    limit: 10,
                    now_wall: now,
                })
                .await
                .expect("isolated query");
            assert!(res.is_empty());
        }
    }

    #[tokio::test]
    async fn cursor_atomicity_out_of_order_rejection_and_invalid_cursor_resync() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open");
        let ctx = auth("t1", "u1", &["contacts:read"], 1);
        let now = Utc::now();

        let rec1 = sample_record(
            &ctx,
            "contacts",
            "c1",
            "10",
            "Ana Silva ana@example.com",
            json!({"name": "Ana Silva"}),
            3600,
        );
        store
            .bootstrap_snapshot(
                "contacts".to_owned(),
                vec![rec1],
                SyncCursor {
                    source_id: "contacts".to_owned(),
                    cursor: "cur-1".to_owned(),
                    etag: Some("etag-1".to_owned()),
                    source_version: SourceVersion::new("10"),
                    updated_at: now,
                },
            )
            .await
            .expect("bootstrap");

        let rec2 = sample_record(
            &ctx,
            "contacts",
            "c2",
            "11",
            "Bruno Costa bruno@example.com",
            json!({"name": "Bruno Costa"}),
            3600,
        );
        store
            .apply_delta(SyncDelta {
                source_id: "contacts".to_owned(),
                expected_cursor: Some("cur-1".to_owned()),
                next_cursor: SyncCursor {
                    source_id: "contacts".to_owned(),
                    cursor: "cur-2".to_owned(),
                    etag: Some("etag-2".to_owned()),
                    source_version: SourceVersion::new("11"),
                    updated_at: now,
                },
                upserts: vec![rec2],
                deletes: vec!["c1".to_owned()],
            })
            .await
            .expect("apply valid delta");

        let cur = store
            .cursor("contacts".to_owned())
            .await
            .expect("cursor")
            .expect("some cursor");
        assert_eq!(cur.cursor, "cur-2");
        assert_eq!(cur.etag.as_deref(), Some("etag-2"));

        let out_of_order = store
            .apply_delta(SyncDelta {
                source_id: "contacts".to_owned(),
                expected_cursor: Some("cur-2".to_owned()),
                next_cursor: SyncCursor {
                    source_id: "contacts".to_owned(),
                    cursor: "cur-old".to_owned(),
                    etag: None,
                    source_version: SourceVersion::new("9"),
                    updated_at: now,
                },
                upserts: vec![],
                deletes: vec![],
            })
            .await;
        assert!(matches!(out_of_order, Err(SpecflowError::Stale(_))));
        assert_eq!(
            store
                .cursor("contacts".to_owned())
                .await
                .unwrap()
                .unwrap()
                .cursor,
            "cur-2"
        );

        let invalid_cursor = store
            .apply_delta(SyncDelta {
                source_id: "contacts".to_owned(),
                expected_cursor: Some("wrong-cursor".to_owned()),
                next_cursor: SyncCursor {
                    source_id: "contacts".to_owned(),
                    cursor: "cur-3".to_owned(),
                    etag: None,
                    source_version: SourceVersion::new("12"),
                    updated_at: now,
                },
                upserts: vec![],
                deletes: vec![],
            })
            .await;
        assert!(matches!(invalid_cursor, Err(SpecflowError::Stale(_))));
        assert_eq!(
            store.source_status("contacts".to_owned()).await.unwrap(),
            Some(SyncSourceStatus::ResyncRequired)
        );

        let query_while_stale = store
            .query_view(KnowledgeQuery {
                auth: ctx,
                source_id: Some("contacts".to_owned()),
                text_query: Some("Bruno".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await;
        assert!(matches!(query_while_stale, Err(SpecflowError::Stale(_))));
    }

    #[tokio::test]
    async fn delete_record_revoke_principal_and_purge_source_clear_fts() {
        let store = SqliteKnowledgeStore::open_in_memory().expect("open");
        let ctx1 = auth("t1", "u1", &["notes:read"], 1);
        let ctx2 = auth("t1", "u2", &["notes:read"], 1);

        let r1 = sample_record(
            &ctx1,
            "notes",
            "n1",
            "1",
            "alpha secret token",
            json!({}),
            3600,
        );
        let r2 = sample_record(
            &ctx1,
            "notes",
            "n2",
            "1",
            "beta secret token",
            json!({}),
            3600,
        );
        let r3 = sample_record(
            &ctx2,
            "notes",
            "n3",
            "1",
            "gamma secret token",
            json!({}),
            3600,
        );
        store
            .upsert_records("notes".to_owned(), vec![r1, r2, r3], None)
            .await
            .expect("upsert");

        assert_eq!(
            store
                .delete_record("notes".to_owned(), "n1".to_owned())
                .await
                .unwrap(),
            1
        );
        let hits = store
            .query_view(KnowledgeQuery {
                auth: ctx1.clone(),
                source_id: Some("notes".to_owned()),
                text_query: Some("alpha".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await
            .unwrap();
        assert!(hits.is_empty());

        assert_eq!(
            store
                .revoke_principal(ctx1.tenant.clone(), ctx1.principal.clone())
                .await
                .unwrap(),
            1
        );
        let hits = store
            .query_view(KnowledgeQuery {
                auth: ctx1,
                source_id: Some("notes".to_owned()),
                text_query: Some("beta".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await
            .unwrap();
        assert!(hits.is_empty());

        assert_eq!(store.purge_source("notes".to_owned()).await.unwrap(), 1);
        let hits = store
            .query_view(KnowledgeQuery {
                auth: ctx2,
                source_id: None,
                text_query: Some("gamma".to_owned()),
                limit: 10,
                now_wall: Utc::now(),
            })
            .await
            .unwrap();
        assert!(hits.is_empty());
    }

    #[tokio::test]
    async fn disk_reopen_crash_recovery_transitions_committing_to_unknown_outcome() {
        let db_path = unique_db_path("crash-recovery");
        cleanup_db_files(&db_path);

        {
            let ledger = SqliteWriteLedger::open(&db_path).expect("open disk ledger");

            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let mode = std::fs::metadata(&db_path).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600);
            }

            ledger
                .create_draft(sample_action("act-draft", ActionState::Draft))
                .await
                .expect("create draft");
            ledger
                .create_draft(sample_action("act-prepared", ActionState::Prepared))
                .await
                .expect("create prepared");
            ledger
                .create_draft(sample_action("act-committing", ActionState::Authorized))
                .await
                .expect("create authorized");
            ledger
                .transition(
                    ActionId::new("act-committing"),
                    ActionState::Authorized,
                    ActionState::Committing,
                    Some("dispatching upstream".to_owned()),
                )
                .await
                .expect("transition to committing");
        }

        let reopened = SqliteWriteLedger::open(&db_path).expect("reopen disk ledger");
        let report = reopened.recover_on_startup().await.expect("recover");
        assert_eq!(report.expired_drafts.len(), 2);
        assert_eq!(
            report.unknown_outcomes,
            vec![ActionId::new("act-committing")]
        );

        let draft = reopened
            .get(ActionId::new("act-draft"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(draft.state, ActionState::Expired);

        let committing = reopened
            .get(ActionId::new("act-committing"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(committing.state, ActionState::UnknownOutcome);

        let unresolved = reopened.list_unresolved().await.unwrap();
        assert_eq!(unresolved.len(), 1);
        assert_eq!(unresolved[0].action_id, ActionId::new("act-committing"));

        reopened
            .reconcile(
                ActionId::new("act-committing"),
                ActionState::Committed,
                "confirmed via provider receipt".to_owned(),
            )
            .await
            .expect("reconcile");

        let final_rec = reopened
            .get(ActionId::new("act-committing"))
            .await
            .unwrap()
            .unwrap();
        assert_eq!(final_rec.state, ActionState::Committed);
        assert!(reopened.list_unresolved().await.unwrap().is_empty());

        drop(reopened);
        cleanup_db_files(&db_path);
    }
}
