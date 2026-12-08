CREATE TABLE IF NOT EXISTS sync_sources (
    source_id TEXT PRIMARY KEY,
    allowed_fields_json TEXT NOT NULL DEFAULT '[]',
    cursor TEXT,
    etag TEXT,
    source_version TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active',
    last_synced_at TEXT,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    tenant_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    scope_fingerprint TEXT NOT NULL,
    source_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    provenance TEXT NOT NULL,
    source_version TEXT NOT NULL,
    policy_epoch INTEGER NOT NULL,
    observed_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    searchable_text TEXT NOT NULL,
    UNIQUE(tenant_id, principal_id, scope_fingerprint, source_id, record_id)
);

CREATE INDEX IF NOT EXISTS idx_knowledge_scope
    ON knowledge_records (tenant_id, principal_id, scope_fingerprint, policy_epoch, source_id, expires_at);

CREATE INDEX IF NOT EXISTS idx_knowledge_source_record
    ON knowledge_records (source_id, record_id);

CREATE INDEX IF NOT EXISTS idx_knowledge_principal
    ON knowledge_records (tenant_id, principal_id);

CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
    searchable_text,
    content='knowledge_records',
    content_rowid='id'
);

CREATE TRIGGER IF NOT EXISTS knowledge_records_ai AFTER INSERT ON knowledge_records BEGIN
    INSERT INTO knowledge_fts(rowid, searchable_text) VALUES (new.id, new.searchable_text);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_records_ad AFTER DELETE ON knowledge_records BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, searchable_text)
    VALUES ('delete', old.id, old.searchable_text);
END;

CREATE TRIGGER IF NOT EXISTS knowledge_records_au AFTER UPDATE ON knowledge_records BEGIN
    INSERT INTO knowledge_fts(knowledge_fts, rowid, searchable_text)
    VALUES ('delete', old.id, old.searchable_text);
    INSERT INTO knowledge_fts(rowid, searchable_text) VALUES (new.id, new.searchable_text);
END;

CREATE TABLE IF NOT EXISTS prepared_actions (
    action_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    principal_id TEXT NOT NULL,
    tool_id TEXT NOT NULL,
    schema_version TEXT NOT NULL,
    canonical_args TEXT NOT NULL,
    human_preview TEXT NOT NULL,
    plan_hash TEXT NOT NULL,
    source_versions_json TEXT NOT NULL,
    policy_epoch INTEGER NOT NULL,
    idempotency_key TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL,
    detail TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prepared_actions_state
    ON prepared_actions (state);

CREATE TABLE IF NOT EXISTS action_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    detail TEXT,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_action_audit_log_action_id
    ON action_audit_log (action_id);
