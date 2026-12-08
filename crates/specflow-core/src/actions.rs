use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, RwLock};

use chrono::Duration;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::clock::{Clock, MonoTime};
use crate::error::{Result, SpecflowError};
use crate::traits::{BoxFuture, ToolExecutor, WriteLedger};
use crate::types::{
    ActionId, Approval, AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, SchemaVersion,
    SourceVersion, TenantId, ToolCallRequest, ToolCallResponse, ToolId, ToolSpec, hex_encode,
};

pub use crate::traits::{ActionState, PreparedActionRecord};

pub type PreparedAction = PreparedActionRecord;

#[derive(Debug, Clone)]
pub struct PrepareRequest {
    pub action_id: ActionId,
    pub auth: AuthContext,
    pub tool: ToolSpec,
    pub args: Value,
    pub source_versions: BTreeMap<String, SourceVersion>,
    pub ttl_ms: u64,
    pub human_preview: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn compute_plan_hash(
    action_id: &ActionId,
    tenant: &TenantId,
    principal: &PrincipalId,
    tool: &ToolId,
    schema_version: &SchemaVersion,
    canonical_args: &CanonicalArgs,
    policy_epoch: PolicyEpoch,
    source_versions: &BTreeMap<String, SourceVersion>,
) -> String {
    let mut hasher = Sha256::new();
    update_field(&mut hasher, action_id.as_str().as_bytes());
    update_field(&mut hasher, tenant.as_str().as_bytes());
    update_field(&mut hasher, principal.as_str().as_bytes());
    update_field(&mut hasher, tool.as_str().as_bytes());
    update_field(&mut hasher, schema_version.as_str().as_bytes());
    update_field(&mut hasher, canonical_args.as_bytes());
    update_field(&mut hasher, &policy_epoch.0.to_be_bytes());
    hasher.update((source_versions.len() as u64).to_be_bytes());
    for (k, v) in source_versions {
        update_field(&mut hasher, k.as_bytes());
        update_field(&mut hasher, v.as_str().as_bytes());
    }
    hex_encode(&hasher.finalize())
}

fn update_field(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_be_bytes());
    hasher.update(bytes);
}

pub fn compute_idempotency_key(action_id: &ActionId, plan_hash: &str) -> String {
    let prefix = &plan_hash[..plan_hash.len().min(16)];
    format!("sf-{}-{}", action_id.as_str(), prefix)
}

pub fn is_valid_transition(from: ActionState, to: ActionState) -> bool {
    match from {
        ActionState::Draft => matches!(
            to,
            ActionState::Prepared
                | ActionState::Revised
                | ActionState::Expired
                | ActionState::Rejected
                | ActionState::Cancelled
        ),
        ActionState::Prepared => matches!(
            to,
            ActionState::IntentVerified
                | ActionState::Revised
                | ActionState::Expired
                | ActionState::Rejected
                | ActionState::Cancelled
        ),
        ActionState::IntentVerified => matches!(
            to,
            ActionState::Authorized
                | ActionState::Revised
                | ActionState::Expired
                | ActionState::Rejected
                | ActionState::Cancelled
        ),
        ActionState::Authorized => matches!(
            to,
            ActionState::Committing
                | ActionState::Revised
                | ActionState::Expired
                | ActionState::Rejected
                | ActionState::Cancelled
        ),
        ActionState::Committing => matches!(
            to,
            ActionState::Committed | ActionState::Failed | ActionState::UnknownOutcome
        ),
        ActionState::UnknownOutcome => matches!(
            to,
            ActionState::Committed | ActionState::Failed | ActionState::Cancelled
        ),
        ActionState::Committed
        | ActionState::Revised
        | ActionState::Expired
        | ActionState::Rejected
        | ActionState::Cancelled
        | ActionState::Failed => false,
    }
}

pub fn is_unresolved(state: ActionState) -> bool {
    matches!(
        state,
        ActionState::Draft
            | ActionState::Prepared
            | ActionState::IntentVerified
            | ActionState::Authorized
            | ActionState::Committing
            | ActionState::UnknownOutcome
    )
}

#[derive(Debug, Default)]
pub struct InMemoryWriteLedger {
    records: RwLock<HashMap<ActionId, PreparedActionRecord>>,
}

impl InMemoryWriteLedger {
    pub fn new() -> Self {
        Self::default()
    }
}

impl WriteLedger for InMemoryWriteLedger {
    fn create_draft(&self, record: PreparedActionRecord) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            let mut map = self
                .records
                .write()
                .map_err(|_| SpecflowError::Storage("write ledger lock poisoned".to_owned()))?;
            if map.contains_key(&record.action_id) {
                return Err(SpecflowError::Storage(format!(
                    "action {} already exists",
                    record.action_id
                )));
            }
            map.insert(record.action_id.clone(), record);
            Ok(())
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
            let mut map = self
                .records
                .write()
                .map_err(|_| SpecflowError::Storage("write ledger lock poisoned".to_owned()))?;
            let record = map
                .get_mut(&action_id)
                .ok_or_else(|| SpecflowError::Storage(format!("action {action_id} not found")))?;
            if record.state != from {
                return Err(SpecflowError::Stale(format!(
                    "action {action_id} expected state {from:?}, found {:?}",
                    record.state
                )));
            }
            if !is_valid_transition(from, to) {
                return Err(SpecflowError::Protocol(format!(
                    "invalid state transition for {action_id}: {from:?} -> {to:?}"
                )));
            }
            record.state = to;
            if detail.is_some() {
                record.detail = detail;
            }
            Ok(())
        })
    }

    fn get(&self, action_id: ActionId) -> BoxFuture<'_, Result<Option<PreparedActionRecord>>> {
        Box::pin(async move {
            let map = self
                .records
                .read()
                .map_err(|_| SpecflowError::Storage("write ledger lock poisoned".to_owned()))?;
            Ok(map.get(&action_id).cloned())
        })
    }

    fn list_unresolved(&self) -> BoxFuture<'_, Result<Vec<PreparedActionRecord>>> {
        Box::pin(async move {
            let map = self
                .records
                .read()
                .map_err(|_| SpecflowError::Storage("write ledger lock poisoned".to_owned()))?;
            Ok(map
                .values()
                .filter(|r| is_unresolved(r.state))
                .cloned()
                .collect())
        })
    }

    fn mark_unknown_outcome(
        &self,
        action_id: ActionId,
        reason: String,
    ) -> BoxFuture<'_, Result<()>> {
        self.transition(
            action_id,
            ActionState::Committing,
            ActionState::UnknownOutcome,
            Some(reason),
        )
    }

    fn reconcile(
        &self,
        action_id: ActionId,
        final_state: ActionState,
        detail: String,
    ) -> BoxFuture<'_, Result<()>> {
        Box::pin(async move {
            if !matches!(
                final_state,
                ActionState::Committed | ActionState::Failed | ActionState::Cancelled
            ) {
                return Err(SpecflowError::Protocol(format!(
                    "reconcile requires terminal state, got {final_state:?}"
                )));
            }
            let mut map = self
                .records
                .write()
                .map_err(|_| SpecflowError::Storage("write ledger lock poisoned".to_owned()))?;
            let record = map
                .get_mut(&action_id)
                .ok_or_else(|| SpecflowError::Storage(format!("action {action_id} not found")))?;
            if record.state != ActionState::UnknownOutcome {
                return Err(SpecflowError::Stale(format!(
                    "action {action_id} is {:?}, not UnknownOutcome",
                    record.state
                )));
            }
            record.state = final_state;
            record.detail = Some(detail);
            Ok(())
        })
    }
}

pub struct WriteManager<L: WriteLedger, E: ToolExecutor> {
    ledger: Arc<L>,
    executor: Arc<E>,
    clock: Arc<dyn Clock>,
}

impl<L: WriteLedger, E: ToolExecutor> WriteManager<L, E> {
    pub fn new(ledger: Arc<L>, executor: Arc<E>, clock: Arc<dyn Clock>) -> Self {
        Self {
            ledger,
            executor,
            clock,
        }
    }

    pub fn ledger(&self) -> &Arc<L> {
        &self.ledger
    }

    pub async fn prepare_locally(&self, req: PrepareRequest) -> Result<PreparedAction> {
        if !req.auth.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "missing tenant or principal identity".to_owned(),
            ));
        }
        if !req.auth.has_scopes(&req.tool.required_scopes) {
            return Err(SpecflowError::Unauthorized(format!(
                "principal {} lacks required scopes for {}",
                req.auth.principal, req.tool.id
            )));
        }

        let validator =
            jsonschema::validator_for(&req.tool.schema.input_schema).map_err(|err| {
                SpecflowError::InvalidSchema(format!("invalid tool input schema: {err}"))
            })?;
        if let Err(err) = validator.validate(&req.args) {
            return Err(SpecflowError::InvalidSchema(format!(
                "arguments failed schema validation: {err}"
            )));
        }

        let canonical_args = CanonicalArgs::from_value(&req.args)?;
        let plan_hash = compute_plan_hash(
            &req.action_id,
            &req.auth.tenant,
            &req.auth.principal,
            &req.tool.id,
            &req.tool.schema.version,
            &canonical_args,
            req.auth.policy_epoch,
            &req.source_versions,
        );
        let idempotency_key = compute_idempotency_key(&req.action_id, &plan_hash);
        let human_preview = req
            .human_preview
            .unwrap_or_else(|| format!("{} {}", req.tool.id.as_str(), canonical_args.as_str()));

        let created_at = self.clock.now_wall();
        let ttl_i64 = i64::try_from(req.ttl_ms).unwrap_or(i64::MAX);
        let expires_at = created_at + Duration::milliseconds(ttl_i64);

        let record = PreparedActionRecord {
            action_id: req.action_id.clone(),
            tenant: req.auth.tenant,
            principal: req.auth.principal,
            tool: req.tool.id,
            schema_version: req.tool.schema.version,
            canonical_args,
            human_preview,
            plan_hash,
            source_versions: req.source_versions,
            policy_epoch: req.auth.policy_epoch,
            idempotency_key,
            state: ActionState::Draft,
            created_at,
            expires_at,
            detail: None,
        };

        self.ledger.create_draft(record).await?;
        self.ledger
            .transition(
                req.action_id.clone(),
                ActionState::Draft,
                ActionState::Prepared,
                None,
            )
            .await?;

        self.ledger.get(req.action_id).await?.ok_or_else(|| {
            SpecflowError::Storage("prepared action missing after insert".to_owned())
        })
    }

    pub async fn revise(
        &self,
        previous_action_id: &ActionId,
        new_req: PrepareRequest,
    ) -> Result<PreparedAction> {
        let prev = self.get_required(previous_action_id).await?;
        self.ledger
            .transition(
                prev.action_id,
                prev.state,
                ActionState::Revised,
                Some(format!("superseded by {}", new_req.action_id)),
            )
            .await?;
        self.prepare_locally(new_req).await
    }

    pub async fn verify_intent(
        &self,
        action_id: &ActionId,
        final_args: &Value,
        current_sources: &BTreeMap<String, SourceVersion>,
        auth: &AuthContext,
    ) -> Result<PreparedAction> {
        let record = self.get_required(action_id).await?;
        if record.state != ActionState::Prepared {
            return Err(SpecflowError::Stale(format!(
                "action {action_id} must be Prepared to verify intent, found {:?}",
                record.state
            )));
        }

        if self.clock.now_wall() > record.expires_at {
            let _ = self
                .ledger
                .transition(
                    action_id.clone(),
                    ActionState::Prepared,
                    ActionState::Expired,
                    Some("action expired before intent verification".to_owned()),
                )
                .await;
            return Err(SpecflowError::Stale(format!(
                "action {action_id} has expired"
            )));
        }

        verify_identity_and_epoch(&record, auth)?;

        let final_canonical = CanonicalArgs::from_value(final_args)?;
        if final_canonical != record.canonical_args {
            let _ = self
                .ledger
                .transition(
                    action_id.clone(),
                    ActionState::Prepared,
                    ActionState::Revised,
                    Some("arguments changed before intent verification".to_owned()),
                )
                .await;
            return Err(SpecflowError::Stale(format!(
                "action {action_id} arguments changed; re-preparation required"
            )));
        }

        if current_sources != &record.source_versions {
            return Err(SpecflowError::Stale(format!(
                "action {action_id} source preconditions no longer match"
            )));
        }

        self.ledger
            .transition(
                action_id.clone(),
                ActionState::Prepared,
                ActionState::IntentVerified,
                None,
            )
            .await?;

        self.get_required(action_id).await
    }

    pub async fn authorize(
        &self,
        approval: &Approval,
        current_sources: &BTreeMap<String, SourceVersion>,
    ) -> Result<PreparedAction> {
        let record = self.get_required(&approval.action_id).await?;
        if record.state != ActionState::IntentVerified {
            return Err(SpecflowError::Unauthorized(format!(
                "action {} must be IntentVerified before authorization, found {:?}",
                approval.action_id, record.state
            )));
        }

        let now = self.clock.now_wall();
        if now > record.expires_at {
            let _ = self
                .ledger
                .transition(
                    record.action_id.clone(),
                    ActionState::IntentVerified,
                    ActionState::Expired,
                    Some("action expired before authorization".to_owned()),
                )
                .await;
            return Err(SpecflowError::Stale(format!(
                "action {} has expired",
                record.action_id
            )));
        }

        if now > approval.expires_at {
            return Err(SpecflowError::Unauthorized(format!(
                "approval for action {} has expired",
                approval.action_id
            )));
        }

        if !approval.auth_context.is_identified() {
            return Err(SpecflowError::Unauthorized(
                "approval missing tenant or principal identity".to_owned(),
            ));
        }

        if approval.principal != record.principal {
            return Err(SpecflowError::Unauthorized(
                "approval principal does not match prepared action".to_owned(),
            ));
        }

        verify_identity_and_epoch(&record, &approval.auth_context)?;

        let expected_hash = compute_plan_hash(
            &record.action_id,
            &record.tenant,
            &record.principal,
            &record.tool,
            &record.schema_version,
            &record.canonical_args,
            record.policy_epoch,
            &record.source_versions,
        );
        if approval.plan_hash != record.plan_hash || approval.plan_hash != expected_hash {
            return Err(SpecflowError::Unauthorized(format!(
                "approval plan_hash mismatch for action {}",
                record.action_id
            )));
        }

        if current_sources != &record.source_versions {
            return Err(SpecflowError::Stale(format!(
                "source preconditions changed for action {}",
                record.action_id
            )));
        }

        self.ledger
            .transition(
                record.action_id.clone(),
                ActionState::IntentVerified,
                ActionState::Authorized,
                None,
            )
            .await?;

        self.get_required(&approval.action_id).await
    }

    pub async fn commit(
        &self,
        action_id: &ActionId,
        auth: &AuthContext,
        deadline: Option<MonoTime>,
    ) -> Result<ToolCallResponse> {
        let record = self.get_required(action_id).await?;
        match record.state {
            ActionState::UnknownOutcome => {
                return Err(SpecflowError::UnknownCommitOutcome {
                    action_id: action_id.0.clone(),
                    reason: record.detail.unwrap_or_else(|| {
                        "previous commit outcome unknown; reconcile first".to_owned()
                    }),
                });
            }
            ActionState::Committed => {
                return Err(SpecflowError::Stale(format!(
                    "action {action_id} already committed"
                )));
            }
            ActionState::Committing => {
                return Err(SpecflowError::UnknownCommitOutcome {
                    action_id: action_id.0.clone(),
                    reason: "commit already in progress".to_owned(),
                });
            }
            ActionState::Authorized => {}
            other => {
                return Err(SpecflowError::Unauthorized(format!(
                    "action {action_id} is {other:?}, not Authorized"
                )));
            }
        }

        if self.clock.now_wall() > record.expires_at {
            let _ = self
                .ledger
                .transition(
                    action_id.clone(),
                    ActionState::Authorized,
                    ActionState::Expired,
                    Some("action expired before commit".to_owned()),
                )
                .await;
            return Err(SpecflowError::Stale(format!(
                "action {action_id} has expired"
            )));
        }

        verify_identity_and_epoch(&record, auth)?;

        self.ledger
            .transition(
                action_id.clone(),
                ActionState::Authorized,
                ActionState::Committing,
                None,
            )
            .await?;

        let req = ToolCallRequest {
            turn: None,
            auth: auth.clone(),
            tool: record.tool.clone(),
            args: record.canonical_args.clone(),
            idempotency_key: Some(record.idempotency_key.clone()),
            deadline,
            speculative: false,
        };

        match self.executor.call(req).await {
            Ok(resp) => {
                let target = if resp.is_error {
                    ActionState::Failed
                } else {
                    ActionState::Committed
                };
                self.ledger
                    .transition(action_id.clone(), ActionState::Committing, target, None)
                    .await?;
                Ok(resp)
            }
            Err(err) => {
                let uncertain = matches!(
                    err,
                    SpecflowError::Timeout(_)
                        | SpecflowError::Unavailable(_)
                        | SpecflowError::Protocol(_)
                        | SpecflowError::Cancelled(_)
                        | SpecflowError::Storage(_)
                );
                if uncertain {
                    let reason = err.to_string();
                    self.ledger
                        .mark_unknown_outcome(action_id.clone(), reason.clone())
                        .await?;
                    Err(SpecflowError::UnknownCommitOutcome {
                        action_id: action_id.0.clone(),
                        reason,
                    })
                } else {
                    self.ledger
                        .transition(
                            action_id.clone(),
                            ActionState::Committing,
                            ActionState::Failed,
                            Some(err.to_string()),
                        )
                        .await?;
                    Err(err)
                }
            }
        }
    }

    pub async fn reconcile(
        &self,
        action_id: &ActionId,
        final_state: ActionState,
        detail: impl Into<String>,
    ) -> Result<PreparedAction> {
        self.ledger
            .reconcile(action_id.clone(), final_state, detail.into())
            .await?;
        self.get_required(action_id).await
    }

    async fn get_required(&self, action_id: &ActionId) -> Result<PreparedAction> {
        self.ledger
            .get(action_id.clone())
            .await?
            .ok_or_else(|| SpecflowError::Storage(format!("action {action_id} not found")))
    }
}

fn verify_identity_and_epoch(record: &PreparedActionRecord, auth: &AuthContext) -> Result<()> {
    if !auth.is_identified() {
        return Err(SpecflowError::Unauthorized(
            "missing tenant or principal identity".to_owned(),
        ));
    }
    if auth.tenant != record.tenant || auth.principal != record.principal {
        return Err(SpecflowError::Unauthorized(
            "identity mismatch with prepared action".to_owned(),
        ));
    }
    if auth.policy_epoch != record.policy_epoch {
        return Err(SpecflowError::Stale(format!(
            "policy epoch mismatch: expected {}, got {}",
            record.policy_epoch.0, auth.policy_epoch.0
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::json;

    use super::*;
    use crate::clock::ManualClock;
    use crate::types::{ToolCallOrigin, ToolSchema, TurnRef, UpstreamId};

    struct MockExecutor {
        calls: AtomicUsize,
        fail_with: RwLock<Option<SpecflowError>>,
    }

    impl MockExecutor {
        fn new() -> Self {
            Self {
                calls: AtomicUsize::new(0),
                fail_with: RwLock::new(None),
            }
        }

        fn set_error(&self, err: Option<SpecflowError>) {
            *self.fail_with.write().unwrap() = err;
        }

        fn call_count(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }
    }

    impl ToolExecutor for MockExecutor {
        fn list_tools(&self) -> BoxFuture<'_, Result<Vec<ToolSpec>>> {
            Box::pin(async { Ok(Vec::new()) })
        }

        fn call(&self, req: ToolCallRequest) -> BoxFuture<'_, Result<ToolCallResponse>> {
            Box::pin(async move {
                self.calls.fetch_add(1, Ordering::SeqCst);
                if let Some(err) = self.fail_with.read().unwrap().clone() {
                    return Err(err);
                }
                Ok(ToolCallResponse {
                    tool: req.tool,
                    schema_version: SchemaVersion::new("v1"),
                    source_version: SourceVersion::new("s1"),
                    payload: json!({"status": "sent", "idempotency_key": req.idempotency_key}),
                    is_error: false,
                    observed_at: chrono::Utc::now(),
                    observed_mono: MonoTime::ZERO,
                    origin: ToolCallOrigin::Upstream,
                })
            })
        }

        fn cancel_hint(&self, _turn: &TurnRef, _tool: &ToolId) -> BoxFuture<'_, ()> {
            Box::pin(async {})
        }

        fn health(&self) -> BoxFuture<'_, Result<()>> {
            Box::pin(async { Ok(()) })
        }
    }

    fn email_tool() -> ToolSpec {
        ToolSpec {
            id: ToolId::new("email.send"),
            upstream: UpstreamId::new("mail"),
            name: "email.send".to_owned(),
            description: "Send an email".to_owned(),
            schema: ToolSchema {
                version: SchemaVersion::new("v1"),
                input_schema: json!({
                    "type": "object",
                    "required": ["to", "subject", "body"],
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"}
                    }
                }),
                output_schema: None,
            },
            required_scopes: BTreeSet::from(["email.send".to_owned()]),
        }
    }

    fn test_auth() -> AuthContext {
        AuthContext {
            tenant: TenantId::new("tenant-1"),
            principal: PrincipalId::new("user-1"),
            scopes: BTreeSet::from(["email.send".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: "UTC".to_owned(),
        }
    }

    fn test_sources() -> BTreeMap<String, SourceVersion> {
        BTreeMap::from([("contacts".to_owned(), SourceVersion::new("v42"))])
    }

    #[tokio::test]
    async fn prepare_never_dispatches_to_executor() {
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let executor = Arc::new(MockExecutor::new());
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mgr = WriteManager::new(ledger, executor.clone(), clock);

        let prepared = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-1"),
                auth: test_auth(),
                tool: email_tool(),
                args: json!({"to": "alice@example.com", "subject": "Hi", "body": "Hello"}),
                source_versions: test_sources(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();

        assert_eq!(prepared.state, ActionState::Prepared);
        assert_eq!(executor.call_count(), 0);
    }

    #[tokio::test]
    async fn parameter_mutation_invalidates_prior_approval() {
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let executor = Arc::new(MockExecutor::new());
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mgr = WriteManager::new(ledger, executor.clone(), clock.clone());
        let auth = test_auth();
        let sources = test_sources();

        let original_args = json!({"to": "alice@example.com", "subject": "Hi", "body": "Hello"});
        let prepared = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-1"),
                auth: auth.clone(),
                tool: email_tool(),
                args: original_args.clone(),
                source_versions: sources.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();

        let old_approval = Approval {
            action_id: prepared.action_id.clone(),
            plan_hash: prepared.plan_hash.clone(),
            principal: auth.principal.clone(),
            auth_context: auth.clone(),
            expires_at: clock.now_wall() + Duration::seconds(60),
        };

        let mutated_args = json!({"to": "bob@example.com", "subject": "Hi", "body": "Hello"});
        let err = mgr
            .verify_intent(&prepared.action_id, &mutated_args, &sources, &auth)
            .await
            .unwrap_err();
        assert!(matches!(err, SpecflowError::Stale(_)));

        let revised = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-2"),
                auth: auth.clone(),
                tool: email_tool(),
                args: mutated_args.clone(),
                source_versions: sources.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();
        assert_ne!(revised.plan_hash, prepared.plan_hash);

        mgr.verify_intent(&revised.action_id, &mutated_args, &sources, &auth)
            .await
            .unwrap();

        let mismatched_approval = Approval {
            action_id: revised.action_id.clone(),
            ..old_approval
        };
        let auth_err = mgr
            .authorize(&mismatched_approval, &sources)
            .await
            .unwrap_err();
        assert!(matches!(auth_err, SpecflowError::Unauthorized(_)));
        assert_eq!(executor.call_count(), 0);
    }

    #[tokio::test]
    async fn expired_approval_is_rejected() {
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let executor = Arc::new(MockExecutor::new());
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mgr = WriteManager::new(ledger, executor.clone(), clock.clone());
        let auth = test_auth();
        let sources = test_sources();
        let args = json!({"to": "alice@example.com", "subject": "Hi", "body": "Hello"});

        let prepared = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-exp"),
                auth: auth.clone(),
                tool: email_tool(),
                args: args.clone(),
                source_versions: sources.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();

        mgr.verify_intent(&prepared.action_id, &args, &sources, &auth)
            .await
            .unwrap();

        let approval = Approval {
            action_id: prepared.action_id.clone(),
            plan_hash: prepared.plan_hash.clone(),
            principal: auth.principal.clone(),
            auth_context: auth.clone(),
            expires_at: clock.now_wall() + Duration::seconds(5),
        };

        clock.advance_ms(10_000);
        let err = mgr.authorize(&approval, &sources).await.unwrap_err();
        assert!(matches!(err, SpecflowError::Unauthorized(_)));
        assert_eq!(executor.call_count(), 0);
    }

    #[tokio::test]
    async fn duplicate_commit_is_blocked() {
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let executor = Arc::new(MockExecutor::new());
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mgr = WriteManager::new(ledger, executor.clone(), clock.clone());
        let auth = test_auth();
        let sources = test_sources();
        let args = json!({"to": "alice@example.com", "subject": "Hi", "body": "Hello"});

        let prepared = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-dup"),
                auth: auth.clone(),
                tool: email_tool(),
                args: args.clone(),
                source_versions: sources.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();

        mgr.verify_intent(&prepared.action_id, &args, &sources, &auth)
            .await
            .unwrap();

        let approval = Approval {
            action_id: prepared.action_id.clone(),
            plan_hash: prepared.plan_hash.clone(),
            principal: auth.principal.clone(),
            auth_context: auth.clone(),
            expires_at: clock.now_wall() + Duration::seconds(30),
        };
        mgr.authorize(&approval, &sources).await.unwrap();

        let resp = mgr.commit(&prepared.action_id, &auth, None).await.unwrap();
        assert!(!resp.is_error);
        assert_eq!(executor.call_count(), 1);

        let dup_err = mgr
            .commit(&prepared.action_id, &auth, None)
            .await
            .unwrap_err();
        assert!(matches!(dup_err, SpecflowError::Stale(_)));
        assert_eq!(executor.call_count(), 1);
    }

    #[tokio::test]
    async fn timeout_transitions_to_unknown_outcome_and_blocks_retry_until_reconciled() {
        let ledger = Arc::new(InMemoryWriteLedger::new());
        let executor = Arc::new(MockExecutor::new());
        executor.set_error(Some(SpecflowError::Timeout(
            "upstream timed out".to_owned(),
        )));
        let clock = Arc::new(ManualClock::from_epoch_ms(1_700_000_000_000));
        let mgr = WriteManager::new(ledger.clone(), executor.clone(), clock.clone());
        let auth = test_auth();
        let sources = test_sources();
        let args = json!({"to": "alice@example.com", "subject": "Hi", "body": "Hello"});

        let prepared = mgr
            .prepare_locally(PrepareRequest {
                action_id: ActionId::new("act-timeout"),
                auth: auth.clone(),
                tool: email_tool(),
                args: args.clone(),
                source_versions: sources.clone(),
                ttl_ms: 60_000,
                human_preview: None,
            })
            .await
            .unwrap();

        mgr.verify_intent(&prepared.action_id, &args, &sources, &auth)
            .await
            .unwrap();

        let approval = Approval {
            action_id: prepared.action_id.clone(),
            plan_hash: prepared.plan_hash.clone(),
            principal: auth.principal.clone(),
            auth_context: auth.clone(),
            expires_at: clock.now_wall() + Duration::seconds(30),
        };
        mgr.authorize(&approval, &sources).await.unwrap();

        let err = mgr
            .commit(&prepared.action_id, &auth, None)
            .await
            .unwrap_err();
        assert!(matches!(err, SpecflowError::UnknownCommitOutcome { .. }));
        assert_eq!(executor.call_count(), 1);

        let record = ledger
            .get(prepared.action_id.clone())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(record.state, ActionState::UnknownOutcome);

        executor.set_error(None);
        let retry_err = mgr
            .commit(&prepared.action_id, &auth, None)
            .await
            .unwrap_err();
        assert!(matches!(
            retry_err,
            SpecflowError::UnknownCommitOutcome { .. }
        ));
        assert_eq!(executor.call_count(), 1);

        let reconciled = mgr
            .reconcile(
                &prepared.action_id,
                ActionState::Committed,
                "confirmed via provider message id",
            )
            .await
            .unwrap();
        assert_eq!(reconciled.state, ActionState::Committed);
        assert!(ledger.list_unresolved().await.unwrap().is_empty());
    }
}
