use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::sync::watch;

use crate::clock::MonoTime;
use crate::error::{Result, SpecflowError};
use crate::types::{
    AuthContext, CanonicalArgs, PolicyEpoch, PrincipalId, SchemaVersion, SourceVersion, TenantId,
    ToolCallOrigin, ToolCallResponse, ToolId, UpstreamId,
};

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CacheKey {
    pub tenant_id: TenantId,
    pub principal_id: PrincipalId,
    pub auth_scope_fingerprint: String,
    pub policy_epoch: PolicyEpoch,
    pub upstream_id: UpstreamId,
    pub tool_id: ToolId,
    pub schema_version: SchemaVersion,
    pub canonical_args: CanonicalArgs,
    pub context_dependencies: BTreeMap<String, String>,
    pub locale_timezone: String,
    pub relevant_source_version: SourceVersion,
}

impl CacheKey {
    #[allow(clippy::too_many_arguments)]
    pub fn from_auth(
        auth: &AuthContext,
        upstream_id: UpstreamId,
        tool_id: ToolId,
        schema_version: SchemaVersion,
        canonical_args: CanonicalArgs,
        context_dependencies: BTreeMap<String, String>,
        relevant_source_version: SourceVersion,
    ) -> Self {
        Self {
            tenant_id: auth.tenant.clone(),
            principal_id: auth.principal.clone(),
            auth_scope_fingerprint: auth.scope_fingerprint(),
            policy_epoch: auth.policy_epoch,
            upstream_id,
            tool_id,
            schema_version,
            canonical_args,
            context_dependencies,
            locale_timezone: format!("{}|{}", auth.locale, auth.timezone),
            relevant_source_version,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CacheValue {
    Positive(ToolCallResponse),
    Negative(SpecflowError),
}

#[derive(Debug, Clone, PartialEq)]
pub struct CacheEntry {
    pub value: CacheValue,
    pub observed_at: DateTime<Utc>,
    pub expires_at: DateTime<Utc>,
    pub observed_mono: MonoTime,
    pub expires_mono: MonoTime,
    pub approx_bytes: usize,
}

impl CacheEntry {
    pub fn is_fresh(&self, now_mono: MonoTime) -> bool {
        now_mono < self.expires_mono
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum CacheLookup {
    Positive(ToolCallResponse),
    Negative(SpecflowError),
}

struct StoredEntry {
    entry: CacheEntry,
    lru_seq: u64,
}

struct CacheInner {
    max_bytes: usize,
    total_bytes: usize,
    next_seq: u64,
    entries: HashMap<CacheKey, StoredEntry>,
    lru_index: BTreeMap<u64, CacheKey>,
    inflight: HashMap<CacheKey, watch::Sender<Option<Result<ToolCallResponse>>>>,
}

impl CacheInner {
    fn new(max_bytes: usize) -> Self {
        Self {
            max_bytes,
            total_bytes: 0,
            next_seq: 1,
            entries: HashMap::new(),
            lru_index: BTreeMap::new(),
            inflight: HashMap::new(),
        }
    }

    fn bump_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    fn remove_key(&mut self, key: &CacheKey) -> Option<CacheEntry> {
        let stored = self.entries.remove(key)?;
        self.lru_index.remove(&stored.lru_seq);
        self.total_bytes = self.total_bytes.saturating_sub(stored.entry.approx_bytes);
        Some(stored.entry)
    }

    fn evict_expired(&mut self, now_mono: MonoTime) {
        let expired: Vec<CacheKey> = self
            .entries
            .iter()
            .filter(|(_, stored)| !stored.entry.is_fresh(now_mono))
            .map(|(k, _)| k.clone())
            .collect();
        for key in expired {
            self.remove_key(&key);
        }
    }

    fn evict_lru_until(&mut self, required_free_for: usize) {
        while self.total_bytes.saturating_add(required_free_for) > self.max_bytes {
            let Some((&seq, key)) = self.lru_index.iter().next() else {
                break;
            };
            let key = key.clone();
            self.lru_index.remove(&seq);
            if let Some(stored) = self.entries.remove(&key) {
                self.total_bytes = self.total_bytes.saturating_sub(stored.entry.approx_bytes);
            }
        }
    }

    fn insert(&mut self, key: CacheKey, entry: CacheEntry, now_mono: MonoTime) -> bool {
        if entry.approx_bytes > self.max_bytes {
            return false;
        }
        self.remove_key(&key);
        self.evict_expired(now_mono);
        self.evict_lru_until(entry.approx_bytes);
        if self.total_bytes.saturating_add(entry.approx_bytes) > self.max_bytes {
            return false;
        }
        let seq = self.bump_seq();
        self.total_bytes = self.total_bytes.saturating_add(entry.approx_bytes);
        self.lru_index.insert(seq, key.clone());
        self.entries.insert(
            key,
            StoredEntry {
                entry,
                lru_seq: seq,
            },
        );
        true
    }
}

#[derive(Clone)]
pub struct ScopedCache {
    inner: Arc<Mutex<CacheInner>>,
}

impl ScopedCache {
    pub fn with_max_mib(max_cache_mib: usize) -> Self {
        let max_bytes = max_cache_mib.saturating_mul(1024 * 1024).max(1);
        Self::with_max_bytes(max_bytes)
    }

    pub fn with_max_bytes(max_bytes: usize) -> Self {
        Self {
            inner: Arc::new(Mutex::new(CacheInner::new(max_bytes.max(1)))),
        }
    }

    pub fn get(&self, key: &CacheKey, now_mono: MonoTime) -> Option<CacheLookup> {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        let (is_fresh, old_seq) = {
            let stored = inner.entries.get(key)?;
            (stored.entry.is_fresh(now_mono), stored.lru_seq)
        };
        if !is_fresh {
            inner.remove_key(key);
            return None;
        }
        let new_seq = inner.bump_seq();
        inner.lru_index.remove(&old_seq);
        inner.lru_index.insert(new_seq, key.clone());
        let stored = inner.entries.get_mut(key)?;
        stored.lru_seq = new_seq;
        match &stored.entry.value {
            CacheValue::Positive(resp) => {
                let mut hit = resp.clone();
                hit.origin = ToolCallOrigin::CacheHit;
                Some(CacheLookup::Positive(hit))
            }
            CacheValue::Negative(err) => Some(CacheLookup::Negative(err.clone())),
        }
    }

    pub fn insert_positive(
        &self,
        key: CacheKey,
        response: ToolCallResponse,
        ttl_ms: u64,
        now_mono: MonoTime,
        now_wall: DateTime<Utc>,
    ) -> bool {
        if ttl_ms == 0 || response.is_error {
            return false;
        }
        let approx_bytes = estimate_key_bytes(&key)
            .saturating_add(estimate_response_bytes(&response))
            .max(1);
        let expires_mono = now_mono.saturating_add_ms(ttl_ms);
        let expires_at =
            now_wall + chrono::Duration::milliseconds(i64::try_from(ttl_ms).unwrap_or(i64::MAX));
        let entry = CacheEntry {
            value: CacheValue::Positive(response),
            observed_at: now_wall,
            expires_at,
            observed_mono: now_mono,
            expires_mono,
            approx_bytes,
        };
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        inner.insert(key, entry, now_mono)
    }

    pub fn insert_negative(
        &self,
        key: CacheKey,
        error: SpecflowError,
        negative_ttl_ms: u64,
        now_mono: MonoTime,
        now_wall: DateTime<Utc>,
    ) -> bool {
        if negative_ttl_ms == 0 {
            return false;
        }
        let approx_bytes = estimate_key_bytes(&key)
            .saturating_add(error.to_string().len())
            .saturating_add(64);
        let expires_mono = now_mono.saturating_add_ms(negative_ttl_ms);
        let expires_at = now_wall
            + chrono::Duration::milliseconds(i64::try_from(negative_ttl_ms).unwrap_or(i64::MAX));
        let entry = CacheEntry {
            value: CacheValue::Negative(error),
            observed_at: now_wall,
            expires_at,
            observed_mono: now_mono,
            expires_mono,
            approx_bytes,
        };
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        inner.insert(key, entry, now_mono)
    }

    pub fn acquire_inflight(&self, key: CacheKey) -> CoalesceRole {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        if let Some(tx) = inner.inflight.get(&key) {
            return CoalesceRole::Follower(InFlightWaiter { rx: tx.subscribe() });
        }
        let (tx, _rx) = watch::channel(None);
        inner.inflight.insert(key.clone(), tx.clone());
        CoalesceRole::Leader(InFlightGuard {
            inner: Arc::clone(&self.inner),
            key,
            tx,
            completed: false,
        })
    }

    pub(crate) fn is_inflight(&self, key: &CacheKey) -> bool {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .inflight
            .contains_key(key)
    }

    pub fn inflight_len(&self) -> usize {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .inflight
            .len()
    }

    pub fn invalidate_principal(&self, tenant: &TenantId, principal: &PrincipalId) -> usize {
        self.invalidate_where(|k| &k.tenant_id == tenant && &k.principal_id == principal)
    }

    pub fn invalidate_tool(&self, tool: &ToolId) -> usize {
        self.invalidate_where(|k| &k.tool_id == tool)
    }

    pub fn invalidate_schema_version(
        &self,
        tool: &ToolId,
        schema_version: &SchemaVersion,
    ) -> usize {
        self.invalidate_where(|k| &k.tool_id == tool && &k.schema_version == schema_version)
    }

    pub fn invalidate_policy_epoch(&self, epoch: PolicyEpoch) -> usize {
        self.invalidate_where(|k| k.policy_epoch == epoch)
    }

    pub fn invalidate_source_version(&self, source_version: &SourceVersion) -> usize {
        self.invalidate_where(|k| &k.relevant_source_version == source_version)
    }

    fn invalidate_where(&self, pred: impl Fn(&CacheKey) -> bool) -> usize {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        let matching: Vec<CacheKey> = inner.entries.keys().filter(|k| pred(k)).cloned().collect();
        let count = matching.len();
        for key in matching {
            inner.remove_key(&key);
        }
        count
    }

    pub fn clear(&self) {
        let mut inner = self.inner.lock().expect("cache mutex poisoned");
        inner.entries.clear();
        inner.lru_index.clear();
        inner.total_bytes = 0;
    }

    pub fn len(&self) -> usize {
        self.inner
            .lock()
            .expect("cache mutex poisoned")
            .entries
            .len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn total_bytes(&self) -> usize {
        self.inner.lock().expect("cache mutex poisoned").total_bytes
    }
}

#[allow(clippy::large_enum_variant)]
pub enum CoalesceRole {
    Leader(InFlightGuard),
    Follower(InFlightWaiter),
}

pub struct InFlightGuard {
    inner: Arc<Mutex<CacheInner>>,
    key: CacheKey,
    tx: watch::Sender<Option<Result<ToolCallResponse>>>,
    completed: bool,
}

impl InFlightGuard {
    pub fn complete(mut self, result: Result<ToolCallResponse>) {
        self.completed = true;
        {
            let mut inner = self.inner.lock().expect("cache mutex poisoned");
            inner.inflight.remove(&self.key);
        }
        let _ = self.tx.send(Some(result));
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        if !self.completed {
            if let Ok(mut inner) = self.inner.lock() {
                inner.inflight.remove(&self.key);
            }
            let _ = self.tx.send(Some(Err(SpecflowError::Cancelled(
                "in-flight request leader dropped".to_owned(),
            ))));
        }
    }
}

pub struct InFlightWaiter {
    rx: watch::Receiver<Option<Result<ToolCallResponse>>>,
}

impl InFlightWaiter {
    pub async fn wait(mut self, timeout: Option<Duration>) -> Result<ToolCallResponse> {
        let wait_fut = async {
            let guard = self.rx.wait_for(|slot| slot.is_some()).await.map_err(|_| {
                SpecflowError::Cancelled("in-flight leader channel closed".to_owned())
            })?;
            match guard.as_ref() {
                Some(Ok(resp)) => {
                    let mut joined = resp.clone();
                    joined.origin = ToolCallOrigin::InFlightJoin;
                    Ok(joined)
                }
                Some(Err(err)) => Err(err.clone()),
                None => Err(SpecflowError::Cancelled(
                    "in-flight result missing".to_owned(),
                )),
            }
        };

        match timeout {
            Some(dur) => tokio::time::timeout(dur, wait_fut)
                .await
                .map_err(|_| SpecflowError::Timeout("in-flight wait timed out".to_owned()))?,
            None => wait_fut.await,
        }
    }
}

fn estimate_key_bytes(key: &CacheKey) -> usize {
    key.tenant_id.as_str().len()
        + key.principal_id.as_str().len()
        + key.auth_scope_fingerprint.len()
        + key.upstream_id.as_str().len()
        + key.tool_id.as_str().len()
        + key.schema_version.as_str().len()
        + key.canonical_args.as_bytes().len()
        + key.locale_timezone.len()
        + key.relevant_source_version.as_str().len()
        + key
            .context_dependencies
            .iter()
            .map(|(k, v)| k.len() + v.len())
            .sum::<usize>()
        + 128
}

fn estimate_response_bytes(resp: &ToolCallResponse) -> usize {
    let payload_len = serde_json::to_vec(&resp.payload)
        .map(|v| v.len())
        .unwrap_or(64);
    resp.tool.as_str().len()
        + resp.schema_version.as_str().len()
        + resp.source_version.as_str().len()
        + payload_len
        + 128
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::clock::{Clock, ManualClock};

    fn make_auth(
        tenant: &str,
        principal: &str,
        scopes: &[&str],
        epoch: u64,
        tz: &str,
    ) -> AuthContext {
        AuthContext {
            tenant: TenantId::new(tenant),
            principal: PrincipalId::new(principal),
            scopes: scopes.iter().map(|s| (*s).to_owned()).collect(),
            policy_epoch: PolicyEpoch(epoch),
            locale: "en-US".to_owned(),
            timezone: tz.to_owned(),
        }
    }

    fn make_key(
        auth: &AuthContext,
        schema: &str,
        args: serde_json::Value,
        src_ver: &str,
    ) -> CacheKey {
        CacheKey::from_auth(
            auth,
            UpstreamId::new("mock"),
            ToolId::new("weather.forecast"),
            SchemaVersion::new(schema),
            CanonicalArgs::from_value(&args).expect("canonical"),
            BTreeMap::new(),
            SourceVersion::new(src_ver),
        )
    }

    fn make_response(clock: &ManualClock, payload: serde_json::Value) -> ToolCallResponse {
        ToolCallResponse {
            tool: ToolId::new("weather.forecast"),
            schema_version: SchemaVersion::new("v1"),
            source_version: SourceVersion::new("s1"),
            payload,
            is_error: false,
            observed_at: clock.now_wall(),
            observed_mono: clock.now_mono(),
            origin: ToolCallOrigin::Upstream,
        }
    }

    #[test]
    fn enforces_cross_tenant_scope_timezone_and_epoch_isolation() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);

        let auth_a = make_auth("tenant-a", "user-1", &["weather.read"], 1, "Europe/Lisbon");
        let key_a = make_key(&auth_a, "v1", json!({"city": "Porto"}), "s1");
        let resp = make_response(&clock, json!({"temp_c": 21}));

        assert!(cache.insert_positive(
            key_a.clone(),
            resp,
            30_000,
            clock.now_mono(),
            clock.now_wall()
        ));

        assert!(matches!(
            cache.get(&key_a, clock.now_mono()),
            Some(CacheLookup::Positive(r)) if r.origin == ToolCallOrigin::CacheHit
        ));

        let diff_tenant = make_key(
            &make_auth("tenant-b", "user-1", &["weather.read"], 1, "Europe/Lisbon"),
            "v1",
            json!({"city": "Porto"}),
            "s1",
        );
        assert!(cache.get(&diff_tenant, clock.now_mono()).is_none());

        let diff_scope = make_key(
            &make_auth("tenant-a", "user-1", &["calendar.read"], 1, "Europe/Lisbon"),
            "v1",
            json!({"city": "Porto"}),
            "s1",
        );
        assert!(cache.get(&diff_scope, clock.now_mono()).is_none());

        let diff_tz = make_key(
            &make_auth(
                "tenant-a",
                "user-1",
                &["weather.read"],
                1,
                "America/New_York",
            ),
            "v1",
            json!({"city": "Porto"}),
            "s1",
        );
        assert!(cache.get(&diff_tz, clock.now_mono()).is_none());

        let diff_epoch = make_key(
            &make_auth("tenant-a", "user-1", &["weather.read"], 2, "Europe/Lisbon"),
            "v1",
            json!({"city": "Porto"}),
            "s1",
        );
        assert!(cache.get(&diff_epoch, clock.now_mono()).is_none());
    }

    #[test]
    fn canonical_json_args_match_regardless_of_key_order() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");

        let key1 = make_key(&auth, "v1", json!({"b": 2, "a": 1}), "s1");
        let key2 = make_key(&auth, "v1", json!({"a": 1, "b": 2}), "s1");
        assert_eq!(key1, key2);

        cache.insert_positive(
            key1,
            make_response(&clock, json!({"ok": true})),
            10_000,
            clock.now_mono(),
            clock.now_wall(),
        );
        assert!(matches!(
            cache.get(&key2, clock.now_mono()),
            Some(CacheLookup::Positive(_))
        ));
    }

    #[test]
    fn monotonic_ttl_expiry_and_reads_never_extend_ttl() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");
        let key = make_key(&auth, "v1", json!({"city": "Lisbon"}), "s1");

        cache.insert_positive(
            key.clone(),
            make_response(&clock, json!({"temp_c": 24})),
            5_000,
            clock.now_mono(),
            clock.now_wall(),
        );

        clock.advance_ms(4_000);
        assert!(cache.get(&key, clock.now_mono()).is_some());

        clock.advance_ms(1_000);
        assert!(cache.get(&key, clock.now_mono()).is_none());
        assert!(cache.is_empty());
    }

    #[test]
    fn invalidation_by_schema_principal_epoch_and_source_version() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");
        let key = make_key(&auth, "v1", json!({"city": "Porto"}), "s1");

        cache.insert_positive(
            key.clone(),
            make_response(&clock, json!({"temp_c": 19})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        );
        assert_eq!(
            cache.invalidate_schema_version(
                &ToolId::new("weather.forecast"),
                &SchemaVersion::new("v1")
            ),
            1
        );
        assert!(cache.get(&key, clock.now_mono()).is_none());

        cache.insert_positive(
            key.clone(),
            make_response(&clock, json!({"temp_c": 19})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        );
        assert_eq!(
            cache.invalidate_principal(&TenantId::new("tenant-a"), &PrincipalId::new("user-1")),
            1
        );
        assert!(cache.is_empty());

        cache.insert_positive(
            key.clone(),
            make_response(&clock, json!({"temp_c": 19})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        );
        assert_eq!(cache.invalidate_policy_epoch(PolicyEpoch(1)), 1);
        assert!(cache.is_empty());

        cache.insert_positive(
            key.clone(),
            make_response(&clock, json!({"temp_c": 19})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        );
        assert_eq!(
            cache.invalidate_source_version(&SourceVersion::new("s1")),
            1
        );
        assert!(cache.is_empty());
    }

    #[test]
    fn negative_cache_only_when_ttl_positive_and_never_masquerades_as_ok() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");
        let key = make_key(&auth, "v1", json!({"city": "Atlantis"}), "s1");

        assert!(!cache.insert_negative(
            key.clone(),
            SpecflowError::Unavailable("upstream 503".to_owned()),
            0,
            clock.now_mono(),
            clock.now_wall(),
        ));
        assert!(cache.get(&key, clock.now_mono()).is_none());

        assert!(cache.insert_negative(
            key.clone(),
            SpecflowError::Unavailable("upstream 503".to_owned()),
            2_000,
            clock.now_mono(),
            clock.now_wall(),
        ));
        assert!(matches!(
            cache.get(&key, clock.now_mono()),
            Some(CacheLookup::Negative(SpecflowError::Unavailable(_)))
        ));

        clock.advance_ms(2_000);
        assert!(cache.get(&key, clock.now_mono()).is_none());
    }

    #[test]
    fn bounded_lru_evicts_oldest_entries() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_bytes(900);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");

        let k1 = make_key(&auth, "v1", json!({"city": "Porto"}), "s1");
        let k2 = make_key(&auth, "v1", json!({"city": "Lisbon"}), "s1");
        let k3 = make_key(&auth, "v1", json!({"city": "Madrid"}), "s1");

        assert!(cache.insert_positive(
            k1.clone(),
            make_response(&clock, json!({"c": 1})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        ));
        assert!(cache.insert_positive(
            k2.clone(),
            make_response(&clock, json!({"c": 2})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        ));
        assert!(cache.get(&k1, clock.now_mono()).is_some());
        assert!(cache.insert_positive(
            k3.clone(),
            make_response(&clock, json!({"c": 3})),
            30_000,
            clock.now_mono(),
            clock.now_wall(),
        ));

        assert!(cache.get(&k2, clock.now_mono()).is_none());
        assert!(cache.get(&k1, clock.now_mono()).is_some());
        assert!(cache.get(&k3, clock.now_mono()).is_some());
        assert!(cache.total_bytes() <= 900);
    }

    #[tokio::test]
    async fn inflight_coalescing_joins_and_caller_timeout_does_not_poison_other_waiters() {
        let clock = ManualClock::from_epoch_ms(1_700_000_000_000);
        let cache = ScopedCache::with_max_mib(1);
        let auth = make_auth("tenant-a", "user-1", &["weather.read"], 1, "UTC");
        let key = make_key(&auth, "v1", json!({"city": "Porto"}), "s1");

        let leader = match cache.acquire_inflight(key.clone()) {
            CoalesceRole::Leader(g) => g,
            CoalesceRole::Follower(_) => panic!("expected leader"),
        };
        let follower_timeout = match cache.acquire_inflight(key.clone()) {
            CoalesceRole::Follower(w) => w,
            CoalesceRole::Leader(_) => panic!("expected follower 1"),
        };
        let follower_ok = match cache.acquire_inflight(key.clone()) {
            CoalesceRole::Follower(w) => w,
            CoalesceRole::Leader(_) => panic!("expected follower 2"),
        };

        let timed_out = follower_timeout.wait(Some(Duration::from_millis(15))).await;
        assert!(matches!(timed_out, Err(SpecflowError::Timeout(_))));
        assert_eq!(cache.inflight_len(), 1);

        let expected = make_response(&clock, json!({"temp_c": 20}));
        leader.complete(Ok(expected.clone()));
        assert_eq!(cache.inflight_len(), 0);

        let joined = follower_ok
            .wait(Some(Duration::from_millis(100)))
            .await
            .expect("second follower must succeed");
        assert_eq!(joined.payload, expected.payload);
        assert_eq!(joined.origin, ToolCallOrigin::InFlightJoin);
    }
}
