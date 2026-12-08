# Security Policy

## Threat Model & Core Guarantees

SpecFlow is a local predictive execution proxy and sidecar that sits between an AI agent host and upstream MCP tool servers.

1. **Zero Speculative Writes**: Tools classified as `write` or `irreversible` (and unknown tools by default) are never speculatively executed.
2. **Fail-Closed Write Authorization**: Prepared writes require explicit `authorize_commit` with matching `action_id`, SHA-256 `plan_hash`, `principal`, non-expired `expires_at`, and `idempotency_key`. `select_prepared` and lightweight System 1 selectors cannot authorize or commit writes (`WriteRequiresAuthorization` without mutating state).
3. **Prepared-Operation Binding & Invalidation**:
   - `prepared_snapshot` and `select_prepared` enforce session ownership, reject closed sessions and stale `(turn, revision)` references, and validate `ActiveTask` authorization scopes.
   - `select_prepared` enforces single-use consumption (`consumed_read_ids` rejects replay), checks `expected_source_version` and post-wait `cache_generation`, and rejects extra arguments or non-string `ids` in `specflow.select_prepared`.
   - `prepared_binding` is cleared on `set_auth` changes and transcript deltas; `invalidate_cache_generation()` clears cached reads, `prepared_binding`, and `pending_evidence` across non-read calls, `commit_write`, `sync_l2`, `RegistryChanged`, and `ResourceChanged`.
   - All speculative reads (root and dependent) are fenced by `cache_generation` before and after upstream execution; `deterministic_read_ids` requires `no_ambiguous_roots` and excludes `Expired` reads.
4. **Principal, Tenant, Scope, and Epoch Isolation**:
   - Speculative cache entries, evidence bundles, and online-learned parameter-passing edges are keyed by `(tenant, principal, policy_epoch, scope_fingerprint, catalog_version)`.
5. **Gateway Identity Boundary & Single-User Research Alpha Enforcement**:
   - **Loopback-Only HTTP MCP (`SpecflowConfig::validate`, `HttpBindConfig::validate`)**: Streamable HTTP MCP servers reject any non-loopback bind address (`127.0.0.1`, `::1`, `localhost` only), even when a bearer token is configured.
   - **Single-Principal Sidecar Ceiling (`ServeRpcState::resolve_auth`)**: Sidecar IPC (`ingest`, `before_response`, `prepared_snapshot`, `select_prepared`, `sync_l2`, `prepare_write`, `authorize_commit`, `oracle_hint`, `external_candidate_hint`) rejects any `auth_context` whose `(tenant, principal, policy_epoch)` differs from the gateway's `default_auth` or whose `scopes` exceed `default_auth.scopes`.
   - **Session Scope Attenuation on Direct MCP Calls (`SpecflowEngine::effective_session_auth`)**: Direct MCP `tools/call` and `specflow.select_prepared` referencing `_meta["specflow.dev/turn"]` verify session identity and monotonically intersect scopes with `SessionState.auth`, preventing static-identity scope escalation and cross-session cache hits.
   - **Multi-Tenant Restriction**: Multi-tenant deployments over a single shared gateway are not supported in research alpha; run one isolated `specflow serve` instance per principal.
6. **Execution Integrity & Prompt-Injection Containment**:
   - Cache keys require exact canonical JSON argument equality unless an explicit read-only `ToolEquivalencePolicy` rule is configured.
   - `compiled_context` evidence is tagged with `untrusted_boundary = true` and `verified_for` metadata; tool outputs are never promoted to system instructions.
7. **Loopback Sidecar Binding**: `specflow serve` sidecar TCP sockets require non-empty bearer tokens and reject non-loopback bind addresses.

## Safe Single-User Deployment Instructions

- Bind downstream MCP and sidecar transports strictly to loopback (`stdio`, Unix domain socket, or `127.0.0.1` with `--mcp-auth-token` and `--sidecar-token`).
- Configure `--tenant`, `--principal`, and `--scopes` on `specflow serve` to match the single user's least-privilege scope ceiling.
- Keep `examples/specflow.toml` defaults (`mode = "transparent"`, `context.enabled = false`, `mcp.expose_prepared_selector = false`) unless explicitly evaluating experimental modes.
- Isolate multiple users by running separate `specflow serve` processes with separate SQLite files (`--sqlite-db`) and tokens.

## Reporting a Vulnerability

Please report security issues privately to the repository maintainers before public disclosure, including reproduction steps, affected crate/version, and impact assessment.
