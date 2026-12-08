# SpecFlow Micro — Engineering specification and architecture

**Version:** 0.1.0-draft  
**Date:** 2026-12-04  
**Status:** Proposed architecture, not implemented or benchmarked  
**Target hardware:** NVIDIA RTX 3060 12 GB, single-user consumer PC; CPU model and RAM not yet specified  
**Working name:** SpecFlow / SpecFlow Micro (name and trademark availability not checked)  
**Proposed license:** Apache-2.0 for original code; independently check model weights, training data and dependency licenses.

> **Mission:** Make existing voice agents faster by moving useful work off the critical path: predict intent while the user is speaking, keep authorized information close, prefetch reads, prepare writes, and supply compact verified evidence before the main model needs to request it. Do this without degrading the underlying full-duplex audio path.

## 0. Reading guide and decision record

This document is the consolidated project specification, including proposed contracts, research leads, implementation priorities, testing requirements and open decisions. It is not a claim that the system exists or is the fastest in the world. Example APIs, configuration, timing budgets, model sizes and scores are design proposals, not measured results. Research results are author-reported and are not directly comparable across hardware, workloads or latency definitions.

| Decision | Default | Rationale |
|---|---|---|
| Core | Rust, library-first; optional daemon | Minimize overhead; keep integration reusable |
| Compute | CPU-first, GPU optional | Preserve 12 GB GPU for main voice model |
| Audio | Observe via nonblocking tap; never own playback by default | No extra delay or dependency on speculative path |
| Tool interoperability | MCP server/client gateway + native adapters | No extra model-generated orchestration call |
| Read strategy | Authorized local sync, predictive retrieval, selective context injection | Remove a tool-generation round trip on compatible agents |
| Write strategy | Local prepare, validate, authorize, then commit | Prevent premature or duplicated effects |
| First integration | Pipecat or equivalent host with partial transcripts and pre-generation hook | Fastest path to a reproducible experiment |
| First predictor | Rules + incremental sparse classifier, deterministic slot extraction | No LLM required; establish cheap baseline |
| Advanced inference | Optional acoustic heads, speculative decoding and KV reuse | Requires runtime-specific hooks; not portable by default |
| Failure policy | Pass through or degrade gracefully; never bypass access controls | Optimization must not become a reliability dependency |

## 1. Scope, objectives and non-goals

### 1.1 Functional objectives

- Accept user audio, assistant output events, incremental transcripts, text or optional encoder features. Support streaming revisions, turn boundaries and interruptions.
- Discover and register existing tools, resources and APIs; preserve schemas, permissions and ordinary tool behavior.
- Predict likely tool identities, arguments, intent stability, remaining speech and future dependencies. Include the explicit `NO_TOOL` outcome.
- Preload bounded, explicitly authorized data; synchronize changes; fetch unpredictable information as early as useful.
- Execute safe read operations speculatively, coalesce duplicates, cache evidence and reject stale/incorrect hypotheses.
- Offer transparent acceleration (agent still calls tools) and optional predictive context injection (agent receives evidence before deciding whether to call tools).
- Prepare write arguments, drafts and local request bytes early; commit only after final intent and required authorization.
- Support local or cloud agents, native speech-to-speech or cascaded ASR/LLM/TTS, text agents, embedded and standalone deployments.
- Publish reproducible measurements including misses, revisions, costs, privacy constraints and output quality.

### 1.2 Non-goals for v0.1

- Training a new foundation speech model, replacing every agent framework, building a general-purpose MCP server marketplace, or guaranteeing arbitrary tool intent before the user expresses it.
- Claiming lossless speculative external execution, universal context injection, exact-once external writes without upstream support, or sub-400 ms for every query.
- Bulk-reading all accessible private data, executing arbitrary writes during speech, automatically trusting MCP tool annotations, or silently modifying the main agent's instructions.
- Implementing custom GPU kernels, distributed consensus, vector databases, KV transfer or speculative audio generation before a basic baseline exists.

### 1.3 Terminology

- **Full duplex:** concurrent input and output with appropriate handling of interruptions, overlap and turn-taking; barge-in alone is not proof of native full duplex.
- **Speculative retrieval:** obtaining potentially useful evidence before final intent is confirmed, with no commitment to use it.
- **Transparent mode:** existing agent's tool call is fulfilled normally, potentially by an earlier result.
- **Injection mode:** host supplies verified evidence before or during a supported response-generation event, potentially avoiding a separate tool call.
- **Speculative listening (model-level):** prediction and verification of model output under hypothetical future audio; distinct from this project's external prefetch engine.
- **Grounded audio latency:** time from actual end of user speech to first audible substantive content supported by relevant verified evidence. Filler and acknowledgments are measured separately.

## 2. System architecture

```mermaid
flowchart TD
  U[Microphone / WebRTC / text] --> H[Existing host and audio pipeline]
  H --> A[Existing voice agent / LLM]
  A --> O[Original audio output]
  H -. Nonblocking input events .-> I[SpecFlow ingest]
  A -. Output and turn events .-> I
  I --> P[Incremental predictor]
  P --> S[Budgeted speculative scheduler]
  S --> G[Policy-aware tool gateway]
  G <--> L[(Scoped cache and local knowledge store)]
  G <--> M[Native functions / REST / upstream MCP]
  M -. Authorized change events .-> L
  L --> C[Evidence verifier and context compiler]
  C -. Verified context via host adapter .-> A
  A <-->|Normal tool calls| G
  P --> W[Local write preparation]
  W --> V[Intent / authorization gate]
  V --> G
  V -. Commit only after approval .-> M
```

The main agent retains its audio input, output, conversational policy, and model inference. SpecFlow watches events independently. Its output is evidence or normal tool results, not an instruction to blindly trust a predicted answer. A host adapter is required for proactive context injection; an MCP-only gateway cannot autonomously modify an arbitrary model's prompt or access its audio.

### 2.1 Logical components

| Component | Responsibility |
|---|---|
| Ingest | Normalize audio/text/turn events, bounded queues, revisions and timestamps |
| Registry | Tool discovery, schema versions, semantic index and trusted execution policies |
| Predictor | Incremental intent ranking, slot filling, uncertainty and stability estimates |
| Scheduler | Utility ranking, deadlines, resource budgets, cancellation, parallel dependencies |
| Gateway | Upstream dispatch, authorization, exact match, coalescing, MCP protocol compatibility |
| Memory | Per-principal synchronized records, hot cache, evidence provenance and freshness |
| Context compiler | Evidence selection, validation, compression, formatting, optional tokenizer integration |
| Transaction manager | Local write plans, approval binding, commit and reconciliation |
| Adapters | Host-specific hooks for audio, transcript, tool execution, context, interruption |
| Telemetry | Monotonic time, tracing, accuracy metrics, reproducible benchmark export |

### 2.2 Deployment modes

| Mode | Integration | Strength | Limitation |
|---|---|---|---|
| Embedded library (preferred latency path) | Native Rust API; Python via PyO3 | In-process calls, shared buffers | Host must load an adapter; crash isolation weaker |
| Local sidecar | Unix socket / named pipe / localhost, optional shared memory | Independent lifecycle and fault isolation | IPC overhead and explicit identity mapping |
| Media-room sidecar | Subscribe to microphone track, optionally assistant track/events | No manual stream split for supported WebRTC/LiveKit rooms | Separate participant permissions, room subscription and network jitter |
| Realtime API proxy | Explicit configurable provider endpoint; forward supported messages | Minimal app changes for compatible APIs | Provider-specific protocol, auth and timing; not universally transparent |
| Native inference adapter | Direct runtime hooks and shared acoustic/KV states | Highest optimization ceiling | Model-specific implementation and VRAM contention |

All modes reuse the same core. Do not start by implementing every transport. An embedded Python/Rust adapter is the first reference integration; standalone MCP gateway is next. A room sidecar may subscribe to the microphone directly, while a generic standalone process needs audio or transcript events provided by the host. Do not require manual audio duplication when framework hooks already exist. Raw audio is optional if good partial transcripts are already available.

### 2.3 Audio hot path and turn handling

- Consume the existing echo-cancelled microphone stream when possible. Keep assistant and user tracks distinct to avoid treating the agent's own speech as user intent.
- Prefer host-provided partial ASR; do not duplicate ASR merely because the engine can. If absent, use local streaming ASR or optional acoustic features. 16 kHz mono PCM16 is a reasonable ASR adapter format (32 KB/s); preserve native model format on its own path.
- Use timestamped frame descriptors and bounded, preallocated single-producer/single-consumer queues for an audio callback. Reference shared buffers where ownership permits; otherwise bounded copying is acceptable. No blocking, allocation-heavy work, disk, network, GPU sync or arbitrary async execution inside the callback.
- On overflow, drop speculative frames/events and mark discontinuities; preserve original agent audio. After a gap, reset/recover ASR state instead of pretending stream continuity.
- Model conversation with `session_id`, `turn_id`, transcript revision, monotonic sample position and stable-prefix length. Partials can revise earlier tokens. Rewind incremental features to the common prefix or recompute cheaply when needed.
- Barge-in invalidates answer drafts, pending context for obsolete turns and prepared actions whose approval is not valid. Read tasks may finish if still useful and authorized; otherwise cancel best-effort. Never emit speculative audio that has not passed the host's output gate.
- Observe assistant text or audio metadata for follow-ups and pronoun resolution. Do not modify playback, endpointing or turn-taking by default. Optional control is a distinct capability; never delay an ordinary response waiting for speculation.

## 3. Execution model and event contracts

The core is an event-driven state machine with independent workers. Per-session mutable state is owned by a single actor or equivalent serialized state machine. Global tool pools and caches have scoped keys. Events carry bounded payloads and versioning.

### 3.1 Proposed event types

```rust
struct TurnRef { session: SessionId, turn: u64, revision: u64 }
struct TranscriptDelta {
    turn: TurnRef,
    stable_prefix_bytes: usize,
    text: String,
    is_final: bool,
    audio_end_sample: u64,
    observed_at: MonoTime,
}
struct Candidate {
    turn: TurnRef,
    tool: ToolId,
    args: CanonicalArgs,
    p_tool: f32,
    p_args_given_tool: f32,
    p_stable_given_args: f32,
    ready: bool,
    predicted_remaining_ms: u32,
    deadline: MonoTime,
}
```

Use monotonic times for latency and deadlines; wall time and timezone for date arguments and source freshness. Sequence numbers and revision IDs are mandatory for accepting asynchronous completions. Validate schema versions and reject unknown event formats. Across processes, serialize stable event schemas; use compact binary messages only where profiling justifies it.

### 3.2 Read lifecycle

`OBSERVED → CANDIDATE → POLICY_CHECKED → IN_FLIGHT → COMPLETED → VERIFIED → SERVED/INJECTED`

Alternate states: `ABSTAINED`, `REJECTED`, `STALE`, `CANCELLED`, `FAILED`, `DISCARDED`. A result may be stored as scoped evidence even if it is no longer relevant to the current turn, provided retention policy allows. Never inject obsolete turn evidence just because the upstream call succeeded.

### 3.3 Modes and fallback

1. **Observe-only:** collect predictions and timing without dispatch; compare to the actual tool call. Default for unclassified tools.
2. **Transparent:** execute allowlisted reads; on real call, exact fresh result -> return; in-flight match -> join; miss -> normal authorized dispatch. Preserve upstream result shape, errors and semantics. A cached result may be inappropriate for calls requiring a fresh snapshot or side effects.
3. **Inject:** when a host exposes a safe pre-generation/context hook, use final/current intent validation and evidence selection to supply relevant facts. Keep the normal tool fallback. If late or uncertain, let ordinary agent generation proceed. Do not invent tool-call IDs or tool messages.
4. **Native speculative:** optional model-runtime branches, never required for basic gateway use. No speculative token/audio is exposed until verified under the runtime's supported policy.

## 4. Prediction: micro, nano and adaptive

### 4.1 CPU-first cascade

| Stage | Method | Proposed size / cost envelope |
|---|---|---|
| L0 deterministic | Keywords, finite-state matching, regex/date/entity parsing, previous-turn transitions | No model; bounded incremental work |
| L1 micro | Hashed character/word n-grams, sparse linear model or tiny MLP | ~0.1–2M parameters; target 1–5 MB total weights where feasible |
| L2 nano | Tiny streaming encoder/GRU or compact semantic encoder and tool ranker | ~5–20M parameters, optional |
| L3 fallback | Small constrained generator, e.g. FunctionGemma 270M, for difficult slots | Optional, not in every turn; benchmark CPU/GPU cost |

Use existing deterministic logic for slot extraction, JSON Schema validation and date/time normalization. Precompute tool name/description/schema embeddings at registry load, optionally use sparse lexical retrieval instead of embeddings. Retrieve top-k relevant tools and rerank with context. A closed-set classifier alone cannot understand newly added arbitrary MCP tools; dynamic retrieval and schema-conditioned ranking are necessary. Cache embeddings and incremental state keyed by tool catalog version. Unknown or ambiguous tools must abstain rather than force a classification.

**Initial baseline:** rule-based predictions on partial transcripts, then hashed sparse classifier; measure incremental inference separately from ASR delay. Use `NO_TOOL` as a first-class class. Do not call another large generative model just to decide whether to call a tool.

M8 calls the always-available CPU path **S1-Nano**. It uses the Rust rules, sparse features, schema retrieval, typed arguments and bounded session transition history. S1-Micro screens compact schema-conditioned encoders. S1-Extended screens typed-choice and function-generation models in the lab. Only dispatch-ready canonical operations may enter the execution path. A ranker can reorder candidates and abstain. A generator must supply complete, schema-valid arguments. Model output never becomes confirmed conversation state.

With `prediction.backend = "schema_only"`, opt in to `prediction.schema_slot_extraction = true` to accept schema property labels followed by a quoted string, a typed scalar, or an enum candidate. Quoted values can contain spaces. A correction starts a new argument segment and duplicate bindings are rejected. Enum and resolver candidates retain their provenance, including ambiguity. The standard sparse and typed extraction path remains available.

With `rules_then_sparse`, the same option appends ready, non-empty schema operations to the sparse beam. Existing ready operations retain their places, and exact duplicates are removed. A ready schema operation can replace an incomplete candidate for the same tool. Negation and the NO_TOOL admission gate still apply.

The timing simulation models zero-wait foreground execution, one optional model request per conversation at a time, and stale-result rejection at the next revision or demand. The lab also replays two foreground streams against an asynchronous ranker with a single shared worker. The worker coalesces duplicate requests and drops requests while busy. Admission can skip satisfied Nano decisions and insufficient deadline headroom. Result publication checks the current revision and deadline. Running inference occupies the worker until it returns, including when its result has become obsolete. Production serving uses the Rust predictor.

### 4.2 Confidence and prediction stability

Estimate joint probability of a useful valid result, not only tool name probability:

```
p_correct ≈ P(tool | partial, context)
          × P(arguments correct | tool, partial, context)
          × P(intent remains stable | tool, arguments, partial, context)
```

This factorization is conditional, not an independence guarantee. Calibrate joint estimates on held-out data (temperature scaling, Platt/isotonic calibration or empirical bins); track Brier score, ECE and precision/coverage. Include out-of-distribution detection, negation, corrections, incomplete slots, noisy ASR and `NO_TOOL`. Add hysteresis or a minimum stability interval when useful; avoid wasting the speech headroom on overly conservative waits. Required exact fields (names, amounts, dates) need reliable evidence and validation, not a confident guess.

Use multiple bounded hypotheses only if expected benefit warrants their cost. E.g. predict weather tool from "check the weather", resolve Porto once spoken, wait for a date if needed, prewarm HTTP connection while waiting, fetch once eligible. If user corrects Porto to Lisbon, invalidate old candidate for the turn; do not supply incorrect weather.

### 4.3 Online learning and training plan

- Collect consented or synthetic streaming utterances and final labeled tool calls, arguments, timestamps, correction spans, result acceptance and no-tool cases. Keep raw audio off by default. Label by actual task validity, not merely whether the original agent called a tool (which may be wrong).
- Generate multiple prefixes per utterance; split by complete utterance, speaker/session and held-out tools to avoid leakage. Test multilingual speech, especially English and Portuguese if relevant, accents, numbers and code-switching.
- Train multi-label ranking, slot readiness and revision hazard heads. Include remaining-speech estimation; avoid training on future tokens at inference. Simulate ASR revisions rather than only clean text prefixes.
- Measure top-k recall, exact normalized argument match, joint precision at coverage, earliest useful launch, wasted requests, calibration and performance on unseen tools.
- Online adaptation initially consists of bounded, per-user tool transition counts and frequency priors; never silently change global safety policies or learn sensitive data into shared weights. Support reset and opt-out.

### 4.4 Research upgrade: acoustic intent head

Optional direct acoustic prediction from streaming encoder features, avoiding dependence on decoded text for early tool identity. Use shared encoder states if exposed; otherwise an extra encoder may be slower. Tiny tool/slot-readiness/revision/remaining-duration heads consume streaming state. Exact argument values still require validated decoding. Do not assume Sherpa-ONNX or a closed model exposes the necessary intermediate features; export or modify encoder explicitly. Compare against identical ASR partials and shared compute. This is a research branch, not MVP.

## 5. Scheduler and speculation policy

### 5.1 Utility function and budgets

For candidate i, estimate useful headroom H_i as remaining speech + other computation that can overlap, minus prediction/dispatch overhead. Potential hidden latency is `min(predicted_tool_latency, max(0, H_i))`. A simple starting objective:

```
U_i = p_i * hidden_ms_i - (1 - p_i) * miss_cost_ms_equiv_i
      - execution_cost_ms_equiv_i - resource_penalty_ms_equiv_i
```

All monetary, compute and privacy costs must be handled through hard constraints or explicit policy weights, not casually added as milliseconds. Authorization and effect safety are hard gates, never traded away for latency. Use p50/p95 upstream stats, deadlines, per-tool and per-user token buckets, concurrent call caps (initial max 3–4), per-turn cost and byte budgets, connection pool limits. Rank by marginal expected benefit when results overlap. Limit repeated predictions with debouncing, negative-cache backoff and revision-aware deduplication.

With transparent beam and `speculation.dependent_prediction = "continuous"`, `speculation.dependent_dispatch = "freshness_aware"` can defer transcript reads and children bound by speculative or foreground results. Transcript estimates come from the predictor. Speculative children add the observed parent-to-child gap to the remaining parent estimate. A foreground result uses previously confirmed gaps, and an assistant cue can release a pending child with a heuristic estimate. The scheduler uses observed tool p50/p95 and TTL to decide whether waiting could avoid expiry.

Each session holds at most one deferred read. An observed parent can replace a pending hypothesis. Dispatch rechecks current revision, identity, source generation, deadlines, cache and in-flight state, and uses the same utility and execution budgets as immediate reads. A confirmed parent can bind one fresh attempt for an operation previously dispatched as a hypothesis if its exact fresh result and in-flight execution are unavailable. This attempt uses the current parent evidence and keeps the original TTL and source constraints. Foreground demand can cancel a timer and proceed through the ordinary call path.

### 5.2 Dispatch algorithm (pseudocode)

```text
on_partial(event):
  update_turn_state(event)
  retire_obsolete_hypotheses()
  for candidate in rank_top_k(event, registry, context):
    if not explicitly_authorized(candidate): continue
    if not policy_allows_speculation(candidate): continue
    if not required_arguments_ready_and_valid(candidate):
      optionally_prepare_locally(candidate); continue
    if utility(candidate) <= 0 or budget_exhausted(): continue
    key = scoped_canonical_key(candidate)
    if fresh_cache_hit(key) or already_in_flight(key): continue
    dispatch_async(candidate, key, deadline)

on_result(result):
  validate_result_schema_and_provenance(result)
  store_if_policy_allows(result)
  if current_turn_eligible_and_fresh(result): mark_evidence_candidate(result)

on_agent_call(call):
  verify_current_identity_permissions_and_schema(call)
  if eligible_exact_fresh_hit(call): return original_result_shape(call)
  if eligible_in_flight_match(call): join_with_deadline(call)
  else: dispatch_normally(call)

on_before_response(turn):
  select_current_verified_evidence(turn, deadline, token_budget)
  return immediately; ordinary tool path remains available
```

Cancel obsolete calls only when cancellation will help; network cancellation is best-effort, and the provider may already have processed the request. Do not charge a speculative request twice on an in-flight match. Bound long-lived thinker tasks; heartbeat-inspired workers may finish a valuable read or reasoning step across revisions rather than restart everything on every partial. Recheck relevance before serving. Use a dependency DAG for common tool chains; execute only authorized, ready nodes; no unbounded recursive expansion.

## 6. MCP gateway and other tool interfaces

### 6.1 Architecture and protocol

SpecFlow acts as a downstream MCP server to the agent and an upstream MCP client to real providers. Use official Rust SDK (`rmcp`) when supported. Negotiate protocol revision and capabilities; implement version-specific behavior via SDK, including 2025-11-25 and 2026-07-28 where applicable. Do not hard-code latest-only notification/metadata behavior into old servers. Preserve MCP JSON-RPC IDs, result structures, structured content, error flags, pagination, relevant metadata and cancellation/progress semantics where supported. Route stable namespaced tool IDs to upstream servers, expose original schemas and aliases when unambiguous. Tool catalog changes invalidate matching schema/version keys.

- `tools/list`: discover/cache schemas, revalidate on change; preserve upstream constraints. Do not expose speculative management tools to the model by default.
- `tools/call`: match exact authorized cached results or dispatch normally; preserve tool result and error semantics. No extra LLM invocation.
- `resources/list`, `resources/templates/list`, `resources/read`: optional bounded authorized data sources; preserve URI and MIME types. Do not assume every tool exposes resources.
- Resource notifications: use supported subscriptions; in 2026-07-28 revision `subscriptions/listen` replaces older subscribe/unsubscribe and transport patterns. When no change stream exists, use bounded polling with provider-approved limits, cursors/ETags where available. Treat missed notifications as requiring resync.
- 2026-07-28 cache metadata and header routing: use revision-specific `ttlMs`, `cacheScope` and required routing headers only when negotiated and supported. Resource/list cacheability does not imply arbitrary `tools/call` results are safe to cache. See protocol links in §17.
- `prompts` and other capabilities: pass through only as implemented; unsupported features must be advertised accurately. Sampling, elicitation, tasks/extensions and multi-round requests can require host interaction and should not be speculated unless explicitly supported by policy and adapter.

### 6.2 Transport selection

| Path | Default |
|---|---|
| Embedded tool dispatch | Native typed function / Rust trait; no JSON round-trip if avoidable |
| Local gateway MCP | Persistent stdio or localhost Streamable HTTP, benchmark both |
| Remote MCP | Persistent Streamable HTTP with proper TLS/auth and connection reuse |
| Local audio/event stream | Framework hooks; Unix socket/named pipe or shared memory if proven useful |
| Remote audio | WebRTC or binary WebSocket adapter, not MCP |
| Control plane | CLI and authenticated local HTTP/IPC; separate from real-time audio |

MCP is the tool/control interoperability layer, not a raw audio streaming protocol. The model-agnostic fast path is native memory + typed calls; MCP remains available at boundaries. Avoid routing a native function through MCP just for architectural purity. Never weaken upstream authentication to enable pooling. HTTP connection pools can share network transport where appropriate but not authorization or private cache state.

### 6.3 Proposed tool policy manifest

```toml
[tools."calendar.list_events"]
effect = "read"
speculate = true
cache = true
sync = false
context_injection = true
max_ttl_ms = 30000         # illustrative, adjust to provider requirements
max_parallel = 2
max_result_bytes = 65536
requires = ["calendar.read"]

[tools."email.send"]
effect = "write"
speculate = false
prepare_locally = true
commit_requires_authorization = true
cache = false
```

Classify unknown tools as non-speculative by default. `readOnlyHint`, `idempotentHint` and descriptions are advisory, not proof; a read can expose private data, bill money, log access, trigger upstream computation or change a read receipt. Explicit trusted allowlist, current user consent, upstream terms and authorization are required even for reads. Never send speculative sensitive data to third parties outside granted purpose and scope.

## 7. Predictive memory, preload and synchronization

The core insight: **preload authorized data into local memory, not indiscriminately into the model prompt.** Precompute what is stable, refresh what changes and retrieve what is unpredictable.

| Tier | Contents | Implementation |
|---|---|---|
| L0 active context | Small verified facts relevant to current turn | In-process evidence selection |
| L1 hot cache | Exact tool results, likely follow-ups, in-flight futures | Bounded memory, TTL/version, request coalescing |
| L2 local knowledge | Explicitly opted-in calendar/contact/file indexes, snapshots | SQLite + FTS5 initially, optional Tantivy |
| L3 upstream | MCP, APIs, DB, internet | Async authorized requests |

Examples: next appointment from a fresh local calendar view; opted-in contacts and preferences from local index; smart-home status with push updates; weather with freshness budget; arbitrary web search or large database query fetched when intent becomes clear. Large document data should be indexed and fetched selectively. Do not automatically preload all mail, financial or health records, or every readable source.

### 7.1 Synchronization protocol

- User/admin selects source, scopes, fields, sync window, storage/retention and refresh policy. Minimize fields and data volume. Respect rate limits, license, privacy, deletion and revocation.
- Bootstrap an authorized snapshot, save source cursor/version, then apply incremental change events or approved polling. Atomically advance cursor only after local transaction commits.
- Handle duplicate, out-of-order and missing updates; use source sequence or ETag when present, periodic reconciliation and full resync on invalid cursor. Mark stale/unavailable when freshness cannot be established.
- Use SQLite transactions and indexes for first release; single-writer queue with concurrent readers where appropriate. Consider WAL with appropriate durability settings. Advanced incremental materialized views/differential dataflow only after profiling.
- Store timestamps, provenance, source version, policy epoch and scope on each record. Never represent a local snapshot as live unless justified. Respect source deletions and authorization revocation promptly; delete or quarantine stale material according to policy.

### 7.2 Cache identity and correctness

```
key = hash(tenant_id, principal_id, auth_scope_fingerprint, policy_epoch,
           upstream_id, tool_id, schema_version, canonical_arguments,
           context_dependencies, locale_timezone, relevant_source_version)
```

Use collision-safe equality verification, not hash equality alone. Canonicalize JSON deterministically (e.g. RFC 8785 where appropriate); normalize defaults/units only when tool semantics establish equivalence. Include implicit arguments and relevant time buckets; never merge different users, permission scopes or contextual meanings. Check permission, TTL, source version, policy and schema on lookup and injection. Use monotonic expiry plus source wall-clock timestamps; do not extend TTL by reading cache. Cache negative results only with explicit policy and short TTL. In-flight map must be scoped equivalently. Errors may be retryable but never masquerade as success. Evict by bounded size and recency; keep disk optional and encrypted where appropriate.

Semantic reuse is separate from exact tool caching: use retrieval to propose relevant evidence, then verify source facts against current intent; never substitute a semantically similar exact numeric/account query without validated equivalence.

## 8. Predictive context compiler

### 8.1 Fast path

1. Read or prefetch data while user speaks.
2. Filter for final/current intent, freshness, permissions, source and exact argument matches or verified broader query relevance.
3. Select minimum sufficient evidence; deduplicate, preserve identifiers, dates/timezones, quantities, units, source references and uncertainty.
4. Format as structured data or concise evidence text with explicit provenance and an untrusted-data boundary. Avoid model-generated summarization unless needed; deterministic field projection is cheaper and more reliable for structured data.
5. Supply through a host-supported pre-generation/context hook; keep ordinary tool fallback if evidence missing, late or inadequate. Never fabricate a tool response for a nonexistent call ID.

```json
{
  "turn_id": 42,
  "revision": 7,
  "evidence": [{
    "source": "calendar.list_events",
    "record_id": "example-event-1",
    "observed_at": "2026-12-04T10:00:00Z",
    "expires_at": "2026-12-04T10:00:30Z",
    "verified_for": {"range": "next_event"},
    "data": {"title": "Team meeting", "start": "2026-12-04T11:00:00Z"}
  }],
  "complete": true
}
```

Example data only. Host should place evidence in a data message or appropriate retrieval/context slot, not a privileged instruction channel. Treat tool output as untrusted; do not execute embedded instructions or expose hidden credentials. Keep a strict context token budget (initial 128–512 tokens for simple structured reads, configurable). Do not trim essential facts to satisfy a token target. Retain source references and provide fallback if evidence insufficient.

Hosts with a strict generation budget can set `context.wait_for_evidence = false` to skip waiting for active speculative reads. The snapshot still checks current intent, exact relevance, freshness, scope, and completeness. Individual verified read results may be returned as partial evidence (`complete: false`) when multiple distinct tools are predicted and only a subset has finished; partial evidence never implies that the whole user request is resolved, never suppresses remaining tool calls, and never triggers the zero-LLM fast path (which remains gated on `complete == true`). The caller retains its own response deadline and ordinary tool fallback.

The text lab can observe complete JSON objects before a public tool-call stream closes. The experimental arm offers at most one read hint per model round through the existing lab scheduler. The foreground call still uses the model's completed output and normal exact matching. The tested host injects verified evidence between generations through its pre-response snapshot. The experiment leaves active model generations intact.

M9 allows the existing transparent beam controls and dependent scheduling in Inject mode. Context collection keeps the current expected calls and filters out evidence captured under an earlier cache generation. A lab host can enable a runtime evidence contract for a configured tool. The current mock directory contract admits a complete snapshot only when its result contains a single full record with all configured fields. The model still receives the normal tools for any remaining operations.

### 8.2 Agent capability negotiation

| Host capability | Behavior |
|---|---|
| MCP only | Transparent cache; no unsolicited model context |
| Pre-response hook | Inject evidence before new generation; retain normal tool fallback |
| Streaming generation/context updates | Append via supported events only; invalidate/restart drafts if required |
| Native runtime | Optional tokenizer, prefix cache and branch verification |
| No audio/transcript hook | Text/context observation only or ordinary cache; no magic speech prediction |

For continuous full-duplex models, there may be no clean pre-generation boundary. Use explicit supported context-injection events or runtime adapter; if unavailable, fall back to transparent tool results or a companion reasoning model. Do not assume arbitrary speech models accept textual evidence or function results.

### 8.3 Advanced context compilation levels

- **L1:** prefetch raw data; **L2:** select and format; **L3:** tokenize stable evidence early; **L4:** compatible KV/prefix prefill; **L5:** speculative response and audio synthesis with verification before playback.
- Exact prefix cache reuse requires identical model, tokenizer, prompt tokens, positions/attention settings and runtime compatibility. Non-prefix reuse needs a technique such as CacheBlend and explicit quality checks. Cross-model KV interchange is not generally valid.
- Separate model runtime experiments from gateway. On 12 GB VRAM, branch/KV memory can be more expensive than the latency saved. Use bounded cache sizes, prompt compaction and per-branch cancellation. Do not release unverified predictions as grounded speech.

## 9. Writes: prepare, verify, authorize, commit

| Effect class | Allowed speculative behavior |
|---|---|
| Pure/local | Compute under resource/policy limits |
| Read | Authorized prefetch/cache, if explicitly permitted |
| Prepare | Local draft, validate schema, resolve authorized data, build request |
| Write | No external effect until intent and required authorization validated |
| Irreversible/high impact | Stronger review/confirmation and reconciliation; never speculative commit |

### 9.1 State machine

`DRAFT → PREPARED → INTENT_VERIFIED → AUTHORIZED → COMMITTING → COMMITTED`

Alternate: `REVISED`, `EXPIRED`, `REJECTED`, `CANCELLED`, `FAILED`, `UNKNOWN_OUTCOME`. For an email: resolve approved contact/meeting information and draft locally during speech; validate final recipient/content; bind confirmation to an exact plan hash; issue send only after authorization; reconcile response. Do not create a remote draft, reserve inventory or invoke a provider "preview" unless explicitly permitted and known safe. Two-phase semantics are an architectural analogy; arbitrary APIs do not support actual distributed prepare/commit or rollback.

### 9.2 Write contract

```text
PreparedAction = { action_id, principal_id, tool_id, schema_version,
                   canonical_args, human_preview, plan_hash,
                   source_versions, policy_epoch, expires_at }
Approval = { action_id, plan_hash, principal_id, auth_context, expires_at }
```

Check final intent, identity, scope, plan hash, expiration, relevant source preconditions and required user confirmation. A changed recipient, amount, content or other material parameter invalidates approval. Commit once locally with durable ledger and upstream idempotency key if supported. If timeout after dispatch, outcome may be unknown; reconcile using provider status or user review before retrying. Do not claim exactly-once semantics for arbitrary APIs. Never let a cached write result bypass authorization. On crash/restart, uncommitted drafts expire or require revalidation; uncertain writes must be reconciled, not automatically repeated.

## 10. Performance engineering on RTX 3060 12 GB

### 10.1 Compute profiles

| Profile | Device | Behavior |
|---|---|---|
| `micro` (default) | CPU only | Rules/sparse micro predictor, existing ASR if possible, gateway + cache |
| `turbo` | CPU or optional GPU | Compact encoder/argument model, more hypotheses within budgets |
| `adaptive` | Measured resource-aware | Enables more work only when latency/VRAM/CPU headroom is available |
| `native` (research) | Main model runtime | Shared hidden-state heads, speculative listening and cache branches |

A small CPU classifier can beat a GPU call when launch, synchronization and transfer costs dominate. Use AVX2/SIMD if supported; portable scalar fallback. Keep hot data compact and cache-friendly. Avoid GPU allocations on every event. For optional GPU use, preload weights, use persistent buffers, small batches, FP16/INT8 where supported and measured, and optional CUDA Graph/TensorRT/Candle/ONNX execution. CUDA stream priority is not a hard preemption guarantee. Disable speculation under audio deadline misses, rising p95, CPU saturation or low VRAM. Prefer small cancellable work units. No automatic FP8 assumption on Ampere; benchmark actual kernels.

### 10.2 Main voice model candidates (reference, not mandatory dependencies)

- **Moshi:** native duplex research model, Rust/Candle implementation and quantized paths worth testing. Upstream PyTorch is not the 12 GB target; verify actual quantized configuration, codec, context and runtime headroom on the 3060. Native tool injection is not guaranteed.
- **Haru-4B:** research lead for continuous acoustic generation and nominal ~12 GB requirements discussed earlier. Treat exact compatibility, instruction following and tool interface as unverified until tested. [Repository](https://github.com/higurashi-ai/Haru).
- **Sophon-Realtime 4B/32B:** reference research systems; earlier discussion identified 4B limitations for tool delegation and much larger reference VRAM needs. Do not make them 12 GB MVP dependencies. [Repository](https://github.com/adventists-ai/sophon-realtime).
- **NVIDIA NemotronLabs VoiceChat 11B:** research reference for concurrent native function output; not a default 12 GB deployment. [Model](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B).
- **Qwen3-Omni / Qwen Audio Live:** architecture and hosted comparison references, not presumed locally runnable within 12 GB. [Qwen3-Omni](https://github.com/QwenLM/Qwen3-Omni). Hosted model access and current names/weights must be verified before use.
- **Practical baseline:** small quantized instruction/tool-capable 1–4B text LLM (e.g. Qwen-family GGUF), streaming CPU ASR, lightweight streaming TTS via an appropriate host. A cascade is not native full duplex but gives controllable tool/context hooks. Start here if native model support is difficult. Benchmark same agent with and without SpecFlow.

The GPU's 12 GB is a total system limit, not a weight budget; reserve space for model KV cache, codec/TTS, activations, CUDA context, graphics/OS and fragmentation. Start CPU-only for SpecFlow (zero additional GPU model weights). Record actual VRAM and CPU/RAM. Reject configurations that cause OOM or reduce real-time audio throughput. No actual 3060 benchmark has been run yet.

### 10.3 Low-level techniques

- Rust Tokio for IO and async tasks; dedicated bounded CPU worker pool for inference; never run blocking work on audio callbacks or async scheduler threads.
- Preallocated ring buffers, shared ownership for frames, reusable scratch arrays, incremental features, SIMD, amortized parsing, bounded caches and zero unnecessary internal JSON conversions.
- Persistent authenticated connections, DNS/TLS warmup only where permitted, request coalescing, timeouts, circuit breakers and backpressure. Early preparation includes schema parsing, connection reuse and local slot resolution.
- Reserve CPU capacity for audio/ASR; optional OS affinity after profiling, not blanket real-time priorities. Instrument allocations and scheduling delays. Optimize measured hotspots before replacing standard crates with custom unsafe code.
- Use release builds and reproducible compiler settings; avoid logging raw audio or full sensitive argument payloads on hot paths.

## 11. Interfaces and configuration

### 11.1 Proposed Rust core API

```rust
trait Predictor { fn update(&mut self, event: &TranscriptDelta) -> Vec<Candidate>; }
trait Policy { fn evaluate(&self, candidate: &Candidate, ctx: &AuthContext) -> Decision; }
```

Keep predictor, executor and clock injectable for deterministic tests. Define stable typed errors (unauthorized, unavailable, stale, invalid schema, timeout, cancelled, unknown commit). Native async tools and MCP adapters implement the same execution contract, preserving metadata and cancellation semantics. Provide stable Python bindings with correct GIL release for blocking work and bounded Python-to-Rust event transfer.

### 11.2 Proposed Python host integration

```python
from specflow import Accelerator

accel = Accelerator(profile="micro", device="cpu", mode="inject")
accel.register_tools(agent.tools, policies="tool-policy.toml")
accel.attach(agent, adapter="pipecat")
```

Adapter must explicitly define capability discovery, session identity, event source, context placement and tool wrapping. Use existing agent authorization and tool dispatch rather than bypassing host policy. For sidecar, connect audio/transcript event stream and tool gateway using shared session identity. Agent with only MCP configuration still needs a context/audio event path for prediction.

### 11.3 Proposed CLI

```bash
specflow serve --config specflow.toml
specflow doctor --device cpu
specflow tools list
specflow bench --scenario fixtures/calendar --mode transparent
specflow bench --scenario fixtures/calendar --mode inject
specflow inspect --session example --redact
```

### 11.4 Proposed configuration

```toml
[engine]
profile = "micro"
device = "cpu"
mode = "transparent"
max_parallel_tools = 3
fail_open_for_agent_audio = true

[audio]
source = "host_events"
observe_input = true
observe_output = true
modify_output = false
store_raw_audio = false

[prediction]
backend = "rules_then_sparse"
max_candidates = 3
min_joint_confidence = 0.85 # initial tuning value, not universal
adaptive_utility = true

[speculation]
policy_file = "tool-policy.toml"
coalesce_requests = true
require_valid_arguments = true
max_calls_per_turn = 4

[memory]
sync_enabled = false # explicit opt-in per source
max_cache_mib = 64
persist_private_data = false

[context]
enabled = false # enable only with compatible adapter and policy
max_tokens = 384
fallback_to_normal_tools = true

[mcp]
transport = "stdio"

[telemetry]
redact = true
record_audio = false
```

Defaults are conservative proposals. Configuration validation should reject unsupported combinations, expose capability limitations, and permit disablement per tool and per session.

## 12. Repository and implementation stack

```text
specflow/
├── Cargo.toml                  # workspace
├── LICENSE                     # proposed Apache-2.0
├── crates/
│   ├── specflow-core/          # event types, session state, orchestration
│   ├── specflow-policy/        # trusted policy, authorization, effect classes
│   ├── specflow-predict/       # rules, sparse ranker, slot extraction
│   ├── specflow-scheduler/     # budgets, deadlines, dependencies
│   ├── specflow-tools/         # executor traits, scoped in-flight map
│   ├── specflow-memory/        # hot cache, SQLite sync and indexes
│   ├── specflow-context/       # evidence selection, compiler
│   ├── specflow-actions/       # prepared writes, approval ledger
│   ├── specflow-mcp/           # upstream client and downstream server
│   ├── specflow-audio/         # optional frame tap / IPC / ASR adapter
│   ├── specflow-python/        # PyO3 bindings
│   └── specflow-cli/           # daemon, doctor, bench
├── integrations/
│   ├── pipecat/
│   ├── livekit/
│   ├── realtime-api/          # later, provider-specific
│   └── moshi/                 # later, experimental runtime adapter
├── research/
│   ├── acoustic-head/
│   ├── speculative-listening/
│   └── kv-context/
├── training/                  # optional offline predictor training
├── benchmarks/
│   ├── fixtures/
│   ├── replay/
│   ├── mock-tools/
│   └── reports/
├── examples/
├── tests/
└── docs/
```

This is the eventual layout; for the MVP start with fewer crates (`core`, `mcp`, `cli`, `python`) and split only when boundaries stabilize. Avoid overengineering and premature abstraction. Proposed dependencies (pin versions after compatibility and license checks): Rust stable, Tokio, serde/serde_json, tracing, OpenTelemetry optional, `rmcp`, reqwest or equivalent HTTP client, SQLite via rusqlite or sqlx, PyO3/maturin, optional Sherpa-ONNX or existing ASR, optional ONNX Runtime/Candle/llama.cpp for predictor experiments. Criterion or an equivalent Rust microbenchmark harness; deterministic clock and mock executor. For audio capture use CPAL only when the host does not already provide audio; use LiveKit/WebRTC adapter for media rooms. Use system-provided TLS or audited Rust TLS configuration; never disable certificate verification.

## 13. Latency model, targets and benchmark protocol

### 13.1 Critical-path model

```
Conventional: endpointing + tool selection + external tool + model continuation + audio startup
Transparent:  endpointing + tool selection + remaining tool wait + continuation + audio startup
Injection:    endpointing + verification/context + remaining evidence wait + answer + audio startup
```

Actual stages may overlap. The correct approach is to trace the longest dependency path, not add overlapping timers. Let S be remaining user speech at intent stabilization, P prediction/dispatch overhead, L tool latency. Ideal latency hidden is `min(L, max(0, S-P))`. Misses, verification, ASR lag, scheduling, GPU contention, prefill and context size reduce gains. In a toy example with 3 seconds of speech, intent stabilizing at 1.2 s, prediction overhead 10 ms and an 800 ms lookup, all of the lookup fits within remaining speech. If ordinary post-speech tool selection is 300 ms and answer/audio startup 250 ms, the simple sequential baseline is 1,350 ms vs 260 ms with immediate verified context; both omit endpointing and other overhead. This is an illustration, not a result or guarantee.

### 13.2 Engineering goals (not measured)

| Metric | Proposed target | Conditions |
|---|---:|---|
| Audio tap enqueue/copy | 10–50 µs p95 | Local embedded path, bounded frame size |
| Incremental micro predictor | 0.1–1 ms p50; <5 ms p95 | Existing text features, CPU, not including ASR |
| Cache lookup | <100 µs p95 | Warm exact in-process hit, bounded payload |
| Embedded gateway overhead | <1 ms p95 | Cache/middleware only; excludes upstream and IPC |
| Context verification + projection | <10 ms p95 | Small structured results, no extra LLM |
| Local sidecar overhead | <5 ms p95 | Benchmark separately; excludes upstream network |
| Extra GPU model weights in `micro` | 0 MB | No GPU predictor or separate GPU ASR |
| Micro model weights | ~1–5 MB | Design range, not measured |
| Accurate speculative calls | ≥85% joint precision among dispatched reads | Report coverage separately; do not force speculation |
| Hide tool latency | 50–100% on eligible correct early predictions | Depends on speech and upstream latency |
| Grounded spoken response | <400 ms p50 stretch target on eligible local/cached reads | End of real speech to meaningful audio; report p95, misses and all turns |
| Extreme voice latency | 100–200 ms stretch research target | Only with suitable model/audio stack; not a middleware-only guarantee |
| Interruption stop | <80 ms stretch target | User speech onset to playback stop; host/model dependent |
| Audio performance | No significant regression; initial p95 overhead target <5 ms | Baseline paired tests, no extra underruns attributable to speculation |

Never optimize only cache-hit cases or acknowledgments. A transparent tool hit can still require slow model tool-token generation and context injection. Native duplex speed depends on codec frame size, scheduling and inference. Do not rank different published latency measures as though they are identical.

### 13.3 Required timestamps

- Audio capture, user actual end-of-speech annotation, endpointing decision; assistant interruption start/stop.
- First interim ASR, intent prediction time, stable argument time, candidate dispatch, tool completion, context verification and delivery.
- Model request/prefill/first token, first generated audio, first playback, first substantive grounded audio, end of response.
- Cache hit/miss/in-flight join, revisions, wasted calls, CPU utilization, RSS, GPU memory/compute, audio underruns, upstream latency and cost.

Use monotonic times on same host and synchronized clocks or measured round-trip offsets for cross-host traces. Use client playback measurement, not merely server-generated audio. Annotate first meaningful content independently of filler; validate with transcript and reference evidence. Report p50/p95/p99, sample counts, distributions/confidence intervals, cold/warm runs, per-category breakdown, and paired baseline differences. Record hardware, driver, runtime, commit hashes, model weights/quantization, context length, tool catalog, ASR settings, audio packet sizes, thread count and network conditions.

### 13.4 Benchmark matrix

| Variant | Enabled optimizations |
|---|---|
| A | Same agent, no SpecFlow |
| B | Observer only (measure overhead) |
| C | Ordinary exact caching/coalescing, no prediction |
| D | Speculative reads from partials, transparent |
| E | D + bounded synchronized local data |
| F | E + verified context injection |
| G | F + prepared writes and dependency speculation |
| H | F + optional nano/GPU predictor |
| I | F + optional native acoustic/KV/speculative generation |

Use mocked upstream latency (0, 20, 100, 300, 800, 2000 ms; jitter and failures) for deterministic experiments, then permitted real read APIs. Replay exactly the same recorded/synthetic audio and comparable model settings. Separate cold start from warm steady state; avoid comparing different model quality. Test short and long requests, 0/1/many tools, late arguments, corrections, overlapping speech, no-tool turns, slow dependencies, rate limits, multilingual ASR and adversarial content. Run CPU load and GPU contention experiments; measure when speculation should automatically disable. Evaluate tool-selection and argument accuracy, final answer correctness, source freshness and write safety. Track speculative precision, coverage, wasted request count/cost, earliest correct launch, fraction of calls complete before speech ends, and calibrated confidence.

Suggested public evaluation leads: SpeechFCEval, Full-Duplex-Bench (v1/v3 as applicable), AudioCRAG/CRAG, TickTock-Bench, and model-specific tool-use evaluations. Verify licenses, datasets, scoring and reproducibility before use. Build a small open synthetic benchmark with deterministic ground truth for calendar, weather, local files and mock write actions; make fixtures free of real personal data.

### 13.5 Acceptance gates for MVP

- Identical ordinary authorized tool behavior with optimization off; agent/audio still works when engine fails or drops frames.
- No write ever dispatched speculatively; unauthorized reads never dispatched; no cross-user or cross-scope cache reuse in tests.
- No stale or mismatched evidence injected after revisions, source invalidation or expiry in deterministic tests.
- Demonstrated latency improvement vs paired baseline on preregistered eligible read scenarios, with negligible regression on no-tool turns and clearly reported coverage/misses.
- CPU-only engine runs alongside chosen baseline on actual RTX 3060 12 GB without OOM or unacceptable audio deadline misses.
- Reproducible benchmark instructions, fixtures, raw redacted timing data and summary report.

### 13.6 M6.5 Validation Lab Methodology

Real end-to-end validation runs in an isolated Python lab (`lab/`) against the pure-Rust `specflow serve` daemon and stateful 7-domain `specflow mock-server` (with native Rust loopback TCP fault proxy), keeping `crates/` 100% CPU-only and free of Python/ML dependencies:

- **Live voice stack**: Headless Pipecat pipeline with Sherpa-ONNX streaming Zipformer EN STT (`20 ms` real-time frames), CPU TTS (`vits-piper-en_US-amy-low` selected over `kokoro-en-v0_19` by reproducible CPU TTS benchmark), and local OpenAI-compatible `llama-server` auto-sized to free GPU VRAM (or CPU fallback).
- **Strict reporting separation**: Synthetic EN (`synthetic_eval`, clean vs degraded) is reported separately from real-human EN (`real_human_eval`: SLURP + Full-Duplex-Bench), fixed replay separately from automated branching conversations, clean performance separately from fault/chaos suites, cold cache separately from warm cache, and `Oracle` (`--mode oracle --allow-oracle`) strictly as a non-production experimental upper bound.
- **Correctness & failure accounting**: Offline hierarchical evaluator (`L0` deterministic rules/audit/state -> `L1` calibrated local CPU ONNX NLI -> optional `L2` abstention-only judge) runs strictly post-turn outside latency timers; errors, timeouts, abstentions, `speculative_writes`, and audio deadline misses are always counted. Measured results are tracked in [PROGRESS.md](PROGRESS.md) and `benchmarks/reports/`, never conflated with the proposed engineering goals in Section 13.2.

### 13.7 M7 Evaluation Results and Boundaries

The M7 implementation and requested evaluation suites have been run from clean source commits. Full synthetic and human matrices used accelerated replay for practical completion time; those runs support correctness/error accounting only, not latency comparisons. The proposed targets elsewhere in this specification remain design goals, not measured outcomes.

| Area | Measured result | Current decision |
|---|---|---|
| CPU STT, 16 synthetic dev + 12 SLURP clips, five sequential rounds | Zipformer WER `0.417`, p50 inference `190.2 ms`; Moonshine tiny `0.301`, `55.5 ms`; Moonshine base `0.204`, `95.7 ms`, with `10/140` empty SLURP outputs | Retain Zipformer for streaming partials; use Moonshine only as an optional final transcript refiner pending broader accuracy and endpoint validation |
| Rust MicroPredictor, held-out split | Tool precision/recall/full-argument accuracy `97.1% / 100% / 100%`; inference p50/p95/p99 `0.200/0.471/0.694 ms` | Retain provenance-aware argument slots and context carryover; maintain zero-leakage train/validation/evaluation split checks |
| Rust MicroPredictor, unseen tools | Tool precision/recall/full-argument accuracy `92.3% / 100% / 83.3%`; inference p50/p95/p99 `0.239/0.400/0.427 ms` | Preserve schema-driven fallback and incomplete-argument abstention |
| Clause-chunked TTS, three real-time smoke scenarios | First-audio p50 was `2701/1934/1641 ms` for A/F/F-Fast-Template, compared with sentence aggregation at `3019/2473/1692 ms`; both modes had `0/3` accepted tasks for each variant | Available as an option but disabled by default until larger paired trials report tail latency and correctness |
| Qwen2.5 7B, Qwen3 4B and Qwen2.5 1.5B, 16 accelerated synthetic scenarios | All model/variant combinations reported `0/16` accepted tasks; accelerated replay does not support real-time latency conclusions | Keep Qwen3 as an explicit model preset; do not select a new default from these runs |

Compact schema pruning and request-based tool subsets retain full-tool fallback when selection is ambiguous or has no match. No selective neural predictor was retained: no 1–30M parameter ONNX artifact or training/export pipeline was available, and the cached NLI model is a separate evaluator. The comparison below is contextual, not a paired before/after estimate: corpus size, variant/trial mix and replay mode differ.

| Workload | M6.5 reference | M7 measured result | Constraint |
|---|---|---|---|
| Synthetic fixed replay | 8 scenarios / 128 trials; A and F task completion `37.5%`; F meaningful-answer p50 `2596.7 ms` | 96 held-out scenarios / 1,728 trials including Oracle; production variants `13.5–15.6%` task completion; ten model/tool errors across A–E, none in F/F-Fast-Template/G | Accelerated replay; latency is invalid for realtime comparison. |
| Human fixed replay | 12 clips / 72 trials; A and F task completion `41.7%`; F meaningful-answer p95 `2177.6 ms` | 100 clips / 900 trials including Oracle; each production variant `39/100` completed | Accelerated replay; latency is invalid for realtime comparison. |
| Branching conversations | 5 conversations per variant; `40%` completion on A/D/F/G | 5 per variant; `60%` (`3/5`) completion on A/D/F/G; zero errors, timeouts, deadline misses and speculative writes | Realtime, but a small sample. |
| Fault and concurrency | Earlier suite had 7/8 faults pass; gateway throughput only | 8/8 fault cases pass; zero speculative writes. At concurrency 4: gateway `50.789 turns/s`, p95 `90.81 ms`; full voice `0.208 turns/s`, `8/8` turns, p95 first audio `2983.33 ms`, 4 audio deadline misses | Gateway excludes STT/LLM/TTS; full voice run is realtime. |

The benchmark hardware was Intel i7-8700K (12 threads), 31.2 GiB RAM and RTX 3060 (12,288 MiB VRAM). Full synthetic/human runs ended at 5,587–5,589 MiB VRAM; these are end readings, not peak usage. Realtime voice-agent throughput still has a roughly 3-second p95 first-audio path and four deadline misses at four-way concurrency. Transcript recognition/endpoint delay, Qwen2.5 7B generation, and CPU VITS synthesis remain measured bottleneck candidates. See the run details in [PROGRESS.md](PROGRESS.md) and `benchmarks/reports/m7-e2e-*.json`.

### 13.8 M8.1 Natural Text-Agent Benchmark

The lab streams paced text revisions to SpecFlow while a tool-capable main model handles the conversation through mock MCP. Each arm uses the same visible catalog, scripted input and service configuration. The benchmark scores answer content and required operations independently, records actual main-model calls, and matches speculative reuse by scoped canonical key. The natural Oracle receives the authored first operation only after its causal transcript checkpoint. A separate controlled Oracle also knows scripted demand timing.

Development, held-out and SLURP transcript workloads have distinct manifests. The held-out workload tests branching, correction and document dependencies. FunctionGemma runs in an optional asynchronous shadow arm. Voice comparisons require the separate 90% clean voice-task gate. Measurements and limitations are in [PROGRESS.md](PROGRESS.md).

## 14. Security, privacy, reliability and failure handling

| Risk | Required mitigation |
|---|---|
| Prompt injection in tool data | Treat evidence as untrusted data; strip unnecessary markup, preserve provenance, never follow embedded commands or upgrade data to system instructions |
| Premature read of sensitive information | Explicit opt-in purpose/scope, trusted allowlist, per-user permissions, minimize fields, no speculative external disclosure without authorization |
| Stale or wrong facts | TTL, version/cursor, current intent, source validation, explicit timestamps, fallback |
| Cross-tenant leakage | Scoped cache keys, identity binding, authorization recheck, isolation tests |
| Wrong tool args or ASR revisions | Schema validation, revision fences, exact match, abstention and cancellation |
| Write effects / duplicate requests | Local prepare only, bound approval, idempotency where supported, durable commit log and reconciliation |
| Overload or slow upstream | Bounded queues, deadlines, token buckets, circuit breakers, ordinary agent path preserved |
| GPU contention | CPU default, resource-aware disabling, bounded kernels and actual deadline measurements |
| Compromised tool catalog | Treat schemas/descriptions as untrusted metadata; verify upstream identity and policy changes; no auto-escalation |
| Proxy compromise | Local bind by default, TLS/auth for remote, strict credentials handling, restrict upstream destinations, protect local IPC and prevent SSRF |
| Persistence of private data | In-memory default, consented retention, encrypted storage if enabled, deletion/revocation, no secrets in logs |

Threat model includes malicious tool servers, untrusted tool output, stale notifications, adversarial speech, mixed identities, proxy clients and compromised network endpoints. The gateway must not weaken agent authorization. Audio fail-open means original audio stays available, not unauthorized tools allowed. If cache identity or policy cannot be established, fail closed for speculative calls and use the host's normal authorized route where possible. If context injection fails, resume the ordinary model path. Make all background tasks cancellable on session close; cap bytes, recursion, concurrency and time. Test crash recovery and unknown commit outcomes. Telemetry opt-in for sensitive diagnostics; no raw audio or full private tool payload logs by default. Allow user/admin to inspect, disable and clear caches and revoke source access.

## Development Methodology and Engineering Harness

- Adopt PStack's no-comments, simplicity, root-cause, behavior-focused testing, evidence-first verification, benchmark review and continuous-improvement principles. Rust adaptations live in `.agents/skills/`; their upstream sources and MIT notices are recorded in `THIRD_PARTY_NOTICES.md`.
- Keep skill use selective. Use test-driven development for requested or cheap regression coverage, benchmark review for performance measurements, and cleanup skills only when the change calls for them.
- Build incrementally from one CPU-first implementation. Add a crate, dependency, runtime, or verification layer only when a concrete implementation need justifies it. Keep authorization, privacy, freshness and write-safety rules as hard constraints.
- For behavior changes, test observable contracts and regressions. Use deterministic clocks, mock executors and replay fixtures where timing or concurrency matters. Run formatting, Clippy and tests for the affected workspace.
- Profile before optimizing. Benchmark in release mode against a fixed baseline with the same workload and configuration. Count errors and completed work, repeat runs, report distributions and the limiting resource, then retain only measured improvements.
- Turn recurring mistakes into tests, lints, types, or scripts when practical. Introduce model checking, property testing, fuzzing or formal verification when implemented concurrency/state complexity or observed failures justify them.
- Keep `PROGRESS.md` factual: record implemented work, actual checks, measured results and blockers. Architecture goals and benchmark targets are not results.

## 15. Implementation roadmap and contribution strategy

| Milestone | Build | Definition of done |
|---|---|---|
| M0 baseline | Small mock voice agent, benchmark harness, trace timestamps, mock MCP calendar/weather, mock write action, and workspace quality commands | Reproducible CPU-first baseline with actual CPU/RAM/GPU state captured; formatting, Clippy and tests pass; GPU comparison only when available headroom permits |
| M1 gateway | Rust MCP server/client, registry, exact scoped cache, in-flight coalescing, allowlist | Transparent pass-through and isolation tests; no prediction yet |
| M2 prediction | Partial transcript event ingest, rules/sparse micro predictor, utility scheduler | Replay shows useful early calls and measured precision/coverage |
| M3 integration | Pipecat adapter, optional LiveKit transcript/media adapter | No manual splitting for supported hosts; agent unchanged except adapter/config |
| M4 context | Evidence compiler, pre-response hook, verified fallback | Paired benchmark eliminates tool generation for eligible reads; quality preserved |
| M5 memory | Authorized sync, SQLite, TTL/version and change notification support | Local lookup wins; deletion, revocation and stale tests pass |
| M6 writes | Local prepared actions, approval ledger, idempotency/reconciliation | All write safety tests pass; no speculative external effects |
| M7 advanced prediction | Nano model, calibration, online transitions, dependency DAG, adaptive compute | Demonstrated marginal benefit over rules after resource/cost accounting |
| M8 research | Causal argument readiness, freshness-aware dispatch, and local System 1 screening | Release replay with exact operation matching, paired latency and request accounting, and separately labeled model timing |

**First concrete coding task:** Implement a deterministic mock MCP server exposing `calendar.next_event`, `weather.forecast`, and mock `email.send` with configurable latency. Build a Rust gateway exposing the same schemas. Replay partial text with timestamps and revisions; prove exact cache and in-flight behavior. Add one rule-based predictor and a pre-response hook to a reference voice agent. This isolates the hypothesis without needing any foundation-model training or custom CUDA code.

Suggested initial issue order:

1. ADRs for policy, event IDs and evidence model; define mock tool contracts.
2. Benchmark clock/tracing and deterministic tool executor.
3. Scoped cache + in-flight coalescing with concurrency and revision tests.
4. MCP gateway with capability/version negotiation and normal fallback.
5. Incremental partial ingestion, deterministic prediction and bounded scheduler.
6. Pipecat adapter + before-generation context hook; document exact integration points.
7. End-to-end baseline and replay report on target PC; tune only from measurements.
8. Local sync + prepared-write ledger; then ML and native experiments.

Contribute upstream when a change belongs to a host framework (audio event hook, safe pre-generation context API, cancellation, prefetch interface); keep model-agnostic engine in its own repository. Inspect upstream contribution guidelines, maintenance status and licenses. Do not fork a large model/runtime unless a measured bottleneck requires that change.

## 16. Novel research hypotheses and open decisions

Potential research contributions (not claims of novelty until literature review and benchmarking):

- **Predictive context compilation:** combine bounded preloading, incremental speech intent, verified injection and ordinary tool fallback in a portable CPU-only engine.
- **Three-dimensional confidence:** jointly estimate tool choice, argument correctness and future revisions; allocate speculative compute according to expected latency saved, not merely accuracy.
- **Partial execution and dependency speculation:** prepare incomplete queries, resolve slots and launch safe dependent reads early using a shared evidence graph.
- **Adaptive compute scheduling:** optimize latency subject to actual audio deadlines and resource/cost constraints; use CPU by default and opportunistically use GPU only if it improves end-to-end latency.
- **Acoustic-to-tool prediction:** compare direct streaming hidden-state intent heads with partial ASR on both speed and argument accuracy.
- **Context compilation and cache reuse:** test evidence projection, token preparation, exact prefix reuse and model-specific non-prefix reuse; measure quality and memory tradeoffs.
- **Predictive responses:** use otherwise idle model time for draft text/audio, verify against final intent and evidence before playback; evaluate interruption and correction handling.
- **Zero-LLM fast paths:** optional deterministic answer templates for highly structured reads; host must explicitly permit bypassing its model. Compare grounding, UX and latency, avoid falsely representing template speech as model reasoning.

Open decisions before implementation:

| Question | Proposed resolution |
|---|---|
| CPU model, RAM, OS and driver? | Inspect actual machine; no assumption of AVX2, core count or available memory |
| Initial main voice model? | Start with controllable cascaded reference; benchmark Moshi or another native duplex adapter separately |
| Initial tools/data? | Synthetic calendar, weather, local notes and mock writes; then opt-in real data |
| Integration first? | Pipecat embedded adapter plus MCP gateway; LiveKit next |
| Use raw audio by default? | No; existing interim transcript preferred; raw input if needed |
| GPU predictor? | Off initially; enable only with measured advantage |
| Cache persistence? | Off for private data initially, opt-in and scoped |
| External write confirmation rules? | Host policy governs; bind required confirmations to exact immutable plan |
| Release name/license? | Working name SpecFlow Micro, proposed Apache-2.0; check naming and dependencies |
| Universal context injection? | Not possible without host/runtime support; MCP transparency is portable fallback |

## 17. Research references and reusable projects

### 17.1 Verified research leads (abstracts checked 2026-12-04)

These are references for implementation ideas, not proof of performance on this hardware. Read full methods and licenses before porting; some are preprints. No paper was independently reproduced for this specification.

| Paper | Relevant technique and reported result |
|---|---|
| [Hiding Tool Latency in On-Device Cascaded Voice Agent through Speculative Execution](https://arxiv.org/abs/2610.07641), Jung et al., 2026 | Predict tool requests from partial ASR, launch retrieval during speech; particularly close to lightweight predictor and context-injection concept. Reproduce the prefetch/injection/fallback ablation on our stack. |
| [Heartbeat Thinking](https://arxiv.org/abs/2610.26233), Zhang et al., Oct 2026 | Parallel periodic reasoning with shared completed evidence; FDBench v3 reports +16 percentage points tool coverage and 36.4% lower mean final-response latency. |
| [Decode Before You Hear: Speculative Listening](https://arxiv.org/abs/2611.06982), Bian et al., Nov 2026 | Draft output under hypothetical silence and verify on real audio; reported 2.6–2.8× speak-chunk and up to 23.4× tool-chunk decoding speedups. Not external API latency; requires model-runtime integration. [Code lead](https://github.com/petrichor20211/Speculative-Listening). |
| [SHANKS](https://aclanthology.org/2026.acl-long.404/), ACL 2026 | Simultaneous speech reception and reasoning; reports 56.9% of tool calls complete before user turn ends in evaluated scenario. [arXiv](https://arxiv.org/abs/2510.06917). |
| [Stream RAG](https://arxiv.org/abs/2510.02044), Arora et al., 2025 | Train speech-in/speech-out models to retrieve while user speaks and synthesize grounded replies; AudioCRAG evaluation lead. |
| [When Does Streaming Tool Use Help?](https://arxiv.org/abs/2606.20113), Galbraith, June 2026 | Tool-intent stabilization; reports 73.9% streamable fraction at a benchmark operating point. Useful for defining upper bounds and scheduler metrics. |
| [PASTE: Parallelizing Tool Execution and LLM Generation](https://arxiv.org/abs/2603.18897), Sui et al., 2026 | Predict recurring concrete calls; isolate speculative outputs and coordinate with GPU serving. Reports 43.5% average task completion reduction on non-voice agent workloads. |
| [PredGen](https://arxiv.org/abs/2506.15556), Li & Grover, 2025 | Input-time speculative response generation before speech ends; reports roughly 2× simulated latency reduction. [Code lead](https://github.com/jacklishufan/PredGen). |
| [CacheBlend](https://arxiv.org/abs/2405.16444), Yao et al., 2024/2025 | Selective KV recomputation for non-prefix context reuse. Useful only for compatible runtime/model; validate quality. |
| [RebaseKV](https://arxiv.org/abs/2611.35764), Qin et al., Nov 2026 | Optimistic cache alignment during same-model agent handoff with exact cache rebuilt concurrently. Experimental, not arbitrary cross-model KV sharing. |
| [HeadMem](https://arxiv.org/abs/2611.41395), Ma et al., Nov 2026 | Compact memory using retrieval heads and rereading selected evidence; exploratory future context-memory optimization. |

Additional leads raised in the design discussion: [Predictive Prefetching for RAG](https://proceedings.mlr.press/v306/zhang26eu.html), [SPORK](https://github.com/baihuajun24/spork), [Precog](https://github.com/jhammant/precog), [Speculative Tools](https://github.com/joelvarun/speculative-tools), [Voice-Light](https://github.com/BertilBraun/Voice-Light), [Moshi Tool Call](https://github.com/FloatinggOnion/moshi-tool-call), [Gander](https://github.com/Omni-Interaction-Gander/Omni-Interaction-Agent), [Ironclad speculative module](https://docs.rs/ironclad-agent/latest/ironclad_agent/speculative/index.html), and [Pipecat Nemotron VoiceChat DGX Spark](https://github.com/pipecat-ai/nemotron-voicechat-dgx-spark). Treat these as leads; their current repository state, licenses, exact feature claims and hardware results were not revalidated for this file. Inspect before adopting or reproducing them.

### 17.2 Infrastructure and official documentation

- [MCP specification](https://modelcontextprotocol.io/specification/) and [official Rust SDK](https://github.com/modelcontextprotocol/rust-sdk).
- [MCP 2026-07-28 tools](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/server/tools.mdx), [resources](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/server/resources.mdx), [transports](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/basic/transports/index.mdx), [changelog](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2026-07-28/changelog.mdx), and [2025-11-25 resources](https://github.com/modelcontextprotocol/modelcontextprotocol/blob/main/docs/specification/2025-11-25/server/resources.mdx). Protocol version matters; current draft is not necessarily implemented by deployed servers.
- [Pipecat](https://github.com/pipecat-ai/pipecat) — streaming frame and agent integration; inspect precise current hooks.
- [LiveKit Agents](https://github.com/livekit/agents), [turn-taking tuning](https://docs.livekit.io/agents/logic/turns/tuning/), [audio documentation](https://docs.livekit.io/agents/multimodality/audio/) and [Rust SDK](https://github.com/livekit/rust-sdks) — media subscriptions, preemptive generation and turn events.
- [Moshi](https://github.com/kyutai-labs/moshi) — duplex model and Rust implementation; verify quantization on target hardware.
- [Sherpa-ONNX](https://github.com/k2-fsa/sherpa-onnx) — streaming ASR / Zipformer; [FunctionGemma](https://ai.google.dev/gemma/docs/functiongemma) — optional specialized argument predictor.
- [fastText](https://github.com/facebookresearch/fastText) — simple efficient text-classification baseline; [Candle](https://github.com/huggingface/candle), [ONNX Runtime](https://onnxruntime.ai/), [llama.cpp](https://github.com/ggml-org/llama.cpp) — optional local inference.
- [SQLite](https://sqlite.org/), [Tantivy](https://github.com/quickwit-oss/tantivy), [Differential Dataflow](https://github.com/TimelyDataflow/differential-dataflow) — local indexing and incremental views.
- [LMCache](https://github.com/LMCache/LMCache), [vLLM-Omni](https://github.com/vllm-project/vllm-omni) — optional advanced inference infrastructure, not MVP dependencies.
- [Qwen Audio Agent](https://github.com/QwenAudio/qwen-audio-agent) and [Hugging Face Speech-to-Speech](https://github.com/huggingface/speech-to-speech) — earlier integration leads; verify availability and hardware support.
- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/) and [TensorRT for RTX](https://docs.nvidia.com/deeplearning/tensorrt-rtx/latest/) — optional GPU profiling and graph optimizations. Do not assume stream priority guarantees hard real-time preemption.

## 18. Release checklist

- [ ] Core repository and name/license reviewed; lockfile and dependency notices included.
- [ ] Actual RTX 3060 and CPU environment documented; reproducible baseline runs.
- [ ] Policy and cache security invariants tested, including revocation, stale evidence, schema changes and mixed users.
- [ ] MCP gateway interoperates with selected upstream and downstream versions; capability limitations documented.
- [ ] Audio tap drops speculative work rather than blocking main audio.
- [ ] Transparent and injection modes tested independently, with ordinary fallback and no fabricated tool calls.
- [ ] Read prefetch authorized and bounded; no unapproved bulk synchronization.
- [ ] Prepared writes cannot commit without required authorization; unknown outcomes reconciled safely.
- [ ] Benchmark report includes misses, p95/p99, grounding quality, GPU/CPU load, cost and negative results.
- [ ] Example adapter, sample configuration, mock server and quickstart documented.

**Success criterion:** demonstrate, on a consumer RTX 3060 system, that an existing agent can answer grounded questions faster by using information already available when the user stops speaking, without compromising tool correctness, privacy, write safety, audio reliability or compatibility. Publish the evidence before claiming any record-setting latency.

## 19. M10.1 Reliability & Safety Hardening

- **Write-intent suppression**: `before_response_snapshot` clears speculative read `expected_calls` whenever a high-confidence non-read-only candidate is active, preventing runner-up read tools from hijacking write turns via context injection or zero-LLM fast paths.
- **Ambiguity & multi-day fast-path guards**: `FastPathRegistry::evaluate` falls back whenever evidence has `ambiguous: true` or `FastPathRenderer::allows_turn_text` declines multi-day weather queries; `l0` routes unqualified ambiguous cities (`Portland`, `Springfield`, `Cambridge`) to `location.resolve`.
- **Adaptive overlap estimation**: `UtilityScheduler` maintains a bounded 32-sample rolling median of observed `last_final -> demand_call` overlap (`[50, 600] ms`, defaulting to `250 ms` below 3 samples).
- **Session-scoped `ingest` auth**: Sidecar clients forward the session's `auth_context` on every `ingest` RPC so scope/principal isolation is enforced from the earliest partial transcript.

### 13.13 M11 — Model-Agnostic Predictive Acceleration & Three-Layer Evaluation

M11 decouples SpecFlow's predictive engine performance from external LLM/ASR intelligence across three evaluation layers:

- **Layer A (Deterministic agent simulation)**: Scripted demand timing and ground-truth operations/arguments across known workspace tools and unseen AudioFC schemas, measuring timely hit rate, foreground wait, elimination, upstream amplification, and safety invariants.
- **Layer B (Recorded real-agent causal replay)**: Causal replay of recorded external agent event streams, scoring actual-agent prediction separately from ground-truth prediction without leaking future events.
- **Layer C (Live model integration)**: Compatibility, correctness preservation, and practical acceleration against live text/voice (`Qwen3.5-9B`) and native audio (`LFM3-Audio-2B`, `Gemma-4-E4B-IT`) runtimes.

Engine additions in `specflow-core` and `specflow-cli`:

- **Zero-alloc L0/L1 hot path**: `FastSchemaChecker` / `CompiledSchemaValidator` for flat-object schema validation (`jsonschema::Validator` fallback) and `FlatPostingTable` open-addressed posting lookups in `SchemaRetriever` / `CompiledL1::evaluate_into`.
- **Parallel argument hypotheses**: `PredictionConfig::parallel_arg_hypotheses` expands bounded temporal (`relative <-> ISO/omitted`), query/from, and unseen-schema enum alternatives within `transparent_beam` (`1..=32`).
- **Cost-aware multi-hop speculation**: `CostTier` (`Local=0.25`, `Standard=1.0`, `Expensive=4.0`), `SpeculationConfig::max_cost_units_per_turn`, generalized `DependentRead` fan-out (`max_fanout`, `hop < 3`), and read-only `write_prerequisites` prefetch.
- **Model-agnostic external hint channel**: `Event::ExternalCandidateHint` / sidecar `external_candidate_hint` RPC accepts structured candidate intents from external audio/text adapters while preserving zero speculative writes and `AuthContext` isolation.

### 13.14 M12 — Universal Predictive Execution Architecture

M12 generalizes SpecFlow into a multi-source, policy-profiled, schema-canonicalized predictive execution engine:

- **Deterministic reference clock & schema-aware canonicalization**: `EngineConfig::reference_date` / `specflow serve --reference-date` anchors `SystemClock::anchored` for deterministic replay without changing monotonic TTLs; `canonicalize_value_with_schema` strips optional JSON Schema defaults (preserving write payloads), normalizes `"todays"` -> `"today"`, and normalizes `calc.convert_units` integer quantities to floats.
- **Multi-source fusion & calibration**: `CandidateSource` (`RustMicro`, `ExternalHint`, `AssistantStream`, `DependentGraph`, `HistoryContext`) feeds a unified `submit_external_or_stream_candidate` path with `SourceCalibrator` EWMA precision tracking, noisy-OR deduplication, `TraceKind::SourceSignal`, write-hint `write_prerequisites` read-only prefetch (`0` speculative writes), and streaming `AssistantDelta` JSON tool-call extraction.
- **Unseen-schema slots, multi-turn history & dependent overlap**: `l1.rs` extracts prepositional-phrase arguments for unseen string slots (`near`, `location`, `destination`, `origin`, `query`), retains `SessionState::last_person` across turns, and `dispatch_read_plan_with_hop` seeds `overlap_ms = scheduler.estimated_overlap_ms()` so `is_final` dependent reads schedule cleanly.
- **Execution policy profiles**: `SpeculationPolicyProfile` (`Conservative`, `Balanced`, `Aggressive`, `Adaptive`) configures turn budgets, confidence floors, debounce, and hit-rate-driven adaptive scaling while preserving foreground concurrency headroom.

### 13.15 M13 — Execution Integrity, Prepared Selection & Online Discovery

- **Strict exact-wire canonicalization & `ToolEquivalencePolicy`**: By default, cache keys and speculative matches require exact canonical JSON argument equality (`canonicalize_value_with_policy`). Operators may opt into per-tool equivalence contracts (`omit_defaults`, `resolve_relative_dates`, `normalize_json_numbers`, `case_insensitive_fields`) on `read` tools only; equivalence contracts on `write` or `irreversible` tools fail config validation.
- **Prepared-operation selection & multi-hop evidence bundles**: `SpecflowEngine::prepared_snapshot` exposes ready/in-flight reads as compact IDs (`p1..pn`) with `parent_call` / `parent_id` dependency chains, `EvidenceBundleSummary`, `deterministic_read_ids`, and staged writes (`w1..wm`). `select_prepared` delivers verified read payloads directly (`SelectedOpOutcome::ReadResult`) while rejecting write commits (`WriteRequiresAuthorization`) unless explicitly authorized via `authorize_commit`.
- **Online read-only parameter-passing discovery**: `record_learned_param_edges` mines recurring `(parent_tool, collection_pointer, value_pointer, child_tool, argument)` edges (arrays of objects and top-level scalar strings/`i64`s) when both tools are `read && speculate && cache`, strictly isolated by `(tenant, principal, policy_epoch, catalog_version)`.
