# SpecFlow (Experimental Research Project)

SpecFlow is an educational, experimental, CPU-first predictive execution proxy and sidecar written in Rust for tool-using AI agents.

It sits between an agent host and upstream [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) tool servers. While a user is still speaking or typing, SpecFlow observes streaming transcript deltas and optional external hints, predicts policy-authorized read-only tool calls in microseconds on CPU, prefetches them into a scoped cache, and serves verified results transparently when the agent calls those tools. Write operations are never executed speculatively.

> **Status & Naming Notice:** This is an experimental single-user research codebase, not a production-ready product. Before publishing packages to public registries, consider renaming from `SpecFlow` (which collides with the legacy .NET `SpecFlow` trademark and existing PyPI/GitHub projects) to **`SpecProxy`** or **`AnteFlow`** (see [docs/RELEASE_CHECKLIST.md](docs/RELEASE_CHECKLIST.md)).

## Why Predictive Execution?

Voice and interactive tool-using agents typically pay a serial critical path after the user finishes speaking:

1. ASR finalization
2. LLM prompt prefill and tool-call generation
3. Remote tool HTTP/API wait
4. Second-round LLM prefill and spoken answer generation
5. TTS synthesis

When upstream tools take `100–400+ ms`, starting safe read-only tool calls *during* speech hides tool-waiting latency behind the user's utterance and the first LLM round. When verified pre-EOS results are injected directly into the agent's tool context, SpecFlow can also eliminate the redundant tool-calling LLM round on covered single-read turns while retaining ordinary tool fallback for partial or unpredicted requests.

## Architecture

```
Streaming Transcript / External Hints (optional)
                    │
                    ▼
        ┌───────────────────────┐
        │  SpecFlow Sidecar IPC │  (loopback Unix socket / TCP + bearer token)
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │  specflow-core (CPU)  │  L0+L1 MicroPredictor (~56 us p50)
        │  • PolicyEngine       │  Fail-closed read/write classification
        │  • ScopedCache        │  RFC 8785 canonical args + coalescing
        │  • ContextCompiler    │  Verified partial/complete evidence
        │  • WriteManager       │  Prepared writes (bound approval only)
        └───────────┬───────────┘
                    ▼
        ┌───────────────────────┐
        │   specflow-mcp Proxy  │  stdio or loopback Streamable HTTP
        └───────┬───────┬───────┘
                │       │
     Agent Host ┘       └► Upstream MCP Tool Servers
```

### Workspace Layout

- [`crates/specflow-core`](crates/specflow-core): Policy engine, RFC 8785 scoped cache with in-flight coalescing, EN/PT L0+L1 micro-predictor and BM25 schema retriever, utility scheduler, prompt-injection-hardened context compiler (supporting partial and complete verified evidence), and prepared-write state machine.
- [`crates/specflow-memory`](crates/specflow-memory): Single-writer SQLite + FTS5 (`WAL`, `0600`) local knowledge store and durable write-action ledger.
- [`crates/specflow-mcp`](crates/specflow-mcp): `rmcp`-based downstream MCP gateway (`stdio` and loopback `Streamable HTTP`), upstream MCP client, and deterministic `MockMcpServer`.
- [`crates/specflow-cli`](crates/specflow-cli): `specflow` binary (`serve`, `doctor`, `tools`, `inspect`, `train-l1`, `eval-predictor`, `bench`, `mock-server`).
- [`lab/`](lab/): Optional Python 3.12 (`uv`) voice assistant, Nemotron ASR adapter, optional Cloudflare Clef System 1 client, real-tool MCP sandbox, and reproducible benchmark runners.

## Quickstart (CPU-Only Rust Core)

Requires **Rust 1.89+** (`rustfmt`, `clippy`). No GPU, Python, voice models, or cloud accounts are needed to build, test, or run the core engine.

```sh
# 1. Verify formatting, lints, and workspace tests
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features

# 2. Build the release binary
cargo build --release -p specflow-cli

# 3. Run CPU self-check and CPU-only predictor microbenchmark
./target/release/specflow doctor --device cpu
./target/release/specflow eval-predictor --out-json /tmp/predictor-eval.json
```

### Connecting Existing MCP Tools

Configure a policy file ([`examples/tool-policy.toml`](examples/tool-policy.toml)) and runtime config ([`examples/specflow.toml`](examples/specflow.toml)), then start the loopback MCP proxy:

```sh
./target/release/specflow serve \
  --config examples/specflow.toml \
  --policy examples/tool-policy.toml \
  --mode transparent \
  --upstream-http http://127.0.0.1:9000/mcp \
  --mcp-transport streamable-http \
  --mcp-bind 127.0.0.1:8787 \
  --mcp-auth-token replace-with-local-token \
  --sidecar-tcp 127.0.0.1:8788 \
  --sidecar-token replace-with-sidecar-token \
  --scopes weather.read,calendar.read
```

To run the minimal Python MCP quickstart example (requires Python 3.12+ and [`uv`](https://docs.astral.sh/uv/)):

```sh
uv --directory lab sync
uv --directory lab run python ../examples/quickstart_mcp.py
```

## Optional Local Voice Assistant

The optional voice assistant in [`lab/src/specflow_lab/voice_assistant.py`](lab/src/specflow_lab/voice_assistant.py) connects a local OpenAI-compatible LLM (tested with LM Studio running `qwen/qwen3.5-9b`), streaming ASR (recommended: `nemo-speech` with `nemotron-3.5` CUDA; CPU fallback: Sherpa-ONNX Zipformer), CPU VITS TTS (`vits-piper-en_US-amy-low`), and real MCP tools (Open-Meteo, Wikipedia, GitHub, Hacker News, disposable SQLite/filesystem/git sandbox).

```sh
# 1. Load a local LLM in LM Studio with single-user full-GPU settings (RTX 3060 12 GB: ~8.8 GiB VRAM)
lms load qwen/qwen3.5-9b -c 8192 --parallel 1 --gpu max -y

# 2. Launch the browser WebSocket UI at http://127.0.0.1:8765 (default: transparent + Nemotron ASR)
./scripts/voice-assistant --ui browser

# Other modes
./scripts/voice-assistant --mode transparent                          # Terminal mic-to-speaker
./scripts/voice-assistant --mode transparent --inject-evidence        # Reuse verified pre-EOS reads
./scripts/voice-assistant --mode optimized                            # Parallel tools + exact cache (no SpecFlow)
./scripts/voice-assistant --mode transparent --asr zipformer          # CPU-only streaming ASR fallback
./scripts/voice-assistant --mode transparent --text-only              # Headless text mode
```

Use headphones during live microphone sessions to avoid speaker feedback.

## Optional Cloudflare Clef Integration

Cloudflare Workers AI decision models (`@cf/cloudflare/clef-flash`, `@cf/cloudflare/clef-omni`) are strictly optional and disabled by default. When enabled, Clef runs asynchronously during speech partials with revision fencing (obsolete decisions are discarded on transcript updates; late calls are cancelled non-blockingly at end-of-speech; Clef can never grant authorization or approve writes).

1. Copy [`.env.example`](.env.example) to `.env` (or `~/.config/specflow/cloudflare.env` with `chmod 600`) and fill in `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`.
2. Launch with `--system1 cloudflare-omni` (or `cloudflare-flash`):

```sh
./scripts/voice-assistant --mode transparent --inject-evidence --system1 cloudflare-omni
```

## Reproducible Benchmarks

```sh
# CPU-only predictor microbenchmark (0 VRAM)
./target/release/specflow eval-predictor --out-json benchmarks/reports/predictor-eval.json

# Deterministic execution-integrity audit (CPU-only)
uv --directory lab run python ../benchmarks/suite/verify_m13_2_integrity.py

# Live GPU utilization audit & 4-arm paired real-time voice benchmark (requires LM Studio + nemo-speech + cached WAVs)
uv --directory lab run python -m specflow_lab.voice_bench --gpu-audit
uv --directory lab run python -m specflow_lab.voice_bench --voice-bench --context-length 8192
```

## What the Experiments Demonstrated

All figures below are measured on `Intel i7-8700K` (12 threads), `31.2 GiB` RAM, and `NVIDIA RTX 3060 12 GB` (see [`PROGRESS.md`](PROGRESS.md) and [`benchmarks/reports/`](benchmarks/reports/)):

1. **Predictor Overhead (CPU-only, 0 VRAM):** `56.3–66.6 µs` p50 across held-out (`P=0.971, R=1.000, arg_acc=0.970, no_tool_fp=0.000`) and unseen tool schemas (`P=0.923, R=1.000, arg_acc=0.833`).
2. **Execution Integrity (131 frozen scenarios, 120 ms mock upstream):** `100.00%` semantic/operational equivalence and `0` speculative writes.
3. **Foreground Tool Waiting vs Complete Task Latency (24 live-LLM scenarios, 120 ms mock upstream, `qwen/qwen3.5-9b`):**
   - Foreground tool wait p50: **`122.60 ms → 1.04 ms`** (`117.9×`).
   - Complete task latency p50: **`2,760.49 ms → 2,576.70 ms`** (`1.07×`), because LLM prefill/generation dominates total wall time.
4. **Paired 4-Arm Real-Time Voice Benchmark (`15` recorded WAV clips, Nemotron-0.6B CUDA streaming ASR, `qwen/qwen3.5-9b` at `-c 8192 --parallel 1 --gpu max`, real MCP tools, streaming LLM + overlapped CPU VITS TTS):**

| Arm | Grounded Pass | First Audio p50 | Grounded Audio p50 | Complete Task p50 | Tool Wait p50 | LLM Rounds (Mean) | Rounds Eliminated | Upstream Calls (Amp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `optimized_ordinary` | 11/15 (73.3%) | 2,679.11 ms | 2,804.80 ms | 2,679.12 ms | 347.55 ms | 30 (2.00) | 0 | 15 (1.00×) |
| `specflow_transparent` | 11/15 (73.3%) | 2,540.09 ms | 2,571.66 ms | 2,540.10 ms | 102.79 ms | 30 (2.00) | 0 | 44 (2.93×) |
| `specflow_verified_evidence` | 11/15 (73.3%) | 2,423.61 ms | **2,491.96 ms** | 2,423.62 ms | 101.03 ms | 28 (1.87) | 4 | 41 (2.73×) |
| `specflow_clef_omni` | 11/15 (73.3%) | **2,293.14 ms** | 2,544.42 ms | **2,402.80 ms** | **95.44 ms** | **27 (1.80)** | **5** | 42 (2.80×) |

On covered single-read turns where verified pre-EOS evidence eliminated the tool-calling LLM round (e.g. `m14_01_weather_lisbon`), speech-end to first audio dropped from `2,804.8 ms` (`2` LLM rounds) to `1,236.5 ms` (`1` LLM round). On compound multi-tool turns (`m14_10_parallel_weather_cal`), partial verified evidence (`complete: false`) reused the ready weather read while still calling `calendar.list_events` cleanly (`3,100.9 ms` vs `4,418.9 ms`).

![Engine latency comparison](docs/figures/latency_comparison_engines.png)
![Coverage vs upstream cost Pareto frontier](docs/figures/pareto_coverage_vs_cost.png)

## Where Predictive Execution Does Not Help & Limitations

- **Cheap local tools (`≤ 5–15 ms`):** Sidecar IPC and prediction overhead (~`0.5–1 ms`) offsets or slightly exceeds tool-wait savings (`513.66 ms` vs `512.27 ms` p50 in 5 ms benchmarks).
- **Upstream read amplification:** Speculative prefetching issues `1.5×–2.9×` more upstream read calls than ordinary execution (`41–44` vs `15` in the 15-turn voice benchmark). Use `policy_profile = "balanced"` and `max_calls_per_turn = 2` to bound upstream load.
- **LLM + ASR + TTS remain the main latency floor:** Even with a `~60 µs` predictor and zero tool wait, local 9B LLM prefill/generation (`~42 tok/s`), Nemotron ASR finalization (`~221 ms`), and CPU VITS TTS (`~330–440 ms`) keep typical complete conversational turns around `1.2–2.6 s`.
- **Serial System 1 models hurt single-GPU E2E latency:** Running a local serial System 1 selector (`specflow.select_prepared`) cut tokens by `60.7%` but slowed complete-task E2E to `7,196.81 ms` (`0.38×`) on a single GPU due to serial inference/swap overhead.
- **Small benchmark cohorts & ASR entity errors:** The real-time voice suite has `15` clips; all 4 arms failed the same `4` clips due to ASR proper-noun/path recognition errors.
- **Single-user local security boundary:** Multi-tenant sharing over one `specflow serve` instance is intentionally blocked in code (`127.0.0.1`/`::1` loopback-only binding, single-principal scope ceiling, per-session scope attenuation). Run one isolated instance per user. See [SECURITY.md](SECURITY.md).

## Documentation

- [SPEC.md](SPEC.md) — system architecture and design specification.
- [PROGRESS.md](PROGRESS.md) — consolidated benchmark findings and verification history.
- [SECURITY.md](SECURITY.md) — threat model, invariants, and single-user deployment rules.
- [docs/TECHNICAL_REPORT.md](docs/TECHNICAL_REPORT.md) — independent verification report and claim audit.
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — dependency and baseline attributions.
- [LICENSE](LICENSE) — Apache-2.0.
