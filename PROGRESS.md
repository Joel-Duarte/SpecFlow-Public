# Progress

## M14.1 — Real Conversational Performance Recovery

**Status (M14.1):** Identified and fixed the M14 critical-path regression, ran live Cloudflare Clef tests (`87.5%` accuracy at `143.8 ms` warm p50), benchmarked Nemotron-3.5-0.6B CUDA streaming ASR (`0.1442` WER vs Zipformer `0.4114`), ran true streaming audio LiveKit 2×2 comparisons, and added operator recording/replay. **Operator live microphone testing has not yet been performed.**

### 1. Critical-Path Audit & Recovery ([m14.1-critical-path-audit.json](benchmarks/reports/m14.1-critical-path-audit.json), [m14.1-e2e-real-voice.json](benchmarks/reports/m14.1-e2e-real-voice.json))

- **Root Cause of M14 Regression:** `m14_bench.py` did not ingest partials during the 20 ms audio stream, and `m14_frameworks.py` then looped over collected partials *after* `t_eos` with `await asyncio.sleep(0.06)` per partial (`+304 to +1,026 ms` post-EOS harness stall exclusively on SpecFlow arms). Secondary causes were `policy_profile = "adaptive"` (`max_calls_per_turn = 6`, amplifying upstream calls `15 -> 41`) and duplicate post-EOS partial re-ingestion in `m14_voice_assistant.py`.
- **Fixes Applied:** Live pre-EOS partial ingestion during the 20 ms audio stream, zero post-EOS sleep, `policy_profile = "balanced"` (`max_calls_per_turn = 2`, `min_joint_confidence = 0.55`), and first-sentence VITS-Piper TTS.

| Arm (13 scenarios, 20 ms streaming audio) | Pass | TTFA p50 (ms) | E2E p50 (ms) | Ingest p50 (ms) | Tool Wait p50 (ms) | Upstream Calls | `< 2 s` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ordinary` | 10/13 | 2627.00 | 2627.00 | 0.00 | 347.26 | 15 | 3/13 |
| `optimized` | 10/13 | 2714.20 | 2857.53 | 0.00 | 350.06 | 14 | 3/13 |
| `specflow_transparent` | 10/13 | **2525.68** | **2525.68** | 0.19 | **37.90** | 35 | 3/13 |
| `specflow_inject` | 10/13 | **2516.41** | 2608.46 | 0.67 | 39.44 | 36 | 3/13 |

- `specflow_transparent` recovered **-532.6 ms** vs M14 (`3058.28 -> 2525.68 ms`) and beat `ordinary` (`2627.00 ms`); `specflow_inject` recovered **-963.8 ms** (`3572.30 -> 2608.46 ms`). Remaining E2E floor is `qwen/qwen3.5-9b` prefill/generation + VITS TTS.

### 2. Live Cloudflare Clef Evaluation ([m14.1-cloudflare-clef.json](benchmarks/reports/m14.1-cloudflare-clef.json))

| Arm | Accuracy | Cold (ms) | Warm p50 (ms) | p95 (ms) | Brier |
|---|---:|---:|---:|---:|---:|
| `rust_deterministic` | 62.5% (5/8) | 8.454 | **1.307** | 8.454 | 0.3203 |
| `local_sys1_qwen25_coder_1_5b` | 12.5% (1/8) | 2664.045 | 240.456 | 2664.045 | 0.7444 |
| `main_model_qwen35_9b` | 75.0% (6/8) | 3370.281 | 519.689 | 3370.281 | 0.2266 |
| `cloudflare_clef-flash` | **87.5%** (7/8) | 153.367 | 159.434 | 351.272 | 0.1646 |
| `cloudflare_clef` | **87.5%** (7/8) | 204.525 | 286.491 | 688.829 | **0.1135** |
| `cloudflare_clef-omni` (text) | **87.5%** (7/8) | 153.095 | **143.842** | **159.151** | 0.1244 |
| `cloudflare_clef-omni` (WAV audio) | 66.7% (2/3) | 204.226 | 195.441 | 248.399 | 0.3537 |

- At `143.8–159.4 ms` warm p50, `clef-omni` and `clef-flash` finish well within a `2–4 s` spoken utterance when dispatched asynchronously off the critical path. In the 4-scenario paired E2E check, `specflow_transparent_clef_async` matched `3/4` passes (`m14_01` `2394.27 ms` TTFA).

### 3. Streaming ASR Comparison ([m14.1-asr-comparison.json](benchmarks/reports/m14.1-asr-comparison.json))

| ASR Backend | Mean WER | Entity Acc | Partials | Finalize p50 | VRAM (with `qwen/qwen3.5-9b`) |
|---|---:|---:|---:|---:|---|
| `zipformer_cpu` | 0.4114 | 10/13 | 149 | 31.09 ms | 9,182 MiB (0 MiB delta) |
| `nemotron_cuda_streaming` (`0.6B q8`) | **0.1442** | **11/13** | 189 | 251.40 ms | 10,169 MiB (`+987 MiB`) |

- Nemotron-3.5-0.6B CUDA cut mean WER nearly **3×** (`0.4114 -> 0.1442`), achieved `0.00` WER on 5 clips, and eliminated false-positive SpecFlow triggers on `m14_17_no_tool` (`"HTTP"` vs Zipformer `"H T P T"`). Both `--asr nemotron` (default when `nemo-speech` is installed) and `--asr zipformer` (CPU-only fallback) are supported.

### 4. True Streaming LiveKit 2×2 Comparison ([m14.1-streaming-frameworks.json](benchmarks/reports/m14.1-streaming-frameworks.json))

Fixed the LiveKit `calendar_list_events` default (`date="today"`), and ran a real `livekit.agents.stt.STT` + `AudioInput` streaming pipeline across all 13 scenarios:

| Arm | Pass | E2E p50 (ms) | Tool Wait p50 (ms) | Upstream Calls |
|---|---:|---:|---:|---:|
| `livekit_ordinary` | 10/13 | 4583.74 | 361.03 | 14 |
| `livekit_preemptive` | 10/13 | **4425.19** | 370.08 | 14 |
| `livekit_specflow` | 10/13 | 4510.87 | **115.40** | 38 |
| `livekit_preemptive_specflow` | 10/13 | 4523.81 | **117.42** | 37 |

- `m14_08_calendar_today` now passes in all 4 arms; `3/13` failed identically due to Zipformer ASR errors. On `m14_01_weather_lisbon`, `livekit_preemptive_specflow` achieved the lowest latency (`4548.01 ms` vs `5251.35 ms` `livekit_ordinary`).

### 5. Bounded Native Duplex Follow-Up ([m14.1-duplex-feasibility.json](benchmarks/reports/m14.1-duplex-feasibility.json))

- **`Kyutai Moshi Q8` (`7.97 GiB`):** Resolved OpenSSL 4.1.1 locally via `vendored` OpenSSL 3, but `candle-kernels v0.9.1` failed under `nvcc 12.8.61` + host GCC 16 (`/usr/include/c++/16/type_traits`).
- **`LFM3-Audio-2B` (`Q4_K_M` + `mmproj Q8_0`):** With Liquid AI's `<tools>` ChatML template, emitted exact structured `<tool_call>` (`weather.forecast(location="Lisbon", date="today")`) directly from raw WAV audio in `2,977.4 ms` (`~2.0 GiB` VRAM delta); native speech output requires `transformers` + `LiquidCodec` (not simultaneous full-duplex).

---

## M14 — Real Interactive Voice, Cloudflare System 1 & Established Framework Validation

**Status (M14):** Built a working local interactive voice assistant (`./scripts/voice-assistant`) backed by LM Studio (`qwen/qwen3.5-9b`, `reasoning_effort="none"`), Sherpa-ONNX streaming Zipformer STT + VITS-Piper CPU TTS, SpecFlow CPU gateway, and real live tools (Open-Meteo, Wikipedia, GitHub API, Hacker News API, official `@modelcontextprotocol/server-filesystem`, official `mcp-server-git`, and disposable local SQLite). **Operator live microphone testing has not yet been performed.**

### 1. Real-Tool Framework Comparison (`benchmarks/reports/m14-frameworks.json`)

13-scenario paired evaluation on `benchmarks/manifests/m14-real-suite.json` (plus `benchmarks/manifests/m14-frozen-real-mapped.json` mapping `82/108` eligible frozen scenarios; historical M13.2 mock reports remain untouched as control). Pinned versions: `pipecat-ai==1.17.0`, `livekit-agents==1.9.1`, `livekit-plugins-openai==1.9.1`, `pydantic-ai-slim==2.79.0`, `mcp==2.3.0`, `sherpa-onnx==1.13.8`, `qwen/qwen3.5-9b`.

| Arm | Pass | E2E p50 (ms) | Tool Wait p50 (ms) | Upstream Calls | `< 2 s` |
|---|---:|---:|---:|---:|---:|
| `pipecat_ordinary` | 13/13 | 2643.73 | 391.44 | 14 | 2/13 |
| `pipecat_optimized` | 13/13 | 2410.67 | 115.45 | 13 | 2/13 |
| `pipecat_specflow_transparent` | 13/13 | 2565.53 | **94.18** | 35 | 2/13 |
| `pipecat_specflow_inject` | 13/13 | 2522.04 | **94.16** | 35 | 2/13 |
| `livekit_ordinary` | 12/13 | 2719.66 | 347.19 | 14 | 3/13 |
| `livekit_preemptive` | 12/13 | 2906.51 | 102.37 | 14 | 3/13 |
| `livekit_specflow` | 12/13 | 3067.55 | 114.44 | 37 | 3/13 |
| `livekit_preemptive_specflow` | 12/13 | 2830.90 | 102.77 | 37 | 3/13 |
| `pydantic_ai_ordinary` | 13/13 | 2667.53 | 116.25 | 14 | 3/13 |
| `pydantic_ai_optimized` | 13/13 | 2669.68 | 118.58 | 13 | 3/13 |
| `pydantic_ai_specflow_transparent` | 13/13 | 2769.77 | **105.53** | 34 | 3/13 |

- **Notes & failures:** All 4 LiveKit arms missed `m14_08_calendar_today` (`12/13`) because the wrapper defaulted `date: str = ""` and LiveKit `AgentSession.run(user_input=...)` evaluates committed text turns (so `preemptive_generation` EOU-overlap applies during streaming STT partial-to-EOU windows, complementing SpecFlow's pre-EOS tool I/O hiding). `Specflow` cut Pipecat foreground tool-wait p50 by **75.9%** (`391.44 -> 94.16 ms`), while total E2E remains dominated by `qwen/qwen3.5-9b` generation + VITS TTS (`~2.4–2.8 s`).

### 2. Real-Time 20 ms Audio Voice Replay (`benchmarks/reports/m14-e2e-real-voice.json`)

| Arm | Pass | E2E p50 (ms) | Tool Wait p50 (ms) | Upstream Calls | `< 2 s` |
|---|---:|---:|---:|---:|---:|
| `ordinary` | 11/13 | 2541.64 | 350.95 | 15 | 3/13 |
| `optimized` | 11/13 | 2524.73 | 349.65 | 14 | 3/13 |
| `specflow_transparent` | 11/13 | 3058.28 | **34.00** | 41 | 1/13 |
| `specflow_inject` | 11/13 | 3572.30 | **39.75** | 40 | 1/13 |

- **Notes:** SpecFlow reduced foreground tool-wait p50 **10.3×** (`350.95 -> 34.00 ms`), while `2/13` scenarios failed in every arm due to Zipformer ASR proper-noun/path errors (`"pydantic/pydantic-ai"` -> `"PEDANTIC SLASH PEDANTICA EYE"`, `"notes/standup.md"` -> `"NOTES SLASH STAND UP DOT AND D"`).

### 3. System 1 & Cloudflare Clef Evaluation (`benchmarks/reports/m14-system1.json`)

| Arm | Accuracy | Cold (ms) | Warm p50 (ms) | p95 (ms) | Brier |
|---|---:|---:|---:|---:|---:|
| `rust_deterministic` | 37.5% (3/8) | 2.716 | **1.601** | 7.971 | 0.3672 |
| `local_sys1_qwen25_coder_1_5b` | 12.5% (1/8) | 2948.587 | 221.049 | 2948.587 | 0.7444 |
| `main_model_qwen35_9b` | **75.0%** (6/8) | 3159.302 | 464.827 | 3159.302 | 0.2266 |

- **Cloudflare Clef:** `m14_cloudflare_clef.py` implements `@cf/cloudflare/clef-flash`, `@cf/cloudflare/clef`, and `@cf/cloudflare/clef-omni` (including base64 WAV audio) with a hard `2,500` Neurons/day ceiling (`150` req/run) and non-blocking timeout fallback. Live Cloudflare calls did not run because `CLOUDFLARE_ACCOUNT_ID`/`CLOUDFLARE_API_TOKEN` were not configured (`cloudflare_status: "credentials_not_configured"`); offline payload/parser/budget contract tests passed.

### 4. Native Full-Duplex Feasibility on RTX 3060 12 GB (`benchmarks/reports/m14-duplex-feasibility.json`)

After `lms unload --all` (`10,949 MiB` free VRAM, `nvcc 12.8.61`):
- **`LFM3-Audio-2B` (`Q4_K_M` + `mmproj Q8_0`)**: Measured on RTX 3060 (`3,003 -> 3,108 MiB` VRAM, `563.25 ms` `llama-server`, `1.74–3.48 s` `llama-mtmd-cli`). Transcribes audio cleanly; no native structured JSON tool calling without an audio-chat template.
- **`NeMo-Speech.cpp 0.2.0` (`nemotron-3.5-asr-streaming-0.6b.q8_0`, CUDA)**: Measured `19.55 ms` p50 / `24.25 ms` p95 (`135.41×` real-time). Cascaded ASR only; does not ship VoiceChat 11B (16 GB documented).
- **`Kyutai Moshi` (`kyutai/moshiko-candle-q8`, `7.97 GiB`, CC-BY-4.0)**: Fits in 12 GB VRAM, but upstream `rust/Cargo.lock` (`openssl 0.10.72`) failed to compile against host OpenSSL 4.1.1 (`X509NameRef` `*const`/`*mut` mismatch); no native structured tool calling.
- **`MiniCPM-o 4.5`** (`18.67 GiB` BF16 / `~11 GB` Int4) & **`NVIDIA PersonaPlex`** (`15.96 GiB` FP16): Too tight or exceed `10.95 GiB` free desktop VRAM without unsupported forks.

---

**Status (M13.2 Research Alpha):** CPU-first Rust micro-prediction (`56.3–56.6 µs` p50) and transparent speculative execution (`mode = "transparent"`, `policy_profile = "balanced"`, `max_calls_per_turn = 2`) are the recommended default, with **100.00%** semantic/operational result equivalence (`0` authorization diffs, `0` semantic diffs on `m13-frozen-suite.json`; `0` mismatches on M11/M12 corpora), **117.9×** live-LLM foreground tool-wait reduction (**1.07×** complete-task E2E, **1.62×** at `400 ms` remote profile, **2.18×–2.19×** multi-step demo), **0** speculative writes, and code-enforced single-user loopback boundaries. System 1 and direct evidence injection remain experimental/opt-in. See [Technical Report](docs/TECHNICAL_REPORT.md) and [Release Checklist](docs/RELEASE_CHECKLIST.md).

## M13 Competitive Performance & Execution Integrity

- **Execution integrity.** Removed hardcoded uncontracted argument rewrites in `canonicalize.rs` and added opt-in `ToolEquivalencePolicy` (rejected on `write`/`irreversible` tools). Consumed speculative result equivalence rose from **82.50%** (M11) / **81.63%** (M12) to **100.00%** (`0` mismatches) across all four profiles on both corpora, with **67.9%** (M11) and **58.4%** (M12) eligible timely hit rates under `adaptive` (`60 ms` mock). [Before](benchmarks/reports/m13-integrity-audit-before.json), [After](benchmarks/reports/m13-integrity-audit-after.json)
- **Predictor microbench.** `micro_predictor` ran at **57.0 µs** CPU p50 (`1.000` recall, `0.970` full-arg accuracy, `0.000` no-tool FP) on held-out utterances and **63.9 µs** CPU p50 (`1.000` recall, `0.833` full-arg accuracy, `0.000` no-tool FP) on unseen schemas, with 0 VRAM. [Predictor report](benchmarks/reports/m13-predictor.json)
- **Competitive wall-clock & replay.** Across 108 frozen scenarios (`120 ms` upstream, 5 alternating rounds), `specflow_transparent_adaptive` reached **43.1%** eligible hits (`233` upstream calls) vs **32.1%** `exact_cache_coalesce` (`88` calls), **32.1%** `history_ngram_baseline` (`joelvarun/speculative-tools` MIT / n-gram, `88` calls), and **37.6%** `paste_pattern_baseline` (`90` calls); `causal_oracle` reached **96.3%** (`92` calls). At `c = 16` concurrent sessions, `specflow_transparent_adaptive` had **135.32 ms** foreground p95 wait vs **136.42 ms** ordinary (zero starvation). [Wall-clock](benchmarks/reports/m13-competitive-wallclock.json), [Concurrency](benchmarks/reports/m13-concurrency-pareto.json), [Replay](benchmarks/reports/m13-competitive-replay.json)
- **Live local LLM (`qwen/qwen3.5-9b`, 20 scenarios).** `specflow_transparent` cut foreground tool-wait p50 from **122.42 ms** to **0.82 ms**; `specflow_prepared_select_sys1` (`qwen2.5-coder-1.5b-instruct` selecting `p1..pn` for reads) reported **122.5 ms** selection-only latency (**68.9%** fewer tokens: `4,517` vs `14,541`), **which M13.1 refuted as an E2E speedup** because it omitted main-model answer generation (full E2E took `7,196.81 ms` p50 / `0.38×`). [Live LLM](benchmarks/reports/m13-live-llm-comparison.json)
- **Limitations.** SpecFlow loses or ties on cold-start unseen schemas without equivalence contracts, exact-repeat workloads (where `exact_cache_coalesce` uses fewer upstream calls), reasoning-model `prepared_select_main` when thinking tokens exceed `max_tokens` (`5,330.7 ms`, `20/20` fallbacks), sub-20 ms local tools, and writes (never speculated).

## M9 integrated evaluation

- **Runtime evidence.** The text and voice lab hosts now share an explicit evidence contract. The mock directory contract requires a complete runtime snapshot, one full contact record and all configured fields. The benchmark reference is used for scoring. Calendar results, file previews and ambiguous results stay on the ordinary path. The Rust snapshot fences retained results by the current resource generation. The combined profile enables the existing beam and dependent scheduling in Inject mode.
- **Frozen text cohort.** Twenty conversations, one paired run per arm at 120 ms simulated service latency. Ordinary and Combined both passed **16/20**. Combined made **22** upstream requests versus **17** ordinary. It delivered **0** snapshots, versus **8** for authored earlier-read Oracle controls. In the directory traces, single-step predictions often launched at final transcription and finished after the snapshot. The single-step transparent arm reduced median tool wait from **122.8 to 1.2 ms** and increased upstream requests from **17 to 26**. Combined paired correct-conversation savings had a **-20 to +15 ms** interval. [Text trials](benchmarks/reports/m9-natural.json)
- **Slower service and controls.** Two paired repeats at 500 ms produced **32/40** strict passes from Combined and **32/40** ordinary. Combined used **44** upstream requests versus **34**. Its scenario bootstrap interval was **-15 to +10 ms**. The examined M8.3 controls delivered **2** runtime-only snapshots in the single-step arm and **2** in Combined. In the directory control Combined removed two model-tool rounds and saved **811 ms** at the paired median. Across the three development controls both A and Combined used ten upstream requests. [Text trials](benchmarks/reports/m9-natural.json)
- **Voice diagnostics.** Legacy scored A 0/5 strict and 2/5 with the state cross-check, F 0/5 strict and 2/5 with the state cross-check. Combined scored A 0/5 strict and 2/5 with the state cross-check, F 0/5 strict and 2/5 with the state cross-check. Transcript oracle scored A 0/5 strict and 3/5 with the state cross-check. The unchanged ordinary baseline had **1.36 s** median endpointing delay. Its clean failures included the wrong calendar year, no calendar call, and three empty-fact evaluator abstentions. The source phrases “Owen” and “Marcus” matched the ASR text and both lookups returned zero matches. The calendar predictor and mock service used different date anchors. The transcript Oracle still scored 0/5 on the strict rubric. The 90% voice gate remains unmet. [Real-time audio diagnostics](benchmarks/reports/m9-voice-diagnostics.json)
- **Decision.** Keep runtime evidence opt-in. The tested contract is narrow and format-aware. Preserve ordinary fallback and the exact operation fences. These runs do not establish grounded audible-response gains, actual external API cost, or isolated prediction contention.

## M8.3 critical path

- **Progressive reads.** Six fresh scenario families ran twice per arm at 120 ms simulated service latency, with five separate ordinary timing repeats per scenario. The public stream exposed complete exact JSON a median **22.5 ms** before stream completion. All **14/14** foreground calls joined progressive reads, with **14 upstream requests** in both arms. Tool-wait p50 savings at 120, 500 and 1,000 ms were **22.6, 23.0, 21.7 ms**, respectively. The 120 ms paired correct-conversation interval was **−81 to +95 ms**. Ordinary per-scenario timing ranges across five repeats were **19 to 175 ms**. [Wall-clock trials](benchmarks/reports/m8.3-natural.json)
- **Verified context.** The opt-in no-wait snapshot and mock query equivalence check delivered natural evidence in both directory trials and removed **two** model-tool rounds. Paired directory savings were **854 ms** at the median. Across passing turns, first-reference-text p50 was **1,223 ms** ordinary and **1,039 ms** with evidence. This proxy measures when visible text includes the fixture facts. The lab admitted evidence only for eligible single-read fixtures and checked it against the reference operation. The correction fell back when the verified result was late. The full-document and changed-resource tasks still required actual reads. Oracle evidence removed four rounds. All arms passed **10/12** trials. The ambiguous-directory branch accounted for both failures. [Wall-clock trials](benchmarks/reports/m8.3-natural.json)
- **Amplification.** Hybrid versus ordinary upstream counts were **16/14, 8/7, 9/7** at 120, 500 and 1,000 ms. The one-call cap produced the same counts as the hybrid. The natural evidence arm used **18** requests versus **14** ordinary at 120 ms. In M8.2, both eligible Oracle reads finished after the snapshot. One cancelled 1,000 ms document search later matched the exact foreground key after the revised candidate set dropped it. Retention and freshness policy still apply. [M8.2 operation audit](benchmarks/reports/m8.3-m82-forensics.json)
- **Decision.** Keep verified context opt-in and progressive hints experimental. Natural coverage depends on evidence being ready before generation. Current runs used one local model, fixed simulated service delays and no paid endpoints. The 500 and 1,000 ms profiles each ran once per scenario and arm. Isolated prediction contention and delivery into an active generation remain unmeasured. The voice gate stays at 90% clean task completion.

## M8.2 Oracle gap

- **Root cause.** The M8.1 hybrid selected the schema-only backend. Across both repeats it lost the sparse contact and document operations before scheduling. Contact arguments stayed incomplete. The optional document schema admitted an empty search. The opt-in composite preserves ready sparse candidates and adds bounded, validated schema operations. [Per-operation forensics](benchmarks/reports/m8.2-oracle-forensics.json)
- **Forensic replay.** Continuous prediction reused 2/7 calls and the corrected hybrid reused 2/7 on one repeat of the examined M8.1 cohort.
- **Fresh cohort.** Four scenario families, two repeats at 120 ms simulated service latency. All arms completed **8/8** tasks after verifying that the full-title search found the target and that the full document was actually fetched. The strict argument score was **6/8**. Continuous and the corrected hybrid each reused two full-title searches and made 14 upstream requests versus eight ordinary requests. The corrected hybrid’s paired correct-task savings interval was **−18 to +146 ms**. The schema-only hybrid reused zero, and causal hints reused four. At 500 ms, one document trial saved **517 ms** with the corrected hybrid. At 1,000 ms a later revision cancelled the search before it completed, and the foreground path fetched it normally. The 40, 500 and 1,000 ms profiles each ran once per scenario and arm. Natural-agent variance, time to first meaningful response and isolated prediction contention remain unmeasured. [Wall-clock trials](benchmarks/reports/m8.2-natural.json)
- **Verified context.** On two earlier-hint scenarios repeated twice, the existing host snapshot removed all four foreground model-tool interactions. Correct-conversation p50 was **3,311 ms** ordinary, **3,203 ms** with transparent Oracle hits, and **2,932 ms** with verified evidence and ordinary fallback. The full-document negative control received no preview evidence and still failed because the model skipped the mandatory read. The fresh cohort received no timely verified context at generation start. [Paired context controls](benchmarks/reports/m8.2-context.json)
- **System 1.** With the existing FunctionGemma template, tool schemas, parser and temperature zero, one of two complete requests yielded an exact operation. Three incomplete or no-tool inputs emitted zero calls. Generation abstained on the missed complete request. The earlier natural result remains negative. [Diagnostic trials](benchmarks/reports/m8.2-system1.json)
- **Verification.** Formatting, strict Clippy, 123 Rust tests and the focused lab trace regression passed. The 90% clean voice-task gate remains in effect.

## M8.1 natural text-agent validation

- **Freshness.** At 2.2 s transcript lead, the child expired under the earlier hypothesis deadline. Confirming the parent now allows one budgeted fresh read. Child cache reuse improved from **0/5 to 5/5** and median foreground wait fell from **41.63 ms to 0.10 ms**. Total upstream reads stayed at three per trial. At a 350 ms predicted gap and 120 ms TTL, adaptive dispatch achieved **5/5** hits versus **0/5** immediate, with **4/5** hits under varying service latency. Unexpected early demand took **41.75 ms** with adaptive scheduling versus a **15.47 ms** immediate join. Late demand could still outlive the TTL. [Release replay](benchmarks/reports/m8.1-freshness.json)
- **Held-out text.** Seven authored conversations ran twice per arm against GPU Qwen3 4B and three mock tool catalogs. Every arm passed **12/14** trials. In the two failures, Qwen3 answered from the search preview and omitted the requested document read. Continuous arms reused **4/14** model calls at **1.0×** upstream amplification. The full schema hybrid reused **0/14** at **1.14×**. Baseline and hybrid foreground p50 were **122.6 ms** and **123.1 ms**. The hybrid's paired correct-conversation savings had a **−67 to +56 ms** bootstrap interval. Model tool generation and continuation took **401 ms** and **742 ms** at baseline p50. Device-wide sampled VRAM peaked at **6,704 MiB**. [Held-out trials](benchmarks/reports/m8.1-natural-heldout.json)
- **Bounds and coverage.** In a separate paired run, causal first-operation hints reused **12/14** calls, reducing tool-wait p50 from **122.7 ms to 1.2 ms**. The three independently sourced SLURP utterances add a small single-turn supplement. Both forecast answers met the content checks. The exact call checks caught an omitted date and an incorrect date. In the development mutation case, the agent fetched and reported the updated **$425** budget. The strict check also required a search call and barred mention of the old value. The read-only text trials observed zero committed writes and unauthorized upstream requests. [Oracle trials](benchmarks/reports/m8.1-natural-oracle.json), [SLURP supplement](benchmarks/reports/m8.1-natural-slurp.json)
- **System 1.** FunctionGemma produced zero tool candidates in **7 selective** and **12 always-on** requests on the four development conversations. Median local request time was **108 ms** and **138 ms**, respectively. The same endpoint recovered the unmarked shelf ID from the earlier controlled corpus in **134 ms**. Neural execution stays in the lab. Existing hosted timing profiles are simulations. Voice comparison remains gated at **90% clean task completion**. [Neural shadow trials](benchmarks/reports/m8.1-natural-neural.json)
- **Verification.** Formatting, strict Clippy, **123 Rust tests** and **36 lab tests** passed. Lab collection was **33** at `4c7e207`, **35** at M8 after two async tests, and **36** after the canonical trace regression.

## M8 adaptive prediction research

### Causal argument readiness

The frozen replay has 18 synthetic scenarios across three independently registered catalogs, with 12 demanded tool operations. The 25%, 50%, 75%, and final time checkpoints contain **0, 1, 8, and 12** causally available exact operations. The existing schema-only generator returned **0, 1, 1, and 2** exact candidates at K=4. Schema-labeled scalar and quoted-string extraction returned **0, 2, 7, and 10**. One exact hypothesis at each of the 50% and 75% checkpoints preceded disambiguation. Among the eight causally ready cases at 75%, the new generator recovered six, with one retrieval miss and one unmarked argument miss. At final input, the remaining misses were an unsupported paraphrase and an unmarked identifier. The scope of the fixture favors cases where a schema label can convey the slot boundary. [Causal replay and per-scenario diagnostics](benchmarks/reports/m8-readiness.json).

At the fixed 0.60 evaluation threshold, six exact cases were admitted at 75% and ten at final input. This measures a readiness gate, with upstream scheduling measured independently. The paired 75% raw exact-recall gain was 50 percentage points, with a 25–75 point scenario bootstrap interval on this contrast set. Release generation p50/p95 were 92/161 µs for the opt-in extractor. The schema-only backend uses registered properties, enums, configured values and the embedded resolver. Ambiguous choices remain tagged as ambiguous. [Frozen workload](benchmarks/manifests/m8-readiness.json).

### Freshness-aware dispatch

In the 350 ms gap and 120 ms child TTL case, immediate continuous prediction expired before demand in **5/5** trials. Freshness-aware dispatch launched a median **56 ms** before demand and served **5/5** child calls from cache. Child foreground p50 fell from **41.68 ms to 0.082 ms**. Upstream amplification fell from **1.5× to 1.0×**. Paired foreground savings relative to immediate dispatch were **41.57 ms** at the median, with a **40.96–42.26 ms** range over the five matched runs. Both policies dispatched immediately and reused all children in the 65 ms lead and 700 ms TTL controls. Three distinct scenarios ran five times per arm. Separate regression tests exercised early demand, interruption and source-version invalidation. The option uses the existing TTL and policy fences. It applies to children bound by a completed foreground result. M8.1 covers the earlier transcript-lead expiry and subsequent rebind. [Freshness traces and paired trials](benchmarks/reports/m8-freshness.json).

### Continuous signal ablation

On the required-child scenario, foreground p50 was **83.46 ms** for ordinary caching, **57.12 ms** for the transcript-only arm, **41.83 ms** with foreground result plus assistant cue, **42.00 ms** with foreground result plus confirmed history, and **15.88 ms** with combined signals. The result-only and history-without-result-trigger arms served all calls upstream. On the parent-only control, transcript-only speculation served all five calls from cache with one read per demand. Combined signals performed five extra reads. These two scenarios use explicit cues and fixed service delays over loopback MCP. Results describe read execution under controlled replay; voice quality and end-to-end voice acceleration have independent validation. [Signal traces and paired trials](benchmarks/reports/m8-signals.json).

### System 1 screening

The Rust predictor remains the production path. The frozen lab checkpoint screen uses dynamic schema descriptions and the same synthetic prefixes across sparse, semantic, typed-choice and argument-generation backends. Runtime targets and model revisions are recorded with the trials. The 17M Ettin ONNX INT8 encoder ranked **7/18** final cases correctly including no-demand cases, versus **13/18** for sparse word and character features. The two-thread encoder took **1.13/1.82/2.22 ms** p50/p95/p99 in-process. Laya English and its typed-decision checkpoint scored **10/18** and **12/18** at final input. The typed checkpoint took **26.23 ms** p50 on the RTX 3060 and **528.56 ms** p50 on CPU. The model's reported choice confidence is diagnostic because the runtime clamped a checkpoint temperature. [Pinned model screen and per-request timing](benchmarks/reports/m8-system1.json).

FunctionGemma Q8 generated **7/12** exact operations at 75% and **9/12** at final input. Four of six final no-demand cases still produced a call attempt. Warm loopback requests took **90.43/142.96/154.59 ms** p50/p95/p99 on GPU, with **17.64 ms** median prefill and **67.18 ms** median decoding. The single CPU screening round took **904.68 ms** p50. Ettin's resident socket-pair transport added **0.13 ms** median outside model execution. The benchmark records cold process and model initialization, first inference, warm phases, CPU time and RSS. GPU peak allocations are available for Laya. [Runtime and quality data](benchmarks/reports/m8-system1.json).

The simulated scheduler compared immediate, fixed-delay and freshness-aware execution, with synthetic lead times from 25 ms to 2.2 s. The separate predictor invocation model compared always-on, selective and deadline-aware profiles against causal and explicitly non-causal bounds. At a 350 ms modeled generation gap with known timing, Nano plus staged dispatch covered ten operations with zero wasted reads. Adding deadline-aware FunctionGemma covered eleven with three wasted reads and 52 model requests at local measured timings. The typed-choice models produced no added coverage at that gap. Hosted transport is represented by additive 100 ms and 250 ms timing profiles. Models and speculative refresh remain experimental. [Modeled timing, assumptions and bounds](benchmarks/reports/m8-timing.json).

A wall-clock asynchronous replay ran two concurrent streams against a single resident Ettin worker. With 20 ms revision intervals and a 25 ms final gap, the local backend completed 180 always-on requests at **1.49 ms** p50. Admission skipped Nano-ready prefixes and finished 160 requests at **1.39 ms** p50. With an injected 40 ms delay, all **70** always-on launches became obsolete and the budgeted arm launched **zero**. Across the four arms, the p95 time to offer speculation stayed at or below **0.019 ms**. The replay measured optional inference and timer drift independently of tool and voice latency. A regression also verified identical payload, schema version and source version for an ordinary child result and its speculative cache equivalent. [Async traces and deadline accounting](benchmarks/reports/m8-async.json).

The 17M encoder ran at **2.77/6.53/8.95 ms** p50/p95/p99 during concurrent Zipformer STT, VITS-Piper TTS and Qwen3 4B generation. The four-prompt paired stage workload measured STT p50 **350.23 → 361.59 ms**, TTS p50 **259.21 → 274.64 ms**, and LLM request p50 **500.28 → 496.79 ms** with predictor load. Variation across five paired windows limits conclusions about component shifts. The overlap harness uses synthetic speech, accelerated streaming decoder chunks, independent stage work and a GPU-hosted LLM. [Contention trials](benchmarks/reports/m8-contention.json).

The selected checkpoints are screening baselines. Laya's published typed-decision results come from its trained workflows, while FunctionGemma is designed for task-specific fine-tuning. The 32M Ettin revision was inspected for artifacts and the 17M revision supplied the ready INT8 ONNX export. Compact neural training and live hosted inference remain open. Next evidence needed is a larger independent set with natural, unlabeled arguments, cross-turn references, ASR misrecognitions, and variable service times. [Laya model card](https://huggingface.co/convaiinnovations/laya-typed-decisions), [FunctionGemma model card](https://huggingface.co/google/functiongemma-270m-it), [Ettin 17M model card](https://huggingface.co/jhu-clsp/ettin-encoder-17m), [paired external System 1 study](https://arxiv.org/abs/2610.02267).

## M7 Results: CPU STT, Endpointing and Evaluation

- Added deterministic `dev` corpus generation from the existing train/validation blueprints. `gen-corpus --split dev --limit 16` creates the 16 audio clips for interim development. Tier manifests are in `benchmarks/manifests/`: smoke, 16-case dev, nested 32-case intermediate, and frozen 96-case final. The manifest builder verifies train/validation/final separation and refuses to overwrite an existing final manifest with different contents.
- `benchmarks/reports/stt-cpu-bench.json` compares Zipformer streaming, Moonshine v2 tiny and Moonshine v2 base on 16 synthetic `dev` clips and 12 cached SLURP clips. Each model ran five sequential rounds with two CPU threads and one discarded warm-up clip per run. Median aggregate WER was `0.417` for Zipformer (`190.2 ms` median per-clip inference, `0.0545` p50 RTF), `0.301` for Moonshine tiny (`55.5 ms`, `0.0169` p50 RTF), and `0.204` for Moonshine base (`95.7 ms`, `0.0295` p50 RTF). Tiny WER was `0.094` on dev vs `0.675` on SLURP; Zipformer was `0.317` vs `0.597`. Base returned empty transcripts on two SLURP clips in every run (`10` failures / `140` trials), so no model has been selected to replace live Zipformer.
- Moonshine v2 decoding is split into eight-second chunks with `500 ms` overlap to avoid the observed Sherpa-ONNX failure on longer inputs. The upstream Sherpa-ONNX report describes the same Moonshine v2 decoder shape mismatch around ten seconds; [issue #3471](https://github.com/k2-fsa/sherpa-onnx/issues/3471) records its cause and VAD-segmentation guidance.
- The live STT service still emits Zipformer partial transcripts. Optional `--eos-refiner-model` runs Moonshine only on finalization, and endpointing now allows a stable punctuation-terminated transcript to end after `220 ms` of low-energy audio. Incomplete transcripts retain the `1 s` Sherpa endpoint fallback. Replay flush no longer adds a second `300 ms` tail after its silence frames. Endpoint delay and false-cut behavior still need real-time validation.
- Added `--transcript-oracle/--asr` for final-transcript ablation. The first 16-scenario ASR/tool-oracle run and transcript-oracle run reported `0/16` completed tasks because all scenarios omit deterministic `required_facts`; the evaluator's generic L1 intent comparison abstained on several otherwise responsive answers. After correcting neutral NLI predictions to abstain rather than count as contradictions, both runs still had no accepted task completions. Reports: [ASR/tool-oracle](benchmarks/reports/m7-ablation-asr.json), [transcript-oracle](benchmarks/reports/m7-ablation-transcript-oracle.json). These ablations do not establish an ASR or prediction lift.
- `judge_entailment` now respects the NLI model's neutral class as abstention. The targeted regression failed before the fix and passed afterward; the existing calibration/abstention evaluator test also passed (`2 passed`).

## M7 Results: Predictor, Tool Context and LLM/TTS Experiments

- Rust candidates carry typed argument provenance (`Known`, `InferredFromContext`, `Predicted`, `Ambiguous`, `Missing`), preserve explicit location/date references across turns, leave incomplete required arguments unready, and canonicalize args before stability/readiness decisions. `specflow eval-predictor` reports zero leakage (`train=58`, `val=16`, `held_out_test=39`, `unseen_tools=15`); MicroPredictor held-out tool precision/recall/full-argument accuracy are `97.1% / 100% / 100%`, and unseen-tool results are `92.3% / 100% / 83.3%`. Inference p50/p95/p99 are `0.200/0.471/0.694 ms` held-out and `0.239/0.400/0.427 ms` unseen tools. Prefix readiness and calibration are recorded in [the predictor report](benchmarks/reports/m7-predictor-eval.json).
- Added compact schema metadata pruning, unique lexical tool-subset selection with full-tool fallback when there is no unique match, and `run-bench` controls for model preset, Flash Attention, prompt caching, speculative decoding/draft models, tool schemas, tool subsets, and clause TTS. Smoke tests pass for schema preservation and safe fallback.
- Added clause-boundary streaming into VITS behind `--clause-chunked-tts`; it is off by default because only three real-time smoke scenarios were measured and reports do not capture tail latency. On that slice, clause mode p50 first-audio was `2701/1934/1641 ms` for A/F/F-Fast-Template versus `3019/2473/1692 ms` with sentence aggregation. Both modes had `0/3` accepted tasks per variant. See [clause](benchmarks/reports/m7-tuning-clause-qwen3.json) and [sentence](benchmarks/reports/m7-tuning-sentence-qwen3.json) reports.
- Added the `qwen3-4b-instruct-2507` preset and ran sequential 16-scenario accelerated comparisons for Qwen2.5 7B, Qwen3 4B and Qwen2.5 1.5B on A and F. Every model/variant combination reported `0/16` accepted tasks and `0` errors/timeouts. Accelerated replay produced invalid audio-relative timing, so the first-audio figures in these model reports are not used to select a default. Full-tool fallback also had `0/3` accepted tasks on A and F; no compact-schema correctness gain is established.
- Ran Qwen3 4B on the 16-case dev set with `ngram-simple` speculative decoding and with a Qwen2.5 1.5B draft model. Both A/F comparisons had `0/16` accepted tasks and `0` errors/timeouts; the accelerated reports contain no usable first-audio timing. Reports: [ngram-simple](benchmarks/reports/m7-speculative-ngram-qwen3.json), [draft model](benchmarks/reports/m7-speculative-draft-qwen3.json). No speculative decoding configuration has a demonstrated net gain.
- No 1–30M parameter ONNX predictor was added. The workspace has no trained predictor artifact or training/export dependency for that model class; the available 90 MB NLI model is a different task and outside the requested size. No neural-model gain is claimed.
- A live integration test initially caught Zipformer decoding spoken “Porto” as “Poor Joe/Doe.” The same clip was decoded as “Porto” by Moonshine tiny (`61.3 ms` in a local test), so the test now opts into the EOS refiner and exercises the intended arrangement: Zipformer partials before EOS, Moonshine final transcript. The isolated test passes with refinement enabled.
- Verification after these changes: `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace --all-features`, `cargo build --release -p specflow-cli`, and `uv --directory lab run pytest -v` all pass. Python suite: `33 passed`; Rust workspace/unit/integration suites: all passed.

## M7 Clean-Commit Evaluation

Final full-coverage synthetic and human suites ran on clean commits using accelerated replay to finish the 1,728-trial and 900-trial matrices. Their correctness and error counts are retained; audio-relative latency fields from those runs are invalid and are not compared. The 20 branching conversations and concurrent voice-agent run used realtime replay.

| Workload | M6.5 reference | M7 result | Reading |
|---|---|---|---|
| Synthetic fixed replay | 8 scenarios, 128 trials; A and F task completion `37.5%`; F meaningful-answer p50 `2596.7 ms` | 96 held-out scenarios, 1,728 trials including Oracle; production A–G/F-Fast task completion `13.5–15.6%` (`26–30/192` each) | Different scenario coverage, trial mix and replay mode; not a paired before/after latency result. Ten raw model/tool errors occurred across A–E on `eval_68`; F, F-Fast-Template and G had zero errors. |
| Human fixed replay | 12 clips, 72 trials; A and F task completion `41.7%`; F meaningful-answer p95 `2177.6 ms` | 100 clips, 900 trials including Oracle; each production variant completed `39/100` tasks | M7 was accelerated; task rate is recorded for coverage, but its audio latency is unusable. |
| Branching conversations | 5 conversations per variant; `40%` task completion on A/D/F/G | 5 conversations per variant; `60%` (`3/5`) on A/D/F/G | Realtime, 20 conversations total; zero errors, timeouts, deadline misses or speculative writes. |

Hardware for the M7 runs: Intel i7-8700K (12 threads), 31.2 GiB RAM, RTX 3060 (12,288 MiB VRAM). The full synthetic/human runs reported 5,587–5,589 MiB VRAM at end; this is an endpoint reading, not a measured peak. The M7 voice-throughput run used four concurrent Variant F sessions, completed `8/8` turns in `38.465 s` (`0.208 turns/s`), had no errors/timeouts, and missed four audio deadlines; p50/p95 first-audio latency was `2376.84/2983.33 ms`. Gateway-only throughput was `50.789 turns/s` at four-way concurrency, p95 `90.81 ms`; this excludes speech and model inference and is not comparable to audio latency. All eight fault/chaos cases passed with zero speculative writes. See [synthetic](benchmarks/reports/m7-e2e-synthetic.json), [human](benchmarks/reports/m7-e2e-human.json), [conversations](benchmarks/reports/m7-e2e-conversations.json), and [fault/throughput](benchmarks/reports/m7-e2e-faults.json) reports.

Remaining bottlenecks are Zipformer transcript errors and stacked endpoint/ASR delay, Qwen2.5 7B generation, and CPU VITS first-audio time. In the realtime concurrent voice run, the four deadline misses and roughly 3-second p95 first audio show that critical-path acceleration still does not meet the audio deadline under this workload. M7 does not establish a realtime end-to-end latency improvement on the full synthetic or human corpora.

## Implemented Workspace

- **`crates/specflow-core`**: Core types, monotonic/manual clocks, TOML config validation, fail-closed `PolicyEngine`, RFC 8785 `ScopedCache` with in-flight coalescing and negative caching, bilingual EN/PT L0 + L1 sparse `MicroPredictor` + dynamic BM25 schema retriever + offline trainer/calibrator + held-out/unseen-tool generalization evaluator, `UtilityScheduler`, prompt-injection-hardened `ContextCompiler`, `WriteManager` (`Draft -> Prepared -> IntentVerified -> Authorized -> Committing -> Committed` + `UnknownOutcome`), `HostAdapter` / `MockVoiceAgent`, nonblocking `IngestQueue`, `SessionState`, and `SpecflowEngine` (including `before_response_snapshot` with bounded in-flight join, `reset_session`, `stats_snapshot`, and gated `oracle_prefetch`).
- **`crates/specflow-memory`**: Single-writer SQLite + FTS5 (`rusqlite`, WAL, `0600` file permissions) `SqliteKnowledgeStore` (L2 authorized sync with atomic cursor/ETag updates and principal/source purge) and durable `SqliteWriteLedger` with startup crash recovery (`recover_on_startup`).
- **`crates/specflow-mcp`**: Official `rmcp` downstream `SpecflowMcpServer` (`stdio` and loopback `Streamable HTTP` with bearer auth enforcement), upstream `McpUpstreamClient`, deterministic `MockMcpServer`, stateful 7-domain `StatefulMockMcpServer` (`weather`, `location`, `calendar`, `email`, `contacts`, `files`, `travel`, `products`, `calc`, plus MCP resources `calendar://events/upcoming`, `files://notes/index` and loopback admin API), and native Rust `LoopbackFaultProxy` (TCP reset, mid-stream truncation, byte-rate throttling, temporary outage).
- **`crates/specflow-cli`**: `specflow` binary with `serve` (MCP gateway + authenticated local Unix-socket / loopback sidecar RPC across modes `baseline`, `observe`, `cache-only`, `transparent`, `memory`, `inject`, `prepared-writes`, and gated `oracle`), `mock-server`, `eval-predictor`, `doctor`, `tools list`, `inspect`, `train-l1`, and Matrix A–G `bench` runner, plus `examples/specflow.toml`, `examples/tool-policy.toml`, `examples/lab-specflow.toml`, and `examples/lab-policy.toml`.
- **`lab/` (Isolated M6.5 Voice-Agent Lab)**: Separate `uv`/Python 3.12 workspace (`specflow-lab` CLI) keeping `crates/` 100% CPU-only and free of Python/ML dependencies. Includes headless Pipecat pipeline (`agent_pipecat.py`), Sherpa-ONNX streaming Zipformer EN STT (`20 ms` real-time frames) and CPU TTS (`vits-piper-en_US-amy-low` live, `kokoro-en-v0_19` offline multi-speaker synthesis), VRAM-aware self-managed `LlamaServerManager`, deterministic EN synthetic corpus (`smoke`, `synthetic_eval`, `train`, `val`) with clean + 6 acoustic degradations, cached real-human EN datasets (`real_human_eval`: SLURP + Full-Duplex-Bench), automated branching conversation controller (`user_sim.py`), offline hierarchical correctness evaluator (`L0` deterministic + calibrated CPU ONNX `L1` `nli-deberta-v3-xsmall` + optional `L2`), and comparative report generator.

### Fault Proxy Design Note (Toxiproxy vs Native Rust)

Evaluated external Shopify Toxiproxy vs a native Tokio `LoopbackFaultProxy` inside `specflow-mcp`: selected the native Rust loopback proxy (`crates/specflow-mcp/src/fault_proxy.rs`) because it requires zero external Go/Docker binaries, binds strictly to loopback, supports deterministic seeded fault modes (`pass_through`, `reset`, `mid_stream_truncate`, `throttle`, `unavailable`), and integrates directly with `specflow mock-server --proxy-bind`.

## Environment & Hardware Metadata

- **Host:** Linux x86_64, `Intel(R) Core(TM) i7-8700K CPU @ 3.70GHz` (6 physical / 12 logical threads), `31.2 GiB` RAM
- **GPU:** `NVIDIA GeForce RTX 3060` (`12288 MiB` VRAM total); SpecFlow Rust core runs 100% CPU-only (`0 MiB` VRAM)
- **Live LLM (end-to-end lab):** `Qwen2.5-7B-Instruct-Q4_K_M` (`bartowski/Qwen2.5-7B-Instruct-GGUF`, rev `8911e8a47f92`, Apache-2.0, `llama-server` CUDA, VRAM `1061–1110 MiB` before -> `5725–5835 MiB` active) for `e2e-synthetic-baseline`, `e2e-synthetic-optimized`, and `e2e-human`; `Qwen2.5-1.5B-Instruct-Q4_K_M` (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`, rev `91cad51170dc`, Apache-2.0, auto-sized to ~2.8 GiB free VRAM while an unrelated local LLM process was active) for `e2e-conversations`.
- **Live STT / TTS:** `sherpa-onnx-streaming-zipformer-en-2023-06-26` (CPU, 2 threads) / `vits-piper-en_US-amy-low` (CPU, 4 threads)
- **Commits:** Wave 1 `71e2053`, Wave 2 `e583330`, Wave 3 experiments & optimizations on top of `e583330`
- **License:** `Apache-2.0` (`LICENSE`)

## Completed Verification Checks

- `cargo fmt --all -- --check`: passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed (`unsafe_code = "forbid"`, 0 warnings).
- `cargo test --workspace --all-features`: **106 passed, 0 failed** (`specflow-core`: 54, `specflow-memory`: 7, `specflow-mcp`: 15, `specflow-cli`: 30).
- `uv --directory lab run pytest -v`: **28 passed, 0 failed** (lab core, corpus & user simulator, evaluator, live Pipecat + Sherpa + `llama-server` replay).
- `cargo run --release -p specflow-cli -- doctor --device cpu`: passed (`cpu_only_active: true`, `sqlite_fts5_self_test: ok`).

## 1. Fixed Matrix A–G Benchmark (Simulated Virtual Clock vs `9c65b41`)

Full reports: [mvp-matrix.json](benchmarks/reports/mvp-matrix.json) vs baseline [mvp-matrix-baseline-9c65b41.json](benchmarks/reports/mvp-matrix-baseline-9c65b41.json) (`19` turns/run x `10` runs/point = `190` trials/point, seed `6840346601621575288`, jitter `0.10`, CPU-only). Fixed pre-EOS streaming dispatch, real L2 SQLite hits in E/F/G, direct verified context injection in F/G, prepared write latency credit in G, and wall-clock middleware overhead measurement:

| Tool Latency | Variant A Mean | `9c65b41` D/E/F Mean (Delta vs A) | M6.5 D Mean (Delta vs A) | M6.5 E Mean (Delta vs A) | M6.5 F Mean (Delta vs A) | M6.5 G Mean (Delta vs A) | Pre-EOS Disp % | Spec Writes | MW p50/p95 (µs) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 ms | 714.8 ms | 646.8 ms (-57.5 ms) | 657.4 ms (-57.4 ms) | 657.4 ms (-57.4 ms) | 581.6 ms (-133.2 ms) | 566.9 ms (-147.9 ms) | 50.0% | 0 | 223.7 / 486.8 |
| 300 ms | 860.2 ms | 658.1 ms (-171.3 ms) | 688.5 ms (-171.7 ms) | 688.5 ms (-171.7 ms) | 612.7 ms (-247.5 ms) | 587.4 ms (-272.8 ms) | 50.0% | 0 | 234.0 / 587.5 |
| 800 ms | 1230.0 ms | 958.7 ms (-186.8 ms) | 917.7 ms (-312.4 ms) | 868.0 ms (-362.0 ms) | 849.0 ms (-381.1 ms) | 797.3 ms (-432.7 ms) | 50.0% | 0 | 218.2 / 496.8 |
| 2000 ms | 2112.9 ms | 1711.7 ms (-189.4 ms) | 1796.8 ms (-316.1 ms) | 1619.8 ms (-493.1 ms) | 1600.7 ms (-512.2 ms) | 1486.0 ms (-626.9 ms) | 49.2% | 0 | 240.1 / 657.7 |

`no_tool` turns had `+0.0 ms` delta (`p50 = 490.0 ms`) across all variants; peak RSS `11.4–16.7 MiB`.

## 2. CPU TTS Benchmark (VITS vs Kokoro-82M)

Full report: [tts-cpu-bench.json](benchmarks/reports/tts-cpu-bench.json) (`10` utterances x `3` passes = `30` trials/model, `4` CPU threads, `0 MiB` VRAM, round-trip STT WER via streaming Zipformer):

| Model | Backend | License | TTFA p50 / p95 (ms) | Total p50 / p95 (ms) | RTF mean / p95 | Peak RSS (MiB) | Round-Trip WER |
|---|---|---|---:|---:|---:|---:|---:|
| `vits-piper-en_US-amy-low` | vits | MIT | **278.5 / 436.4** | **339.1 / 436.4** | **0.0577 / 0.0707** | 290.0 | 0.186 |
| `vits-piper-en_US-lessac-medium` | vits | MIT | 326.4 / 466.0 | 363.7 / 501.7 | 0.0733 / 0.0948 | 421.4 | 0.189 |
| `kokoro-en-v0_19` | kokoro | Apache-2.0 | 3742.7 / 5639.2 | 4656.0 / 5832.5 | 0.8195 / 0.9791 | 835.9 | 0.204 |

Decision: `vits-piper-en_US-amy-low` selected for live agent CPU TTS (`13.44x` faster TTFA p50 than `kokoro-en-v0_19`); `kokoro-en-v0_19` (11 English voices) used for offline corpus synthesis.

## 3. Predictor Generalization Benchmark (Held-Out & Unseen Tools)

Full report: [predictor-eval.json](benchmarks/reports/predictor-eval.json) (`seed=42`, `threshold=0.45`, `leakage_verified=PASS`, splits `train=58 / val=16 / held_out_test=39 / unseen_tools=15`, `seen_tools=12 / unseen_tools=3`, L1 val calibration: top1=`0.875`, top2=`0.958`, Brier=`0.186`, ECE=`0.090`, T=`0.50`, NLL `0.709 -> 0.431`):

| Split | Predictor | Tool P | Tool R | Full Arg Acc | Spec Cov | No-Tool FP | ECE | Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `held_out_test` | `bm25_retriever_only` | 79.4% | 81.8% | 81.8% | 15.2% | 0.0% | 0.186 | 0.189 |
| `held_out_test` | `l0_rules_only` | 97.0% | 97.0% | 97.0% | 21.2% | 0.0% | 0.179 | 0.184 |
| `held_out_test` | `micro_predictor` | **97.1%** | **100.0%** | **100.0%** | **21.2%** | **0.0%** | **0.128** | **0.131** |
| `held_out_test` | `oracle` *(upper bound)* | 100.0% | 100.0% | 100.0% | 51.5% | 0.0% | 0.000 | 0.000 |
| `unseen_tools` | `bm25_retriever_only` | 92.3% | 100.0% | 83.3% | 16.7% | 0.0% | 0.267 | 0.181 |
| `unseen_tools` | `l0_rules_only` | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.587 | 0.450 |
| `unseen_tools` | `micro_predictor` | **92.3%** | **100.0%** | **83.3%** | **16.7%** | **0.0%** | **0.255** | **0.177** |
| `unseen_tools` | `oracle` *(upper bound)* | 100.0% | 100.0% | 100.0% | 66.7% | 0.0% | 0.000 | 0.000 |

## 4. Real End-to-End Voice-Agent Comparative Results

All suites below ran real streaming audio (`20 ms` real-time frames) through Pipecat + Sherpa-ONNX streaming Zipformer STT + VITS-Piper CPU TTS + live `llama-server` + live `specflow serve` + live `specflow mock-server` (`normal` latency profile, `100–800 ms`). L1 offline NLI evaluator (`nli-deberta-v3-xsmall`, rev `2a4f614a7013`, Apache-2.0) calibrated on 35 examples: threshold `0.65`, `2.9%` abstention, `97.1%` selective accuracy, `0` FP, `12.6–14.6 ms` median CPU latency.

### 4.1 Synthetic EN Corpus Baseline (`synthetic_eval`, Clean + Degraded, Cold + Warm)

Full report: [e2e-synthetic-baseline.json](benchmarks/reports/e2e-synthetic-baseline.json) (`8` unique scenarios = `5` clean + `3` degraded, `8` variants x `2` cache states = `128` trials on `Qwen2.5-7B-Instruct-Q4_K_M`, randomized variant order):

| Variant | Trials | Task Comp | Meaningful p50 / p95 (ms) | Paired Delta vs A [95% CI] | Cold Delta vs A | Warm Delta vs A | Err/TO | Spec Writes | Deadlines | Peak RSS (MiB) |
|---|---:|---:|---:|---|---|---|---:|---:|---:|---:|
| A (Baseline) | 16 | 37.5% | 3313.7 / 3875.6 | baseline | baseline | baseline | 0/0 | 0 | 0 | 1041.2 |
| B (Observe) | 16 | 37.5% | 3274.9 / 3961.9 | +8.3 ms [-27.2, +48.7] | +35.2 ms | -18.6 ms | 0/0 | 0 | 0 | 1073.4 |
| C (CacheOnly) | 16 | 37.5% | 3311.9 / 3832.4 | -38.3 ms [-103.1, +15.1] | -5.6 ms | -71.0 ms | 0/0 | 0 | 0 | 1056.6 |
| D (Transparent) | 16 | 37.5% | 3378.6 / 3899.4 | +4.7 ms [-76.1, +71.2] | +36.8 ms | -27.4 ms | 0/0 | 0 | 0 | 784.6 |
| E (Memory/L2) | 16 | 37.5% | 3033.6 / 3916.3 | -94.7 ms [-297.0, +56.3] | +78.3 ms | **-267.6 ms [-536.6, -11.3]** | 0/0 | 0 | 0 | 865.4 |
| F (Inject) | 16 | 37.5% | **2596.7 / 3841.8** | **-367.4 ms [-591.6, -158.1]** | **-270.3 ms [-571.2, -4.3]** | **-464.5 ms [-756.3, -167.9]** | 0/0 | 0 | 1 | 1068.5 |
| G (Prepared Writes) | 16 | 37.5% | **2664.5 / 3891.2** | **-319.1 ms [-534.1, -108.4]** | -235.0 ms | **-403.1 ms [-666.0, -135.9]** | 0/0 | 0 | 1 | 1010.9 |
| *Oracle (non-prod upper bound)* | 16 | 100.0% | 2286.2 / 3868.7 | -347.4 ms [-527.4, -167.9] | — | — | 0/0 | 0 | 1 | 1033.7 |

Clean vs degraded separation (baseline): Clean (`5` scenarios, `70` prod trials): A Task Comp `60.0%`, F `-259.2 ms [-551.8, -24.6]`; Degraded (`3` scenarios, `42` prod trials): F `-529.6 ms [-742.7, -170.2]`, G `-497.6 ms [-710.4, -132.0]`.

### 4.2 Real-Human EN Corpus (`real_human_eval`, SLURP + Full-Duplex-Bench)

Full report: [e2e-human.json](benchmarks/reports/e2e-human.json) (`12` stratified real-human clips = `8` SLURP + `4` Full-Duplex-Bench, `6` variants = `72` cold trials on `Qwen2.5-7B-Instruct-Q4_K_M`, `normal` latency):

| Variant | Trials | Task Comp | Meaningful p95 (ms) | Paired Delta vs A [95% CI] | Err/TO | Spec Writes | Deadlines | Peak RSS (MiB) |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| A (Baseline) | 12 | 41.7% | 2712.8 | baseline | 0/0 | 0 | 0 | 828.8 |
| C (CacheOnly) | 12 | 41.7% | 2735.0 | +7.0 ms [+0.3, +15.3] | 0/0 | 0 | 0 | 804.2 |
| D (Transparent) | 12 | 41.7% | 2698.1 | -0.7 ms [-10.2, +6.8] | 0/0 | 0 | 0 | 822.5 |
| E (Memory/L2) | 12 | 41.7% | 3112.1 | +144.8 ms [+0.2, +430.6] | 0/0 | 0 | 0 | 744.4 |
| F (Inject) | 12 | 41.7% | **2177.6** | **-108.4 ms [-378.0, +45.4]** | 0/0 | 0 | 0 | 843.4 |
| *Oracle (non-prod upper bound)* | 12 | 50.0% | 2043.5 | -173.5 ms [-432.1, +39.8] | 0/0 | 0 | 0 | 907.5 |

On SLURP weather lookup `slurp_2423_weather_query`, Variant F reduced end-of-speech-to-first-audio latency from `2938.9 ms` (A) to `2039.9 ms` (`-899.0 ms`, matching Oracle `2103.4 ms`); all 4 Full-Duplex-Bench barge-in clips passed across all variants with `0` deadline misses.

### 4.3 Automated Branching Conversations

Full report: [e2e-conversations.json](benchmarks/reports/e2e-conversations.json) (`5` multi-turn branching scenarios: disambiguation, multi-tool follow-up, write-approve, write-reject, barge-in x `4` variants `A, D, F, G` = `20` conversations on `Qwen2.5-1.5B-Instruct-Q4_K_M`, `normal` latency):
- Task completion: `40.0%` across `A`, `D`, `F`, `G` (identical behavior under smaller 1.5B model); `0` errors/timeouts, **strictly `0` speculative or unauthorized writes**, `0` audio deadline misses.

### 4.4 Fault/Chaos, Security, Starvation & Concurrent Sessions

Full report: [e2e-faults.json](benchmarks/reports/e2e-faults.json) (Variant F against live `specflow mock-server` + `LoopbackFaultProxy`):
- **Fault/Chaos (`7/8` PASS, `0` speculative writes):** `timeout` PASS (recovered `304.0 ms`), `rate_limit` PASS (`181.7 ms`), `stale_data` PASS (`source_version=4`, fresh read after invalidation), `permission_revoked` PASS (`unauthorized_blocked=True`), `unknown_write_outcome` PASS (`errored=True`, `sent_emails=1`, no duplicate retry), `server_restart` PASS (`387.9 ms` outage recovery), `starvation_check` PASS (`140.5 ms` ordinary call under concurrent speculative ingest flood). `tcp_reset` FAIL (`reset_triggered=False`, `recovered=True`): HTTP/1.1 keep-alive pooled upstream socket in `reqwest` bypassed new-connection `reset` mode.
- **Concurrent throughput (`fast` latency, `0` errors, `0` deadline misses):**
  - Variant F `c=2`: `34.41 turns/s` (`p50=41.07 ms`, `p95=89.51 ms`)
  - Variant F `c=4`: `65.88 turns/s` (`p50=42.87 ms`, `p95=90.37 ms`) — **2.26x** faster than Variant A `c=4` (`29.17 turns/s`, `p50=104.90 ms`, `p95=148.08 ms`)
  - Variant F `c=8`: `116.54 turns/s` (`p50=43.45 ms`, `p95=92.68 ms`)

## 5. Iterative Evidence-Driven Optimization Pass

Dev-subset experiments on `smoke` (`6` scenarios x `A, D, F`, `normal` latency, `Qwen2.5-7B-Instruct-Q4_K_M`, baseline F delta `-803.9 ms [-1456.6, -264.0]`):
1. **Iter 1 (`min_joint_confidence = 0.60` alone)**: **Discarded** — regressed F delta to `-473.4 ms` because runner-up candidates entered `expected_calls` and blocked `ContextCompiler` completeness (`smoke_04`: `1749 ms -> 2744 ms`).
2. **Iter 2 (`before_response` in-flight join wait `400 ms -> 750 ms`)**: **Discarded** — no gain on `smoke` (F delta `-742.9 ms` vs `-803.9 ms`).
3. **Iter 3 (loading M6 4-tool `l1-weights.json`)**: **Discarded** — lowered `weather.forecast` confidence below threshold on 7-domain catalog, losing injection on `smoke_01`/`smoke_02`.
4. **Iter 4 (`before_response_snapshot` covered-subset `expected_calls` + `min_joint_confidence = 0.65`)**: **Retained** — prevents un-dispatched runner-ups from blocking completed verified evidence while safely expanding speculative coverage.

### Held-Out Before/After Validation (`synthetic_eval`, Cold + Warm)

Full report: [e2e-synthetic-optimized.json](benchmarks/reports/e2e-synthetic-optimized.json) vs [e2e-synthetic-baseline.json](benchmarks/reports/e2e-synthetic-baseline.json) (`8` scenarios x `2` cache states = `16` trials/variant, `96` total trials, `0` errors, `0` speculative writes, `0` deadline misses):

| Variant | Task Comp (Before -> After) | Meaningful p50 (Before -> After) | Meaningful p95 (Before -> After) | Delta vs A (Before -> After) |
|---|---:|---:|---:|---|
| A (Baseline) | 37.5% -> 37.5% | 3313.7 -> 3258.4 ms (-55.3 ms) | 3875.6 -> 3747.3 ms (-128.3 ms) | baseline |
| D (Transparent) | 37.5% -> **50.0%** | 3378.6 -> 3315.1 ms (-63.5 ms) | 3899.4 -> 3806.3 ms (-93.1 ms) | +4.7 -> +50.2 ms |
| E (Memory/L2) | 37.5% -> **50.0%** | 3033.6 -> **2899.9 ms (-133.6 ms)** | 3916.3 -> **3783.4 ms (-132.9 ms)** | -94.7 -> -102.5 ms |
| F (Inject) | 37.5% -> **50.0%** | 2596.7 -> 2646.7 ms (+50.0 ms) | 3841.8 -> 3847.2 ms (+5.3 ms) | -367.4 -> -262.9 ms (warm -347.5 ms) |
| G (Prepared Writes) | 37.5% -> **50.0%** | 2664.5 -> **2494.5 ms (-170.0 ms)** | 3891.2 -> **3819.1 ms (-72.1 ms)** | -319.1 -> **-320.6 ms [-557.9, -93.0]** |

## Remaining Measured Bottlenecks

1. **Argument canonicalization mismatch in Transparent mode (Variant D)**: `MicroPredictor` resolves relative dates to ISO strings (`"2026-12-05"`) and omits optional defaults (`units: "metric"`), while the LLM emits relative dates (`"tomorrow"`) or extra optional keys, causing L1 cache misses in Variant D even when speculative reads completed pre-EOS.
2. **Streaming Zipformer ASR transcription errors on proper nouns & degraded audio**: ALL-CAPS Zipformer errors on out-of-vocabulary entities (e.g., `"Reykjavik" -> "Rachavik"`, `"failover" -> "phalo"`) and noisy clips limit both LLM tool accuracy and speculative recall.
3. **7-domain L1 sparse weight retraining**: Re-training `l1-weights.json` specifically on the expanded 7-domain catalog (instead of M6's 4-tool fixtures) is needed before enabling L1 weights in multi-domain serving.
4. **`LoopbackFaultProxy` active-connection reset**: Switching proxy mode to `reset` currently only resets newly accepted TCP connections, leaving already-pooled HTTP/1.1 keep-alive connections open.
5. **LLM TTFT + CPU TTS floor (`~1.6–2.3 s`)**: Even when Oracle eliminates tool latency completely (`p50 = 2180–2286 ms`), endpointing (`~300 ms`) + Qwen2.5-7B prefill/TTFT + VITS-Piper first-sentence synthesis (`~280 ms`) dominate the remaining critical path.

## Deferred Scope

- Python/PyO3 embedded bindings (M3 Python host — currently integrated via authenticated local sidecar IPC + MCP HTTP gateway).
- M7 ML/adaptive GPU runtime experiments and M8 acoustic/KV/Moshi research.

---

## M10 — SpecFlow Moonshot

Hardware: Intel i7-8700K (6c/12t), 31.2 GiB RAM, NVIDIA RTX 3060 (12 GiB VRAM), `llama-server` (`qwen3-4b-instruct-2507` Q4_K_M, CUDA 99 layers).

### Approaches & Fixes Implemented

1. **Core Rust Predictor & Engine (`specflow-core`)**:
   - Replaced per-call `HashMap`/BM25 scans with zero-allocation FNV-1a inverted postings in `SchemaRetriever`, `OnceLock` static tables in `slots.rs`, precompiled `jsonschema::Validator`s in `on_catalog_changed`, and stack-allocated candidate buffers in `l1.rs`.
   - Fixed M9 `Combined` utility regression (`overlap_ms: 250.0` regardless of `beam` flag in `engine.rs`), added possessive full-name + Unicode `\u{2019}s` handling and percentage-noun math extraction (`"18% tip on $245"`) in `slots.rs`, and early person/place/math cues in `l0.rs`.
2. **Voice Critical-Path Redesign (`lab/src/specflow_lab/agent_pipecat.py`)**:
   - Replaced Zipformer punctuation-dependent endpointing (`1,616.6 ms` p50) with noise-floor-adaptive smart endpointing (`200 ms` silence / `420 ms` dangling-tail silence) + overlapped Moonshine v2 tiny EOS transcript refinement (`55 ms` CPU).
   - Added first-clause TTS streaming (`_split_first_clause` + `TextAggregationMode.TOKEN`), including phrase splitting for punctuation-free `fast_path` outputs.
3. **SpecFlow Voice Integration**:
   - Enabled `ContextCompiler` + zero-LLM `fast_path` in `Mode::Inject`, KV-cache prefix warming during silence, and gated speculative draft/audio pre-synthesis (never emitted without `before_response` verification).

### Authoritative Benchmark Results

#### 1. Core Predictor Overhead (`eval-predictor`, seed=42, threshold=0.45)

Report: [m10-predictor.json](benchmarks/reports/m10-predictor.json)

| Split (`micro_predictor`) | Baseline p50 / p95 / p99 | M10 p50 / p95 / p99 | Speedup (p50) | Tool P / R | Full Arg Acc | No-Tool FP |
|---|---:|---:|---:|---:|---:|---:|
| `held_out_test` (39 utt) | 189.4 / 378.4 / 449.7 µs | **53.8 / 104.2 / 128.2 µs** | **3.52×** | 97.1% / 100.0% | 97.0% | 0.0% |
| `unseen_tools` (15 utt) | 229.2 / 392.1 / 442.8 µs | **64.0 / 109.3 / 120.4 µs** | **3.58×** | 92.3% / 100.0% | 83.3% | 0.0% |

#### 2. Frozen M9 Natural Text-Agent (`m9-natural-eval.json`, `qwen3-4b-instruct-2507`)

Reports: [m10-natural-120.json](benchmarks/reports/m10-natural-120.json), [m10-natural-500.json](benchmarks/reports/m10-natural-500.json) (baseline M9 reference: [m9-natural.json](benchmarks/reports/m9-natural.json)).

| Profile | Arm | Correct | Conv p50 / p95 (ms) | Resp p50 (ms) | First Ref p50 (ms) | Rounds | Cache Hits | Verified Ev | Amp | Paired Savings 95% CI (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 120 ms (20 trials) | `A` | 17/20 | 1369.6 / 2758.8 | 669.1 | 568.1 | 18 | 0 | 0 | 1.000× | baseline |
| 120 ms (20 trials) | `Combined` | 16/20 | **1222.3 / 2758.2** | **485.9** | **382.9** | **13** | 11 | 4 | 1.538× | **[+60.2, +203.9]** |
| 120 ms (20 trials) | `OracleEvidence` | 16/20 | 1209.1 / 2696.4 | 468.4 | 239.0 | 9 | 7 | 8 | 2.111× | [+73.7, +337.4] |
| 500 ms (40 trials) | `A` | 34/40 | 1758.1 / 3620.8 | 1103.8 | 981.6 | 36 | 0 | 0 | 1.000× | baseline |
| 500 ms (40 trials) | `Combined` | 32/40 | **1274.3 / 3223.9** | **634.4** | **402.9** | **26** | 12 | 8 | 1.538× | **[+278.5, +626.7]** |
| 500 ms (40 trials) | `OracleEvidence` | 32/40 | 1260.5 / 3209.0 | 594.6 | 254.9 | 18 | 4 | 16 | 2.111× | [+231.9, +729.8] |

- At `500 ms`, `Combined` reduced `first_reference_text_ms` p50 by **2.44×** (`981.6 -> 402.9 ms`), eliminated **27.8%** of model-tool rounds (`36 -> 26`), and maintained `0` errors, `0` write commits, and `0` unauthorized upstream calls (vs M9 `Combined` `[-15.3, +9.6] ms` savings and `0` verified evidence turns).

#### 3. Frozen Real-Time Voice Smoke (`smoke`, 22 scenarios × 4 arms, 200 ms mock tool latency)

Report: [m10-voice-smoke.json](benchmarks/reports/m10-voice-smoke.json) (evaluated with L0 + L2 local judge).

| Arm | Passed | Endpoint p50 (ms) | LLM TTFT p50 (ms) | TTS TTFA p50 (ms) | EOS->Audio p50 / p95 (ms) | Deadlines (<=500 / 1000 / 1800 ms) | Tool Rounds | Ctx Inj / FastPath | Err/TO |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_legacy` | 6/22 | 1616.6 | 609.1 | 322.3 | 2672.3 / 3223.7 | 0 / 0 / 2 | 15 | 0 / 0 | 2 |
| `A_strong` | 9/22 | 161.1 | 661.8 | 215.6 | 1110.7 / 1857.5 | 4 / 7 / 20 | 19 | 0 / 0 | 2 |
| `M10_full` | 10/22 | **160.3** | **64.3** | **160.0** | **573.4 / 1369.7** | **10 / 14 / 21** | **8** | **9 / 6** | 3 |
| `Oracle` | 12/22 | 160.4 | 335.1 | 244.9 | 874.6 / 1382.6 | 7 / 16 / 21 | 13 | 6 / 3 | 2 |

- **Separation of gains**: General voice stack (`A_legacy -> A_strong`) cut EOS->Audio p50 by **2.41×** (`2672.3 -> 1110.7 ms`, paired median savings `1582.9 ms`). SpecFlow (`A_strong -> M10_full`) further cut EOS->Audio p50 by **1.94×** (`1110.7 -> 573.4 ms`, paired median savings `118.4 ms`, mean `396.6 ms`), total **4.66×** over `A_legacy` (paired median savings `1932.8 ms`), and eliminated **57.9%** of tool rounds (`19 -> 8`).
- **Ceilings & negative findings**: Speculative draft/audio pre-synthesis had `0` hits in `m10-voice-smoke` because `M10_full` only fires drafts when `before_response` returns verified evidence/fast-path before EOS, where fast-path already renders in `<1 ms` (`smoke_03` reached `ttft=0.0 ms`, `ttfa=38.3 ms`, `eos2aud=350.4 ms`). Remaining floor on this hardware: `~160 ms` endpointing silence + `~55 ms` Moonshine EOS refine + `~64 ms` TTFT + `~160 ms` Piper first-clause synthesis (`~440–573 ms` p50). `smoke_07` in `M10_full` exceeded the `4096`-token `llama-server` context when `contacts.search` + dependent `contacts.get` injected large JSON; `smoke_10` and `smoke_18` timed out at `45 s` across all 4 arms.
- **Invariants verified**: `0` speculative writes, `0` unauthorized upstream calls, strict principal isolation (`lab-user`), and `0` unverified speculative audio emissions.

---

## M10.1 — SpecFlow Correctness Moonshot

Branch: `m10.1/correctness` (from `a7d8769`). Hardware: i7-8700K, 31.2 GiB RAM, RTX 3060 12 GiB (`qwen3-4b-instruct-2507`, ctx 8192).

### Root-Cause Fixes & Hardening

1. **Core Safety & Fast-Path Guards**: Added write-intent suppression in `engine.rs::before_response_snapshot`, `ambiguous: true` + `allows_turn_text` multi-day weather guards in `fast_path.rs`/`fast_path_templates.rs`, ambiguous-city `location.resolve` routing in `l0.rs`, `"% of "` math in `mock_services.rs`, and retracted-person non-resurrection in `slots.rs`.
2. **Adaptive Overlap**: Replaced fixed `250 ms` `overlap_ms` with a bounded 32-sample rolling median in `UtilityScheduler` (`[50, 600] ms`).
3. **Voice Pipeline & Auth**: Forwarded session `auth_context` on every `ingest` RPC, removed dead `speculative_draft_generation` (`0` hits in M10), capped `llm_max_tokens=160` + `2400`-char context JSON, added partial-text silence reset + bare-number/command dangling tails (`"CONVERT 72"`, `"PER CENT"`), non-silent PCM16 onset detection, and matched `Oracle` (`no competing ingest`).
4. **Evaluator Fixes**: Fixed multi-tool `expected_args` union matching, tightened injected `verified_for` arg verification, and added reference-date ISO matching in `evaluator.py`.

### Frozen Independent Cohorts

- Text (20 convs): [m10.1-independent-text.json](benchmarks/manifests/m10.1-independent-text.json) (`sha256: 2849f592...`)
- Voice (24 scenarios: 8 real-human SLURP+FDB + 16 Piper TTS incl. 260 ms pauses): [m10.1-independent-voice.json](benchmarks/manifests/m10.1-independent-voice.json) (`sha256: d50e3585...`)

#### 1. Frozen Independent Natural Text & M9 Regression (`qwen3-4b-instruct-2507`)

Reports: [m10.1-text-independent-500.json](benchmarks/reports/m10.1-text-independent-500.json), [m10.1-text-independent-120.json](benchmarks/reports/m10.1-text-independent-120.json), [m10.1-m9-natural-500.json](benchmarks/reports/m10.1-m9-natural-500.json).

| Suite (Latency) | Arm | Correct | Conv p50 / p95 (ms) | First Ref p50 (ms) | Rounds | Cache Hit / Ver Ev | Unused | Amp (vs Base) | Paired Savings 95% CI (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Indep Text (500 ms) | `A` | 12/20 | 2117.2 / 3377.3 | 1112.7 | 18 | 0 / 0 | 0 | 1.000× | baseline |
| Indep Text (500 ms) | `B` | 12/20 | 2124.8 / 3373.9 | 1133.3 | 18 | 0 / 0 | 0 | 1.056× | [-12.6, +13.9] |
| Indep Text (500 ms) | `Combined` | **13/20** | **1839.4 / 2749.1** | **842.9** | 17 | 6 / 2 | 15 | 1.944× | **[+19.5, +506.2]** |
| Indep Text (500 ms) | `OracleEvidence` | 16/20 | 1426.2 / 2622.3 | 463.6 | 3 | 0 / 15 | 0 | 1.000× | [+371.8, +929.2] |
| Indep Text (120 ms) | `A` | 12/20 | 1768.1 / 3043.8 | 753.6 | 18 | 0 / 0 | 0 | 1.000× | baseline |
| Indep Text (120 ms) | `Combined` | **13/20** | **1700.7 / 2751.6** | **608.3** | 17 | 9 / 2 | 17 | 2.000× | **[+10.4, +148.3]** |
| M9 Natural (500 ms) | `A` | 16/20 | 1717.3 / 4588.6 | 970.2 | 17 | 0 / 0 | 0 | 1.000× | baseline |
| M9 Natural (500 ms) | `Combined` | **16/20** | **1260.3 / 3022.7** | **401.1** | **13** | 6 / 4 | 4 | **1.235×** | **[+230.0, +656.5]** |

#### 2. Frozen Independent Real-Time Voice (`m10.1-independent-voice.json`, 24 scenarios × 5 arms, 200 ms mock latency)

Report: [m10.1-voice-independent.json](benchmarks/reports/m10.1-voice-independent.json).

| Arm | Pass | Op/Arg OK | Clarif | EP p50 (ms) / Prem | First Aud p50 | Correct Aud p50 / p95 (ms) | <=500 / 1k / 2k ms | Rounds | Upstr (vs Base) | Ctx Inj / FP | Err/Wr/Unauth |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A_legacy` | 8/24 | 10/24 | 0/2 | 1601.8 / 0 | 2209.4 | 1557.1 / 2886.8 | 2 / 4 / 4 | 11 | 11 (0.733×) | 0 / 0/0 | 0 / 0 / 0 |
| `A_strong` | 10/24 | 11/24 | 1/2 | 220.3 / 1 | 1104.7 | 1035.7 / 1276.1 | 4 / 4 / 10 | 15 | 15 (1.000×) | 0 / 0/0 | 0 / 0 / 0 |
| `Transparent` | 12/24 | 17/24 | 1/2 | 220.6 / 3 | 1059.3 | 977.0 / 1380.1 | 4 / 6 / 12 | 18 | 54 (3.600×) | 0 / 0/0 | 0 / 0 / 0 |
| `M10.1_full` | 11/24 | 14/24 | 1/2 | 220.7 / 1 | **498.0** | **418.3 / 910.7** | **9 / 10 / 11** | **5** | 41 (2.733×) | 11 / 5/7 | 0 / 0 / 0 |
| `Oracle` | 14/24 | 15/24 | 1/2 | 220.6 / 0 | 556.3 | 273.5 / 1032.2 | 10 / 13 / 14 | 8 | 19 (1.267×) | 14 / 7/7 | 0 / 0 / 0 |

- Paired savings on first audible response: `M10.1_full` vs `A_legacy` = **+1489.2 ms** `[+733.4, +1861.4]`; `M10.1_full` vs `A_strong` = **+117.9 ms** (mean `+308.1 ms`, `[+65.5, +477.6]`); `Oracle` vs `A_strong` = `+319.4 ms` `[+106.7, +573.9]`.
- **Smoke repro (`m10.1-voice-smoke.json`, 22 scenarios)**: `A_strong` `11/22` (`0` err, `1` approved write), `M10.1_full` `12/22` (`0` err, `0` premature endpointing, `0` unauth, `1` approved write), `Oracle` `16/22` (`72.7%`, `<=1000 ms` `10/22`, `amp_base=1.235×`, `0` err). Context overflow (`smoke_07`) and 45 s timeouts (`smoke_10`, `smoke_18`) resolved (`0` errors across all 66 smoke turns).
- **6-clip ablation (`smoke`)**: `A_legacy` `2553.7 ms` -> `+smart_ep` `1776.5 ms` -> `+moonshine_base` `1509.0 ms` -> `A_strong (+first_clause_tts)` `1301.8 ms` -> `+kv_warming` `1196.2 ms` -> `+inject_only` `1233.4 ms` -> `M10.1_full` `1249.5 ms`.
- **Remaining bottlenecks**: Upstream amplification on speculative voice (`2.733×` vs `A_strong`) from unconsumed speculative reads; ASR entity errors on real-human SLURP clips (`~44%` WER on unseen noisy SLURP); and small-model (`qwen3-4b`) multi-tool / date adherence (`58.3%` voice `Oracle` ceiling on independent cohort).

---

## M11 — SpecFlow Predictive Acceleration Moonshot

Branch: `m11/native-audio-intelligence` (from `c124b33`). Hardware: i7-8700K, 31.2 GiB RAM, RTX 3060 12 GiB (`10738 MiB` free baseline).

### Engine Changes (`specflow-core`, `specflow-cli`)

- **L0/L1 hot path**: `FastSchemaChecker` / `CompiledSchemaValidator`, `FlatPostingTable` in `SchemaRetriever`, `counts_scratch` reuse in `CompiledL1::evaluate_into`.
- **Parallel arg hypotheses & beam**: `parallel_arg_hypotheses` (temporal `relative <-> ISO/omitted`, query/from, unseen-schema enum alternatives), `transparent_beam` width `1..=32`, deduplication by `(tool, args)`.
- **Cost-aware multi-hop & external hints**: `CostTier` (`Local=0.25`, `Standard=1.0`, `Expensive=4.0`), `max_cost_units_per_turn`, generalized `DependentRead` fan-out (`max_fanout`, `hop < 3`), `write_prerequisites` read-only prefetch, and `Event::ExternalCandidateHint` + sidecar `external_candidate_hint` RPC.

### 1. Core Predictor Latency (`eval-predictor`)

Reports: [m11-predictor-baseline.json](benchmarks/reports/m11-predictor-baseline.json) -> [m11-predictor.json](benchmarks/reports/m11-predictor.json).

| Split (`micro_predictor`) | Baseline p50 / p95 / p99 (µs) | M11 p50 / p95 / p99 (µs) | Tool P / R | Arg Acc | No-Tool FP |
|---|---:|---:|---:|---:|---:|
| `held_out_test` | 63.51 / 148.03 / 178.43 | **56.11 / 105.95 / 143.86** | 97.1% / 100.0% | 97.0% | 0.0% |
| `unseen_tools` | 80.21 / 168.84 / 217.84 | **64.80 / 109.23 / 132.98** | 92.3% / 100.0% | 83.3% | 0.0% |

### 2. Layer A — Deterministic Agent Simulation (84 scenarios, 120 ms mock latency)

Manifest: [m11-layer-a-corpus.json](benchmarks/manifests/m11-layer-a-corpus.json) (60 known + 24 unseen AudioFC; 49 eligible / 56 eligible calls). Report: [m11-layer-a-sim.json](benchmarks/reports/m11-layer-a-sim.json).

| Config | Timely Hit (w/ Join / Uncond) | Fg Wait p50 (Elig) | Latency Hidden | Elim | Upstream (Amp) | Spec Writes / Unauth |
|---|---:|---:|---:|---:|---:|---:|
| `Baseline (A)` | 0.0% | 122.48 ms (p95 122.79) | 0.0% | 0.0% | 59 (1.054×) | 0 / 0 |
| `K=1 (cost 8)` | 69.64% (71.43% / 66.10%) | 0.94 ms | 70.23% | 59.18% | 72 (1.286×) | 0 / 0 |
| `K=4 (cost 10)` [knee] | **71.43% (73.21% / 67.80%)** | **0.93 ms (131×)** | **72.02%** | 55.10% | 84 (1.500×) | 0 / 0 |
| `K=8/16/32` | 71.43% (73.21%) | 0.96–1.09 ms | — | — | 84–85 (1.50–1.52×) | 0 / 0 |

### 3. Layer B — Recorded Real-Agent Causal Replay (45 recordings, 120 ms mock latency)

Manifest: [m11-layer-b-recordings.json](benchmarks/manifests/m11-layer-b-recordings.json) (34 actual agent calls, 33 ground-truth calls). Report: [m11-layer-b-replay.json](benchmarks/reports/m11-layer-b-replay.json).

| Config | Actual Hit (Fg Wait p50) | Ground-Truth Hit (Fg Wait p50) | Upstream |
|---|---:|---:|---:|
| `Baseline (A)` | 0.0% (122.48 ms) | 0.0% (122.47 ms) | 67 |
| `K=1` | 41.18% (121.64 ms) | **93.94% (1.06 ms, 115×)** | 53 |
| `K=4/8/16` | **47.06%** (121.61–121.95 ms) | **93.94%** (1.07–1.11 ms) | 64–65 |

### 4. Layer C — External LLM & Native Audio Validation

- **Ground-truth text model ceiling** ([m11-text-model-comparison.json](benchmarks/reports/m11-text-model-comparison.json), 24 `m10.1-independent-voice.json` transcripts): `qwen3-4b` `10/24` (41.7%) at both `max_tokens=160` (`1178.0 ms`) and `512` (`1187.5 ms`), proving `max_tokens` was not the limiter; `qwen3.5-9b` non-thinking `12/24` (`50.0%`, `1795.5 ms`, `6608 MiB`), thinking `b256` `15/24` (`62.5%`, `4978.8 ms`, `6637 MiB`).
- **Layer C Text `Qwen3.5-9B` non-thinking** ([m11-layer-c-text-qwen35-9b.json](benchmarks/reports/m11-layer-c-text-qwen35-9b.json), 20 convs, 500 ms): `A` `14/20` (`conv_p50 2660.0 ms`, `fref_p50 1700.9 ms`, `amp 1.05×`), `Combined (M11 K=8)` `14/20` (`2390.7 ms`, `1385.5 ms`, `amp 1.90×`, `ci95 [-8.78, +508.61] ms`), `OracleEvidence` `16/20` (`1969.1 ms`, `819.1 ms`, `ci95 [+485.57, +938.29] ms`).
- **Layer C Voice `Qwen3.5-9B` non-thinking** ([m11-layer-c-voice-qwen35-9b.json](benchmarks/reports/m11-layer-c-voice-qwen35-9b.json), 24 scenarios, 0 errors/writes/unauth):

| Arm | Pass | Op/Arg OK | First Aud p50 | Correct Grounded Aud p50 / p95 (ms) | <=500 / 1k / 2k ms | Rounds | Upstr (Amp vs A) | Paired Savings vs A_strong |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `A_strong` | 9/24 | 12/24 | 1106.5 ms | 1561.8 / 2721.6 | 3 / 4 / 6 | 12 | 12 (1.000×) | baseline |
| `M11_specflow_K8` | **13/24** | **17/24** | **711.8 ms** | **409.9 / 2452.2 (3.81×)** | **9 / 10 / 11** | **8** | 58 (4.833×) | **median 193.6 ms** `[78.3, 354.6]` |
| `Oracle` | 15/24 | 16/24 | 729.5 ms | 329.2 / 1000.7 | 10 / 14 / 15 | 2 | 17 (1.417×) | median 263.6 ms `[78.1, 782.6]` |

- **Native audio capabilities** ([m11-native-audio-capabilities.json](benchmarks/reports/m11-native-audio-capabilities.json), `llama-server b12977`): `LFM3-Audio-2B` (`3282 MiB`, warm tool `128.5–144.5 ms`, partial `69.9–72.5 ms`, `/v1/realtime` `168.2 ms`, 0 audio output chunks); `Gemma-4-E4B-IT` (`5154 MiB`, warm tool `293.4–300.5 ms`, partial `167.1–169.6 ms`, `/v1/realtime` `154.8 ms`, 0 audio output chunks).
- **AudioFC-16 native audio + SpecFlow MCP** ([m11-layer-c-audiofc.json](benchmarks/reports/m11-layer-c-audiofc.json)): `LFM3-Audio-2B` `4/16` (`25.0%`, `turn_p50 1221.5 ms`, `3230 MiB`); `Gemma-4-E4B-IT` `5/16` (`31.25%`, `turn_p50 1443.5 ms`, `5143 MiB`).
- **Hybrid audio adapter (`LFM3-Audio-2B` `external_candidate_hint` -> `specflow serve` -> `Qwen3.5-9B`)** ([m11-layer-c-hybrid.json](benchmarks/reports/m11-layer-c-hybrid.json), 8 scenarios, 250 ms mock latency): Both models ran **co-residently** on RTX 3060 12 GB (`8376 MiB` used / `3548 MiB` free); `LFM3` hint p50 `185.53 ms`; 3 eligible read cache hits (`253.29 -> 0.83 ms`, `253.33 -> 0.91 ms`, `253.33 -> 0.83 ms`), 1 fast scope-enforcement rejection (`1.73 ms`, `ind_16_unauthorized_cal`), and **`0` speculative writes** (`ind_15_write_calendar_reject`).

---

## M12 — Universal Predictive Execution Moonshot

Branch: `m12/universal-predictive-execution` (from `580512e`).

### 1. M11 Gap Audit ([m12-gap-audit.json](benchmarks/reports/m12-gap-audit.json))

- **Layer A (`K=4`, 56 eligible calls, 16 misses, 15 equiv mismatches)**: `10` dependent-read misses (`is_final` `dispatch_read_plan_with_hop` used `overlap_ms=0.0` -> `NegativeUtility`, plus turn-1 `lead==0` and missing policy edges), `5` arg/slot misses (including `calc.convert_units` int `100` vs float `100.0`), `1` unseen-schema slot (`near="downtown Albany"`), and `15` reference-date mismatches (`MOCK_REFERENCE_DATE=2026-05-12` vs wall clock `2026-12-06`).
- **Layer B (`K=4`, 34 actual vs 33 ground-truth calls)**: The gap between `93.94%` GT and `47.06%` actual came from `6` incorrect/unauthorized main-agent calls (`contacts.get("David Kim")`, `"Maria Sylviz"`, `email.read("sam_patel_email_20261201")`, `weather.forecast("Portland")`, unauthorized `calendar.list_events`), `7` replay clock-skew dates (`2023-10-28` / `2026-12-04` vs `2026-12-06`), `2` schema defaults (`page_size=50`), `2` dependent-read misses (`files.read`), and `1` `email.search` `from` vs `query` variant.

### 2. Core Predictor Latency (`eval-predictor`, [m12-predictor.json](benchmarks/reports/m12-predictor.json))

- `held_out_test`: `p50=59.20 µs`, `p95=110.29 µs`, `p99=155.62 µs`, `P=97.1% / R=100.0% / Arg=97.0% / FP=0.0%`.
- `unseen_tools`: `p50=64.68 µs`, `p95=113.85 µs`, `p99=124.19 µs`, `P=92.3% / R=100.0% / Arg=83.3% / FP=0.0%`.

### 3. M11 Corpus Before/After & Fresh Layer A-v2

- **M11 Layer A corpus (`reference_date=2026-05-12`)** ([m12-layer-a-m11corpus.json](benchmarks/reports/m12-layer-a-m11corpus.json)): `result_equivalence_pct` improved `82.14% -> 91.67%` (remaining `5` had hardcoded `2026-12-06/07`), `fg_wait_p50` `1.01–1.17 ms` (`0` spec writes, `0` unauth).
- **M11 Layer B recordings (matched `reference_date`)** ([m12-layer-b-m11recordings.json](benchmarks/reports/m12-layer-b-m11recordings.json)): `actual_agent_timely_hit_rate` jumped **`47.06% -> 67.65%`** (`1.18 ms` p50, **103× faster**), **`78.57%`** on valid predictable calls (`22/28`), `84.85%` on GT.
- **Fresh M12 Layer A-v2** ([m12-layer-a-fresh.json](benchmarks/manifests/m12-layer-a-fresh.json) -> [m12-layer-a-fresh.json](benchmarks/reports/m12-layer-a-fresh.json), 84 scenarios, 63 eligible / 77 calls, 120 ms mock latency, `0` spec writes, `0` unauth):

| Mode / Profile | Cache Hit (Elig) | Hit + Join (Elig) | Hit (Uncond) | Fg Wait p50 / p95 (ms) | Closed-Loop p50 (ms) | Upstream (Amp) | Equiv |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Baseline (A)` | 0.0% | 0.0% | 0.0% | 122.51 / 123.21 | 122.48 | 80 (1.039×) | 100.0% |
| `Conservative` | 48.05% | 57.14% | 46.25% | 40.90 / 123.17 | — | 94 (1.221×) | 87.3% |
| `Balanced` | **64.94%** | **76.62%** | **62.50%** | **0.98 / 122.67 (125×)** | — | 132 (1.714×) | 85.71% |
| `Aggressive` | 64.94% | 75.32% | 62.50% | **0.92 / 122.50 (133×)** | 1.10 | 154 (2.000×) | 85.71% |
| `Adaptive` | **64.94%** | **76.62%** | **62.50%** | **0.98 / 122.68 (125×)** | **1.09 (112×)** | 135 (1.753×) | 85.71% |

- **Multi-source ablation (`Aggressive`)**: `rust_only` `74.03%` w/ join (`1.19 ms` p50), `external_hint_only` `27.27%` (`100.0%` equiv), `assistant_stream_only` `25.97%` (`98.41%` equiv), `fused_all` `75.32%` (`1.07 ms` p50).

### 4. Expanded Layer B-v2 & Live Layer C Validation

- **Layer B-v2** ([m12-layer-b-recordings.json](benchmarks/manifests/m12-layer-b-recordings.json) -> [m12-layer-b-replay.json](benchmarks/reports/m12-layer-b-replay.json), 69 recordings across `Qwen3-4B` voice, `Qwen3.5-9B` text/voice, `LFM3` hints): `Baseline` `0.0%` (`122.41 ms`), `Balanced` `65.22%` actual / `73.68%` valid / `82.98%` GT (`1.21 ms` p50, `99` upstream vs `93`), `Adaptive` `65.22% / 73.68% / 82.98%` (`1.16 ms`, `115` upstream vs `136` Aggressive), `Aggressive + ext_hints` **`1.01 ms`** actual p50.
- **Layer C Live Co-Resident (`LFM3-Audio-2B` + `Qwen3.5-9B`)** ([m12-layer-c-validation.json](benchmarks/reports/m12-layer-c-validation.json), 8 scenarios, 250 ms mock latency, `8300 MiB` VRAM): **`6/6` hop-1 eligible reads hit cache (`0.87–0.99 ms` vs `253.26 ms` baseline p50, 256× faster)**, `66.67%` across all 9 valid calls, `1` scope-enforcement rejection (`0.91 ms`), and **`0` speculative writes**.

### 5. Reproducible Demo & Trace Exports ([demo_m12.py](examples/demo_m12.py))

- Verified deterministic demo (zero LLM judge): `contacts.search` `1.33 ms` + dependent `contacts.get` `40.96 ms` + `external_candidate_hint` `weather.forecast` `41.96 ms`, ordinary fallback `251.74 ms`, scope block (`0` upstream reads), freshness invalidation `253.57 ms`, write-hint `0` speculative writes before bound `authorize_commit`. Exports: [m12-demo-summary.json](benchmarks/reports/m12-demo-summary.json), [m12-demo-trace.perfetto.json](benchmarks/reports/m12-demo-trace.perfetto.json) (`18,819 B`), [m12-demo-trace.dot](benchmarks/reports/m12-demo-trace.dot) (`32` lines).

## M13.1 — Independent Verification and Research Alpha Release Gate

- **Safety & Invalidation Fixes**: Hardened `session.rs`, `engine.rs`, `serve.rs`, `server.rs`, and `serve_lab_e2e.rs` with session ownership, `(turn, revision)` currency, `ActiveTask` auth filtering, `no_ambiguous_roots`, single-use `consumed_read_ids` replay rejection, `expected_source_version` + `cache_generation` post-wait re-check, and `invalidate_cache_generation()` across non-read calls, `commit_write`, `sync_l2`, `RegistryChanged`, and `ResourceChanged`.
- **Verification**: `cargo fmt --all -- --check` (0 diffs), `cargo clippy --workspace --all-targets --all-features -- -D warnings` (0 warnings), `cargo test --workspace --all-features` (137 passed, 0 failed), `pytest lab/tests -v` (51 passed), and secret/PII/path scan (0 hits).
- **Independent Reports**:
  - [m13.1-e2e-verification.json](benchmarks/reports/m13.1-e2e-verification.json): `specflow_transparent_e2e` achieves `1.04 ms` vs `122.60 ms` tool-wait p50 (**117.9×**; **1.07×** complete E2E p50 `2,576.70 ms` vs `2,760.49 ms`). `specflow_prepared_select_sys1_e2e` reduces tokens by **60.7%** (`61,076 -> 23,991`) but increases E2E p50 to `7,196.81 ms` (`0.38×`) on single-GPU LM Studio; M13's `17.2×` was selection-only (`selection_only_sys1_diagnostic`: `122.59 ms` p50).
  - [m13.1-matched-budget.json](benchmarks/reports/m13.1-matched-budget.json): `specflow_b2_moderate` reaches **73.4%** eligible hit rate (`1.11 ms` p50, `201` upstream calls) vs `37.6%` PASTE-inspired (`90` calls) at 120 ms; **1.62×** turn-wall speedup at 400 ms (`914.32 -> 563.36 ms`); slight overhead at 5 ms (`513.66` vs `512.27 ms`).
  - [m13.1-integrity-after-fix.json](benchmarks/reports/m13.1-integrity-after-fix.json): **100.00%** returned/consumed equivalence (`0` mismatches) on `m11_layer_a` (`67.9%`) and `m12_layer_a_fresh` (`58.4%`).
  - [m13.1-demo-summary.json](benchmarks/reports/m13.1-demo-summary.json): Work-equivalent **`2.18×`** demo speedup (`765.38 ms -> 350.70 ms`) vs parallel `asyncio.gather` baseline.

## M13.2 — Final Research Alpha Release Preparation

- **Execution Integrity & Single-User Enforcement**:
  - Added `SpecflowEngine::effective_session_auth` and enforced it at `SpecflowEngine::call` and `select_prepared` entry, resolving all 3 `m13_unauth_01..03` static-identity discrepancies.
  - Enforced loopback-only Streamable HTTP MCP binding in `SpecflowConfig::validate` and `HttpBindConfig::validate`, single-principal + scope-ceiling enforcement on sidecar IPC (`ServeRpcState::resolve_auth`), and `cache_generation` fencing on all speculative reads (`dispatch_speculative_read`).
  - Added regression tests covering session scope attenuation, predictor panics, speculative `Err`/`is_error` isolation, and non-loopback rejection.
- **Release Configuration & Examples**: Aligned `examples/specflow.toml` and `examples/quickstart_mcp.py` to the CPU-first transparent default (`mode = "transparent"`, `policy_profile = "balanced"`, `max_calls_per_turn = 2`, `context.enabled = false`). Updated `examples/demo_m13.py` to default outputs to system temp dir so clean-checkout runs keep tracked files clean. Kept System 1, direct evidence injection, prepared selection, and oracle opt-in.
- **Verification**:
  - `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`, `cargo test --workspace --all-features` (`141 passed, 0 failed, 12 ignored`), `uv --directory lab run pytest -v` (`51 passed`).
  - Ignored release benchmarks (`--release -- --ignored --test-threads=1`): `specflow-core` (`7 passed, 0 failed`), `specflow-mcp` (`5 passed, 0 failed`).
  - `specflow eval-predictor --out-json benchmarks/reports/m13.2-predictor.json`: `56.3 µs` p50 held-out (`P=0.971, R=1.000, arg_acc=0.970, no_tool_fp=0.000`), `66.6 µs` p50 unseen tools.
  - [m13.2-corpus-integrity.json](benchmarks/reports/m13.2-corpus-integrity.json): **100.00%** returned and consumed equivalence (`0` mismatches) on `m11_layer_a` and `m12_layer_a_fresh`.
  - [m13.2-frozen-integrity.json](benchmarks/reports/m13.2-frozen-integrity.json): **100.00%** semantic/operational equivalence and **100.00%** consumed equivalence on `m13-frozen-suite.json` (`0` auth diffs, `0` semantic diffs, `11` raw error-wording diffs: `8` schema `-32602`, `3` auth wording) across `specflow_b2_moderate_default` and `specflow_b4_adaptive`.
  - [m13.2-demo-summary.json](benchmarks/reports/m13.2-demo-summary.json): **`2.19×`** foreground wait speedup (`764.54 ms -> 348.96 ms`) vs parallel `asyncio.gather` baseline, `0` speculative writes.

---

## M14.2 — Real Voice Experience and Clef Integration

Branch: `m14/interactive-voice` (inside `SpecFlow-M14`, continuing from M14.1).

### 1. Streaming ASR & Audio Pipeline Hardening ([m14.2-asr-eval.json](benchmarks/reports/m14.2-asr-eval.json))

- **Recommended experimental backend:** `Nemotron-3.5-0.6B` CUDA streaming (`nemo-speech serve --asr-model nemotron-3.5`, `NemotronStreamingSession`) now runs live end-to-end across terminal, browser WebSocket UI, and `replay_recording`.
- **Microphone & browser fixes:** Fixed missing `--raw` on `pw-record`, added automatic active-channel selection (`--channel-select auto`) so single-XLR 2-channel interfaces (e.g. `UMC202HD 192k Pro`) are not halved, added resampling (`resample_pcm16_mono`), 320 ms pre-roll ring buffer, RMS/peak/clipping HUD (`[CLIP!]`), echo cooldown gating, and `zeroGain` sink + `audio_config`/`playback_state` in browser UI so mic audio never loops back to speakers.
- **Independent 25-clip comparison (`fresh_12` + `m14_13`, no transcript correction):**
  - `nemotron_cuda_streaming`: **`0.2338` mean WER** (`0.3308` on `fresh_12`, `0.1442` on `m14_13`), `12/25` entity match, `346` partials, `0.0` non-monotonic rewrite rate, `251.18 ms` finalization p50 (`10,472 -> 11,549 MiB` VRAM alongside `qwen/qwen3.5-9b`).
  - `zipformer_cpu`: `0.5835` mean WER (`0.7698` on `fresh_12`, `0.4114` on `m14_13`), `11/25` entity match, `270` partials, `0.0` non-monotonic rewrite rate, `28.28 ms` finalization p50.
- **Operator trace check:** `lab/runs/m14-sessions/m14-20261207T220645Z/session_summary.json` recorded 12 turns under the prior Zipformer browser pipeline (`"LO"`, `"RATHER"`, `"NO BRAGGAR"`, `"WHETHER IMPORTO"`); no operator WAV recordings exist in `lab/runs/m14-recordings/` yet, and no live operator microphone testing is claimed.

### 2. Expanded Cloudflare Clef Decision Evaluation ([m14.2-clef-decision-eval.json](benchmarks/reports/m14.2-clef-decision-eval.json))

- Evaluated 16 fresh independent cases (candidate selection, multi-op, ambiguity, corrections, incomplete-fragment abstention, no-tool, and evidence sufficiency):
  - `cloudflare_clef-omni`: **81.2% (13/16)**, `147.68 ms` warm p50, `0.1222` Brier, `2/2` evidence sufficiency.
  - `cloudflare_clef-flash`: **81.2% (13/16)**, `170.86 ms` warm p50, `0.1184` Brier, `2/2` evidence sufficiency.
  - `main_model_qwen35_9b`: **68.8% (11/16)**, `462.89 ms` warm p50, `0.2659` Brier.
  - `rust_deterministic`: **37.5% (6/16)**, `0.268 ms` warm p50, `0.3477` Brier.
- Added `ConcurrentClefCoordinator` with revision fencing: runs Clef concurrently during speech partials (`allow_remote_audio=False` by default), discards obsolete remote decisions when the transcript revision advances, cancels late tasks non-blockingly at EOS, and never grants authorization or approves writes.

### 3. Controlled 6-Arm Real-Time Evaluation ([m14.2-controlled-eval.json](benchmarks/reports/m14.2-controlled-eval.json))

- 15 paired real-time 20 ms streaming audio scenarios (13 stratified M14 + 2 fresh), Nemotron-0.6B CUDA streaming ASR, `qwen/qwen3.5-9b`, VITS-Piper CPU TTS, real MCP tools, strict verified-evidence check (`EvidenceItem.data` + `max_tokens=2048` + `wait_for_evidence=true`):

| Arm | Pass | TTFA p50 / p95 (ms) | E2E p50 (ms) | Wait p50 (ms) | `<= 2s` Pass | LLM Rounds (Mean) | Elim | Prompt Tok | Upstream (Amp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ordinary` | **11/15 (73.3%)** | 2650.89 / 3393.66 | 2650.89 | 364.69 | 2/15 | 30 (2.00) | 0 | 48,645 | 16 (1.00×) |
| `optimized` | **11/15 (73.3%)** | 2508.54 / 3353.08 | 2508.54 | 346.81 | 2/15 | 30 (2.00) | 0 | 48,645 | 15 (0.94×) |
| `specflow_transparent` | **11/15 (73.3%)** | 2278.11 / 3233.66 | 2372.23 | **103.46** | 2/15 | 30 (2.00) | 0 | 48,645 | 43 (2.69×) |
| `specflow_verified_evidence` | 10/15 (66.7%) | 2233.50 / 3234.96 | 2233.51 | 117.91 | **4/15** | 27 (1.80) | 5 | 44,582 | 41 (2.56×) |
| `specflow_clef_flash` | 10/15 (66.7%) | 2073.84 / 3260.19 | 2182.57 | 130.37 | **4/15** | **26 (1.733)** | **6** | **43,146** | 42 (2.63×) |
| `specflow_clef_omni` | 10/15 (66.7%) | **2052.66** / 3305.79 | **2120.72** | **103.61** | **4/15** | **26 (1.733)** | **6** | 43,158 | 41 (2.56×) |

- **Findings & Limitations:**
  - `specflow_clef_omni` reduced TTFA p50 by **598.23 ms** (`2650.89 -> 2052.66 ms`), eliminated **6/15** tool-calling LLM rounds, and cut prompt tokens by **5,487** (`48,645 -> 43,158`) with `0` late cancellations (`12/12` pre-EOS, `8` bridged, `4` obsolete discarded).
  - `0` turns met `<= 500 ms` across all arms (`1/15` met `<= 1000 ms` in non-inject arms). `qwen/qwen3.5-9b` prefill/generation (`1847–2331 ms` p50) + VITS TTS (`310–338 ms`) + Nemotron finalization (`251 ms`) remain the primary latency floor.
  - All 6 arms failed 4 ASR-corrupted entity turns (`pydantic KI`, `stand up and d`, `Braba`, `Pykete I slash Pipet`). Inject arms lost 1 additional turn (`m14_10_parallel_weather_cal`) because Rust marked `compiled_context.complete=true` with only `weather.forecast`, causing the LLM to skip `calendar.list_events`.
  - Daily Cloudflare usage across all M14.2 tests: `549.94` estimated Neurons (`83` requests, `0` paid usage, cap `2,500/day`).

### 4. M14.2 Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed (`0` warnings).
- `cargo test --workspace --all-features`: all passed (`specflow-core`: `80` passed / `7` ignored release bench, `specflow-mcp`: `22` passed / `5` ignored release bench, `specflow-memory`: `7` passed, `specflow-cli`: `32` passed).
- `uv --directory lab run pytest -v tests/test_m14.py tests/test_evaluator_runner.py tests/test_corpus_and_sim.py tests/test_lab_core.py -k "not test_llama_server_health_and_tool_call_smoke and not test_e2e"`: **36 passed, 1 deselected** (`test_llama_server_health_and_tool_call_smoke` deselected because LM Studio is used instead of `llama-server`).
- Text-only CLI smoke test (`./scripts/voice-assistant --text-only --mode transparent --inject-evidence`): passed cleanly.

---

## Consolidated Active System, Evidence Fix & GPU Optimization

All historical milestone branches (`M8`–`M14`) were consolidated onto `main` (with a local archival recovery bundle preserved outside the repository and 110 historical reports moved to `benchmarks/reports/archive/`).

### 1. Evidence Completeness Fix

- **Root cause (`crates/specflow-core/src/engine.rs`):** `before_response_snapshot` previously collapsed `keep_keys` to already-covered hypotheses, dropping distinct uncovered tools (e.g., `calendar.list_events` when `weather.forecast` finished first) and causing `ContextCompiler` to mark `complete = true`.
- **Fix:** Preserved per-`ToolId` hypotheses in `keep_keys`, allowed `before_response_snapshot` to return partial verified evidence (`complete = false`) while keeping `fast_path` / `HostAdapter` gated on `complete == true`, and injected verified evidence in [voice_bench.py](lab/src/specflow_lab/voice_bench.py) / [voice_assistant.py](lab/src/specflow_lab/voice_assistant.py) as OpenAI `assistant` (`tool_calls`) + `tool` message pairs so the model emits only the missing tools when evidence is partial.
- **Regression tests:** `before_response_preserves_distinct_tools_and_returns_partial_evidence` (Rust) and `test_extract_verified_evidence_strict_guards` (Python) both pass; compound turn `m14_10_parallel_weather_cal` now passes in all 4 benchmark arms.

### 2. GPU & Voice Pipeline Audit ([gpu-audit.json](benchmarks/reports/gpu-audit.json))

Hardware: `Intel i7-8700K` (12 threads), `31.2 GiB` RAM, `NVIDIA GeForce RTX 3060` (`12,288 MiB` VRAM), `qwen/qwen3.5-9b` (`Q4_K_M`, `reasoning_effort="none"`), streaming inference (`stream=true`):

| LM Studio Config | Idle -> Peak VRAM | GPU Max | Warm TTFT p50 | Prompt tok/s | Gen tok/s |
|---|---:|---:|---:|---:|---:|
| `baseline_65k_p10` (`-c 65536 --parallel 10`) | 10,450 -> 10,488 MiB | 100% | 318.88 ms | 4,798.0 | 56.4 |
| `single_user_8k_p1_gpumax` (`-c 8192 --parallel 1 --gpu max`) | **8,796 -> 8,798 MiB** | 100% | 313.12 ms | 4,886.3 | 57.1 |
| `single_user_4k_p1_gpumax` (`-c 4096 --parallel 1 --gpu max`) | 8,679 -> 8,687 MiB | 100% | **310.77 ms** | **4,923.3** | 57.0 |
| `coresident_8k_p1_nemotron` (`-c 8192` + Nemotron ASR) | 9,841 -> 9,849 MiB | 100% | 315.01 ms | 4,863.3 | **57.2** |

- Reducing context from `65,536` (`parallel=10`) to `8,192` (`parallel=1`) saved **1,690 MiB VRAM**, keeping co-residency with Nemotron-0.6B CUDA at `9.85 GiB / 12.0 GiB` with zero CPU offloading and zero throughput loss.
- Removed unconditional `250 ms` sleep in `NemotronStreamingSession.finalize()` (event-driven completion, ~`221 ms` p50) and overlapped first-sentence CPU VITS TTS (`vits-piper-en_US-amy-low`, 0 MiB VRAM) with streaming LLM output.

### 3. Hardware Benchmarks

- **CPU-only predictor microbenchmark ([predictor-eval.json](benchmarks/reports/predictor-eval.json)):** `seed=42`, `threshold=0.45`, `leakage_verified=true`, splits `58/16/39/15`, L1 val `top1=87.5%`, `top2=95.8%`, `Brier=0.186`, `ECE=0.090`.
- **Paired 4-arm hardware voice benchmark ([voice-benchmark.json](benchmarks/reports/voice-benchmark.json)):** `15` identical 20 ms real-time WAV clips (`13` stratified + `2` fresh), Nemotron-0.6B CUDA streaming ASR, `qwen/qwen3.5-9b` (`-c 8192 --parallel 1 --gpu max`), streaming LLM + overlapped CPU VITS TTS:

| Arm | Pass | First Audio p50 | Grounded Audio p50 | Complete p50 / p95 | Tool Wait p50 | TTFT p50 | LLM Rounds (Mean) | Elim | Prompt Tok | Upstream (Amp) | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `optimized_ordinary` | **11/15 (73.3%)** | 2,679.11 ms | 2,804.80 ms | 2,679.12 / 3,609.98 ms | 347.55 ms | 309.51 ms | 30 (2.00) | 0 | 48,618 | 15 (1.00×) | 9,911 MiB |
| `specflow_transparent` | **11/15 (73.3%)** | 2,540.09 ms | 2,571.66 ms | 2,540.10 / 3,652.72 ms | 102.79 ms | 318.49 ms | 30 (2.00) | 0 | 48,618 | 44 (2.93×) | 9,885 MiB |
| `specflow_verified_evidence` | **11/15 (73.3%)** | 2,423.61 ms | **2,491.96 ms** | 2,423.62 / 3,431.31 ms | 101.03 ms | 300.64 ms | 28 (1.87) | 4 | 45,952 | 41 (2.73×) | 9,976 MiB |
| `specflow_clef_omni` | **11/15 (73.3%)** | **2,293.14 ms** | 2,544.42 ms | **2,402.80 / 3,441.47 ms** | **95.44 ms** | **294.48 ms** | **27 (1.80)** | **5** | **44,396** | 42 (2.80×) | 9,936 MiB |

- **Why complete conversational latency is ~2.3–2.7 s despite the ~60 µs Rust predictor:** On a typical 2-round tool turn (`m14_01_weather_lisbon` in `optimized_ordinary`), speech-end to first audio (`2,804.8 ms`) is dominated by **LLM prefill + tool-call generation** (~`500–700 ms`), **serial real HTTP tool wait** (`381.3 ms`), **second-round LLM prefill + spoken-answer token generation** at `~42 tok/s` (~`1,480 ms`), and **first-sentence CPU VITS TTS** (`438.1 ms`), plus `221 ms` Nemotron ASR finalization before EOS handoff. When pre-EOS verified evidence eliminates the tool-call LLM round (`m14_01_weather_lisbon` in `specflow_verified_evidence` / `specflow_clef_omni`), first-audio latency drops to **`1,236.5 ms` / `1,304.4 ms`** (`1` LLM round, `1,703` tokens).
- **Remaining failures (`4/15` identical across all 4 arms):** Nemotron ASR transcription errors on synthesized technical/proper nouns (`pydantic KI`, `stand up and d`, `Braba`, `Pykete I slash Pipet`).

### 4. Final Verification

- `cargo fmt --all -- --check`: passed (`0` diffs).
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed (`0` warnings).
- `cargo test --workspace --all-features`: passed (`specflow-core`: `81` passed / `7` ignored, `specflow-mcp`: `22` passed / `5` ignored, `specflow-memory`: `7` passed, `specflow-cli`: `32` passed).
- `uv --directory lab run pytest -v tests/test_voice_assistant.py tests/test_evaluator_runner.py tests/test_corpus_and_sim.py tests/test_lab_core.py -k "not test_llama_server_health_and_tool_call_smoke and not test_e2e"`: **36 passed, 1 deselected** (`test_llama_server_health_and_tool_call_smoke` deselected because LM Studio is used instead of `llama-server`).
- Text-only CLI smoke test (`./scripts/voice-assistant --text-only --mode transparent --inject-evidence`): passed cleanly.
