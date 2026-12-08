# SpecFlow Technical Report (M13.2 Research Alpha Verification)

## 1. Executive Summary

This report documents the M13.1 independent verification and M13.2 final research-alpha release hardening of SpecFlow Micro. All M13.2 measurements were reproduced on branch `m13.2/research-alpha` after enforcing single-user identity boundaries, per-session scope attenuation on direct MCP `tools/call`, loopback-only HTTP MCP validation, and `cache_generation` fencing across all speculative reads.

Key verified conclusions:
- **CPU-only micro-predictor (`eval-predictor`, 0 VRAM)**: **56.3–56.6 µs** p50 on held-out utterances (`P=0.971, R=1.000, arg_acc=0.970, no_tool_fp=0.000`) and **63.7–66.6 µs** p50 on unseen tool schemas.
- **Execution Integrity (`benchmarks/reports/m13.2-frozen-integrity.json`, `m13.2-corpus-integrity.json`)**:
  - On `m13-frozen-suite.json` (131 scenarios, 120 ms upstream), both `specflow_b2_moderate_default` and `specflow_b4_adaptive` achieve **100.00%** semantic/operational equivalence and **100.00%** consumed speculative equivalence, with **0** authorization discrepancies and **0** semantic/operational discrepancies.
  - On `m11_layer_a` (`67.9%` adaptive hit rate) and `m12_layer_a_fresh` (`58.4%` adaptive hit rate), returned-result and consumed-speculative equivalence remain **100.00%** (`0` mismatches).
- **Live Local LLM End-to-End Verification (`benchmarks/reports/m13.1-e2e-verification.json`)**:
  - `specflow_transparent_e2e` (recommended mode) cuts foreground tool-wait p50 from **122.60 ms** to **1.04 ms** (**117.9×** tool-wait reduction; **123.8×** mean on `single_read`), and complete-task E2E p50 from **2,760.49 ms** to **2,576.70 ms** (**1.07×**) at matched task accuracy (`20/24` tool, `24/24` answer) and ~matched tokens (`61,395` vs `61,076`), using `73` upstream calls vs `27`.
  - **Refuted `17.2×` E2E claim**: M13's `specflow_prepared_select_sys1` benchmark measured operation selection only (`selection_only_sys1_diagnostic`: `122.59 ms` p50, `1,902` tokens) and omitted final answer generation on the main model. When completing the full user-visible task (`specflow_prepared_select_sys1_e2e`), total tokens drop by **60.7%** (`61,076 → 23,991`; **87.8%** on `single_read`), **but complete-task E2E latency increases to `7,196.81 ms` p50 (`0.38×`)** on a single-GPU LM Studio setup due to serial System 1 + main-model inference/swap overhead, and tool accuracy drops from `20/24` to `16/24`.
- **Work-Equivalent Multi-Step Demo (`examples/demo_m13.py`)**: Verified speedup vs a parallel `asyncio.gather` baseline is **`2.18×`** (`765.38 ms → 350.70 ms`, M13.1) / **`2.19×`** (`764.54 ms → 348.96 ms`, M13.2), with `0` speculative writes and automatic post-write cache invalidation.

## 2. Final Claim-Verification Table

| Claim / Metric | Verified Result | Coverage, Upstream Calls & Trade-offs | Verdict |
|---|---|---|---|
| End-to-end System 1 acceleration (`17.2×` in M13) | **`0.38×` complete E2E** (`7,196.81 ms` vs `2,760.49 ms` p50); `22.5×` selection-only (`122.59 ms`) | `16/24` tool_ok (vs `20/24`), `24/24` ans_ok, `68` upstream calls (vs `27`), `-60.7%` tokens | **Refuted as E2E** — omitted main-model answer generation |
| Live-LLM foreground tool-wait reduction | **`117.9×` p50** (`122.60 → 1.04 ms`) across 24 scenarios (`specflow_transparent_e2e`) | `20/24` tool_ok, `24/24` ans_ok, `73` upstream calls (vs `27`), ~matched tokens (`61,395` vs `61,076`) | **Verified** |
| Live-LLM complete-task E2E acceleration | **`1.07×` p50** (`2,760.49 → 2,576.70 ms`) across 24 scenarios (`specflow_transparent_e2e`) | End-to-end LLM generation dominates; tool wait is ~4.4% of ordinary turn | **Verified** |
| Remote-service profile acceleration (`400 ms` upstream) | **`1.62×` turn-wall p50** (`914.32 → 563.36 ms`); tool-wait `402.83 → 51.40 ms` (`specflow_b2_moderate`) | 131 frozen scenarios; `5 ms` local profile loses slightly (`513.66` vs `512.27 ms`) | **Verified** |
| Multi-step demonstration acceleration | **`2.18×`** (`765.38 → 350.70 ms`, M13.1) / **`2.19×`** (`764.54 → 348.96 ms`, M13.2) | Work-equivalent vs parallel `asyncio.gather`; `0` speculative writes | **Verified** |
| CPU-only prediction overhead | **56.3–56.6 µs** p50 held-out; **63.7–66.6 µs** p50 unseen schemas (`0` VRAM) | `P=0.971, R=1.000, arg_acc=0.970, no_tool_fp=0.000` on held-out | **Verified** |
| Result equivalence (`m13-frozen-suite`, 131 calls) | **`100.00%` semantic/operational** (`0` auth diffs, `0` semantic diffs, `100.00%` consumed) | `91.60%` raw wire (`11` error-wording diffs: `8` schema `-32602`, `3` auth wording) | **Verified (M13.2)** |

## 3. Live-LLM Full Component & Token Breakdown (24 Scenarios, `120 ms` Upstream)

Model configuration: `qwen/qwen3.5-9b` (`reasoning_effort="none"`) and `qwen2.5-coder-1.5b-instruct` (`sys1`) via LM Studio (`http://127.0.0.1:1234/v1`). Cohort: `8 single_read`, `4 parallel_reads`, `4 dependent_read`, `3 ambiguous`, `3 no_tool`, `2 write_gating`.

| Mode | E2E p50 (ms) | E2E Mean (ms) | Tool Wait p50 (ms) | Sys1 p50 (ms) | Main Tool p50 (ms) | Final Ans p50 (ms) | Total Tokens (Sys1 / Tool / Ans) | Tool OK | Ans OK | FB | Up |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `ordinary_e2e` | 2,760.49 | 3,358.46 | 122.60 | 0.00 | 954.12 | 1,595.54 | **61,076** (`0 / 29,579 / 31,497`) | 20/24 | 24/24 | 0 | 27 |
| `specflow_transparent_e2e` | **2,576.70** | 3,291.56 | **1.04** | 0.00 | 975.85 | 1,622.02 | **61,395** (`0 / 30,983 / 30,412`) | 20/24 | 24/24 | 0 | 73 |
| `specflow_prepared_select_sys1_e2e` | 7,196.81 | 6,552.54 | 0.00 | 1,884.61 | 0.00 | 5,069.56 | **23,991** (`2,423 / 6,507 / 15,061`) | 16/24 | 24/24 | 7 | 68 |
| `specflow_direct_evidence_e2e` | 2,897.71 | 3,361.79 | 1.32 | 0.00 | 1,079.55 | 1,773.70 | **61,076** (`0 / 29,579 / 31,497`) | 20/24 | 24/24 | 24 | 73 |
| `selection_only_sys1_diagnostic` | 122.59 | 172.71 | 0.00 | 48.81 | 0.00 | 0.00 | **1,902** (`1,902 / 0 / 0`) | 13/24 | 15/24 | 7 | 32 |

- **Negative System 1 finding**: `specflow_prepared_select_sys1_e2e` trades latency (`0.38×`) for tokens (`-60.7%`) and lowers `tool_ok` (`16/24`) because `qwen2.5-coder-1.5b-instruct` missed parallel/dependent reads (`m13_par_01`, `m12_dep_01..03`).
- **Negative direct-evidence finding**: `specflow_direct_evidence_e2e` fell back `24/24` times cleanly to the ordinary tool loop because `deterministic_read_ids` remained empty under default policy + `no_ambiguous_roots` hardening.

## 4. Configured-Cap Comparative Matrix (Unequal Realized Spend)

All non-SpecFlow baselines (`ordinary`, `exact_cache_coalesce`, `conventional_parallel`, `history_ngram`, `paste_inspired`) are **clean-room algorithmic reimplementations** (`baseline_reimpl` / `algorithmic_reimpl`), not verified executions of external third-party repositories. Realized upstream calls and speculative dispatches differ across engines even when per-turn caps are configured equally.

### 120 ms Upstream (131 Frozen Scenarios × 3 Alternating Rounds, `m13.1-matched-budget.json`)

| Engine | Impl Kind | Configured Cap | Elig. Hit | Uncond. Hit | Wait p50 (ms) | Turn p50 (ms) | Up Calls | Spec Dispatches |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `ordinary` | `baseline_reimpl` | `B0_none` | 2.8% | 2.3% | 122.61 | 633.39 | 128 | 0 |
| `exact_cache_coalesce` | `baseline_reimpl` | `B0_cache_only` | 32.1% | 32.8% | 122.19 | 596.25 | 88 | 0 |
| `conventional_parallel` | `baseline_reimpl` | `B0_parallel` | 7.3% | 11.5% | 122.41 | 572.32 | 116 | 0 |
| `history_ngram_b1` | `algorithmic_reimpl` | `B1_tight` | 33.9% | 34.4% | 122.14 | 518.84 | 90 | 4 |
| `paste_inspired_b1` | `algorithmic_reimpl` | `B1_tight` | 37.6% | 37.4% | 122.13 | 512.64 | 90 | 8 |
| `specflow_b1_tight` | `specflow_rust` | `B1_tight` | 48.6% | 48.9% | 121.69 | 512.77 | 139 | 77 |
| `paste_inspired_b2` | `algorithmic_reimpl` | `B2_moderate` | 37.6% | 37.4% | 122.16 | 512.19 | 90 | 8 |
| `specflow_b2_moderate` | `specflow_rust` | `B2_moderate` | **73.4%** | **69.5%** | **1.11** | 512.44 | 201 | 169 |
| `specflow_b4_adaptive` | `specflow_rust` | `B4_adaptive` | 73.4% | 69.5% | 1.16 | 512.46 | 210 | 178 |
| `specflow_prepared_b4` | `specflow_rust` | `B4_adaptive` | 73.4% | 69.5% | **0.99** | 512.29 | 208 | 176 |
| `causal_oracle` | `oracle` | `oracle` | 96.3% | 86.3% | 0.02 | 511.41 | 92 | 77 |

### Latency Tier Sweep (5 ms Local vs 15 ms / 400 ms Remote)

- **5 ms local (SpecFlow loses slightly)**: `specflow_b2_moderate` `turn_p50` **513.66 ms** (`wait_p50` **7.61 ms**) vs `paste_inspired_b2` **512.27 ms** (`wait_p50` **7.04 ms**).
- **15 ms**: `specflow_b4_adaptive` **43.1%** eligible hits vs `paste_inspired_b2` **37.6%** (`104` vs `90` upstream calls).
- **400 ms remote (SpecFlow wins)**: `specflow_b2_moderate` cuts `turn_p50` from **914.32 ms** (`ordinary`) / **912.28 ms** (`paste_inspired_b2`) to **563.36 ms** (**1.62×**), and `wait_p50` from **402.83 ms** to **51.40 ms**.

## 5. M13.2 Execution Integrity & Single-User Hardening

- **Static-identity discrepancies resolved (`m13_unauth_01..03`)**: `SpecflowEngine::effective_session_auth` verifies `(tenant, principal, policy_epoch)` against `SessionState.auth` and monotonically intersects `scopes` on direct MCP `tools/call` and `specflow.select_prepared`. All 3 unauthorized scenarios now fail closed (`0` authorization diffs on `m13-frozen-suite.json`).
- **Discrepancy taxonomy (`benchmarks/reports/m13.2-frozen-integrity.json`, 131 calls)**:
  - `exact_wire_match`: **120 / 131** (`91.60%`)
  - `raw_error_format_diff`: **11 / 131** (`8` local JSON-Schema `-32602` vs upstream `-32602` on `m13_mut_01..04` / `m13_wr_01..04`; `3` gateway `unauthorized` vs `ordinary` client-stub `unauthorized` wording on `m13_unauth_01..03`)
  - `authorization_diff`: **0 / 131**
  - `semantic_or_operational_diff`: **0 / 131** (**100.00%** semantic/operational equivalence)
- **Integrity partitioned independently of prediction success (`specflow_b2_moderate_default`)**:
  - `spec_hit`: `88/88` semantic (`88/88` exact)
  - `spec_miss_or_abstain`: `28/28` semantic (`28/28` exact)
  - `error_or_unauth`: `15/15` semantic (`4/15` exact, `11/15` raw error wording)
- **Code-enforced single-user restrictions**: `SpecflowConfig::validate` and `HttpBindConfig::validate` reject non-loopback HTTP MCP bindings; `ServeRpcState::resolve_auth` rejects cross-principal/cross-tenant/scope-escalated sidecar overrides; `dispatch_speculative_read` fences all speculative reads against `cache_generation`.
