# SpecFlow Research Alpha — Release Checklist

## 1. Secret, PII, and Path Audit
- **Automated scan**: Verified (`0` API keys, private keys, tokens, `/home/` absolute paths, or unrelated project names across tracked release files in `m13.2/research-alpha`).
- **Mock identities**: All emails/domains in manifests and examples use synthetic `.example` addresses.

## 2. Dependency and License Audit
- **Rust (`cargo metadata --format-version 1`)**: 0 GPL/AGPL-only dependencies (`r-efi` is triple-licensed `MIT OR Apache-2.0 OR LGPL-2.1-or-later`; `MIT`/`Apache-2.0` applies).
- **Python (`lab/.venv`)**: 0 GPL/AGPL-only dependencies.
- **External baselines**: Benchmark non-SpecFlow baselines (`ordinary`, `exact_cache_coalesce`, `conventional_parallel`, `history_ngram`, `paste_inspired`) in `benchmarks/suite/` are clean-room algorithmic reimplementations, distinct from third-party repositories. No third-party source code is copied into this repository. See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## 3. Dataset Redistribution Review
- Primary M11–M13 evaluation manifests (`m11-layer-a-corpus.json`, `m12-layer-a-fresh.json`, `m13-frozen-suite.json`) are synthetic tool-use scenarios or locally recorded mock-server traces.
- **CC-BY-4.0 dataset references**: Historical manifests [`benchmarks/manifests/m11-audiofc-subset-40.json`](../benchmarks/manifests/m11-audiofc-subset-40.json) (`LiquidAI/audio-fc@v1.0`) and [`benchmarks/manifests/m8.1-natural-slurp.json`](../benchmarks/manifests/m8.1-natural-slurp.json) (`marcel-gohsen/slurp`) reference `CC-BY-4.0` datasets. Attribution is documented in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).

## 4. Name Availability Investigation & Recommendation (Live Checked 2026-12-07)

| Candidate | `crates.io` | `PyPI` | `npm` | GitHub Repos (`in:name`) | Conflict Assessment |
|---|---|---|---|---:|---|
| `specflow` | Available (`404`) | **TAKEN** | Available (`404`) | 3,630+ | **Blocked**: Legacy .NET `SpecFlow` trademark, `Lzy-dot/SpecFlow` (ICML 2026), `specstoryai/specflow`, PyPI collision |
| `specproxy` | Available (`404`) | Available (`404`) | Available (`404`) | 0 | **Lowest risk**: Descriptive technical name, zero registry or GitHub collisions |
| `anteflow` | Available (`404`) | Available (`404`) | Available (`404`) | 0 | **Low risk**: Available everywhere; minor phonetic proximity to `fang503/antflow` (AI agent platform) |
| `pretool` | Available (`404`) | Available (`404`) | Available (`404`) | 30 | **Avoid**: Collides with `Einic/pretool`, `octacity-org/PreToolkit`, and `PreToolUse` hook terminology |
| `specprefetch` | Available (`404`) | Available (`404`) | Available (`404`) | 1 | **Minor collision**: `wei390/SpecPrefetch` |
| `ahead-mcp` | Available (`404`) | Available (`404`) | Available (`404`) | 2 | **Narrow**: Overly MCP-specific (`ahead-labs-open-source/mcp-*`) |

- **Recommendation**: Adopt **`SpecProxy`** (`specproxy`, lowest conflict risk across registries and AI tooling) or **`AnteFlow`** (`anteflow`, if concise branding is preferred and phonetic proximity to `AntFlow` is acceptable). Avoid `SpecFlow` and `PreTool`.
- **Operator action required**: No rename has been applied without approval.

## 5. Publication Checklist (Operator Gates Before Any Public Push/Release)
- [ ] Approve target project/crate/package name (`SpecProxy` or `AnteFlow`) and apply rename across `Cargo.toml`, `crates/*`, `lab/pyproject.toml`, and docs.
- [ ] Replace placeholder `repository-code` and `authors` in `CITATION.cff` with the final public repository URL and author list.
- [ ] Confirm `publish = false` in `Cargo.toml` is lifted only after rename and final `cargo publish --dry-run`.
- [ ] Verify clean-checkout reproduction passes (`cargo fmt`, `cargo test --workspace --all-features`, `specflow doctor`, `specflow eval-predictor`, `quickstart_mcp.py`, `demo_m13.py`) with clean `git status`.
- [ ] Tag release (`v0.1.0-alpha.1`) only after explicit operator approval.

## 6. Pre-Publication Guardrails
- Worktree (`m13.2/research-alpha`) is isolated; `main`, `m13/competitive-publication`, and `m13.1/verification-gate` remain untouched.
- Original `benchmarks/reports/m13-*.json` and `m13.1-*.json` files remain unmodified.
- No public push, registry upload, rename, or paid API spend has been performed.
