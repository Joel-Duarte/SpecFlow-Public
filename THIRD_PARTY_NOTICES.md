# Third-Party Notices

This repository includes no copied source code from external speculative-execution implementations.

## Competitive Benchmark Baselines

- The `history_ngram` and `paste_inspired` baselines in `benchmarks/suite/verify_m13_1_matched_budget.py` and `benchmarks/suite/baselines.py` are clean-room algorithmic reimplementations inspired by published concepts (`joelvarun/speculative-tools`, MIT; PASTE, arXiv:2603.18897; Speculative Actions, arXiv:2510.04371, Apache-2.0). They are explicitly labeled `algorithmic_reimpl` in benchmark outputs and are not measurements of third-party codebases.

## Dataset Attribution (`CC-BY-4.0`)

- Historical experiments referenced `LiquidAI/audio-fc@v1.0` (`CC-BY-4.0`) and `marcel-gohsen/slurp` (`CC-BY-4.0`). Third-party dataset utterance manifests are excluded from the public repository snapshot to avoid unnecessary redistribution.

## Rust Workspace Dependencies

- **Copyleft check (`cargo metadata --format-version 1`)**: 0 GPL/AGPL-only crates (`r-efi` is triple-licensed `MIT OR Apache-2.0 OR LGPL-2.1-or-later`; `MIT`/`Apache-2.0` applies).
- **Primary license breakdown**: `MIT OR Apache-2.0` / `Apache-2.0 OR MIT` / `MIT/Apache-2.0` (189), `MIT` (62), `Unicode-3.0` (18), `Apache-2.0` (8), `Unlicense OR MIT` (6), `Apache-2.0 OR ISC OR MIT` (3), `Apache-2.0 WITH LLVM-exception OR Apache-2.0 OR MIT` (3).

## Python Lab & Benchmark Dependencies

- **Total installed distributions (`lab/.venv`)**: 118
- **Copyleft check**: 0 GPL/AGPL-only packages.
