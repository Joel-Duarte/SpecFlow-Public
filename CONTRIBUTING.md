# Contributing

SpecFlow is an educational and experimental research project under the Apache-2.0 license.

## Development Workflow

- Keep the Rust core (`crates/`) CPU-first and free of ML/cloud/voice runtime dependencies.
- Preserve all safety boundaries in [SECURITY.md](SECURITY.md) (zero speculative writes, fail-closed authorization, loopback-only single-user bindings).
- Run checks before opening a pull request:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
uv --directory lab run pytest -v tests/test_voice_assistant.py
```

- Do not commit credentials, `.env` files, personal recordings, or third-party model weights.
