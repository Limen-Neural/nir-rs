# CLAUDE.md

@AGENTS.md

Companion entrypoint for Claude Code and similar agents. [AGENTS.md](AGENTS.md)
is authoritative for repository constraints, code style, PR scope, and the full
quality bar. Read it before editing code or workflows.

## Release-sensitive commands

- Use Rust **1.99.0** for dev/CI ([`rust-toolchain.toml`](rust-toolchain.toml),
  CI jobs other than `msrv`, development images). `package.rust-version` is the
  measured minimum supported Rust version (MSRV) floor and may be lower than
  the dev pin — keep `rust-version <= toolchain channel`; the `msrv` CI job
  verifies the floor from `Cargo.toml`.
- Preserve the Rust 2024 edition and a default build free of native/system
  library dependencies. The `hdf5` feature stays opt-in, with system and static
  test paths maintained.
- For relevant Rust or CI work, run `cargo fmt --check`.
- Run `cargo test --locked`.
- Run `cargo test --locked --features serde`.
- Run `cargo clippy --all-targets --all-features -- -D warnings`.
- Run `cargo test --all-features`.
- Run `RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features`.
  See [REVIEW.md](REVIEW.md) for the local checklist.
- Package work runs with `--locked`. The semver gate compares the candidate with
  the latest published crates.io API, currently `0.4.5`, for default, Serde,
  and HDF5 feature configurations. Keep `--release-type patch` on all three
  to prevent 0.5.0 version inference from skipping compatibility lints.
- `0.5.0` is unreleased. Keep public installation snippets on published
  `0.4.5`. Document the HDF5 conversion change separately. Do not publish, tag, merge, or use
  `--allow-dirty` without explicit authorization.

## Coverage integrations

[`.github/coverage-integrations.md`](.github/coverage-integrations.md) records
how Codecov organization-token and Codacy coverage uploads are enabled. Do not add provider
tokens to repository files, logs, or pull-request text.
