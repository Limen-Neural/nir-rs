# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html)
for the **0.x** series as described under [Versioning](#versioning) below.

## [Unreleased]

### Breaking changes for 0.5.0

- With the `hdf5` feature, `NirError` converts errors from `hdf5-metno`
  0.15. Callers using `?` directly on HDF5 operations must update their
  direct dependency to 0.15.5 or later within 0.15. The 0.14 error type
  is distinct. NIR wire names and file layouts are unchanged.

### Security

- Require `hdf5-metno` 0.15.5 for optional HDF5 I/O and the Python oracle
  to address [RUSTSEC-2026-0719](https://rustsec.org/advisories/RUSTSEC-2026-0719.html).

### Added

- Opt-in type/shape checking aligned with Python `NIRGraph` (LIM-1313):
  `NirGraph::infer_types`, `check_types`, and the explicit, atomic
  `infer_and_repair`; `InferredTypes` / `NodeTypes` / `ImplicitPort` /
  `Shape`; `NirError::TypeCheck(Box<TypeError>)` and `TypeError`;
  `ReadOptions::check_types` / `with_check_types`. Default `read`,
  `validate_structure`, and the writer are unchanged. The checker never
  mutates the graph; only `infer_and_repair` inserts `Input`/`Output`.

- Three pinned Python NIR 1.0.8 fixtures broaden reference-writer coverage to
  Scale, Delay, Threshold, I, LI, CubaLI, Conv1d with symbolic padding, and
  AvgPool2d (LIM-1324). Rust tests load and round-trip the vendored bytes
  without Python or downloads.

### Changed

- `package.rust-version` lowered **1.99.0 → 1.88.0**, the measured MSRV floor
  (let-chains in `src/io/` require 1.88; 1.85 fails). The dev/CI pin stays at
  **1.99.0** — `rust-version` and `rust-toolchain.toml` are no longer required
  to match; the invariant is `rust-version <= toolchain channel` (#70).
- New `msrv` CI job reads `rust-version` from `Cargo.toml` and runs
  `cargo check`/`cargo test` on it for default and `serde` features. The
  `hdf5` feature remains on the dev pin (native libhdf5; floor set by
  `hdf5-metno`).
- Pin-rule docs updated in AGENTS.md, CLAUDE.md, README.md, REVIEW.md, and
  COMPATIBILITY.md.

## [0.4.5] - 2026-10-08

### Added

- Synfire registry compatibility baseline (milestone v0.4.5): five pinned,
  checksummed `.nir` fixtures vendored offline under `tests/fixtures/synfire/`
  with a provenance `MANIFEST.toml`, `LICENSE-Synfire` notice, and
  `tests/synfire_fixture_checksums.rs`, `tests/synfire_fixture_attribution.rs`,
  and `tests/hdf5_synfire.rs` (#43 / LIM-1085). CI never contacts the registry.

### Fixed

- Reject HDF5 dataset filters other than gzip/deflate, shuffle, and Fletcher32
  before decoding, including version and metadata datasets (LIM-1310).
- Check dataset extent products and decoded allocation sizes before HDF5 reads,
  preventing overflow on hostile shapes in both bounded and unbounded reads
  (PR #59 / LIM-1307).
- Truncate fuzz-generated HDF5 link names at UTF-8 character boundaries
  (PR #60).

### Changed

- Toolchain pin raised **1.98.1 → 1.99.0** in lockstep (`rust-toolchain.toml`,
  `package.rust-version`, CI/package/coverage workflows, `rust:1.99.0-bookworm`
  Cursor/devcontainer image, docs) (LIM-1512).
- Keep HDF5 interoperability validation in native CI across Linux, macOS, and
  Windows, including the separate hermetic static-HDF5 job.
- Compare the public API against published crates.io 0.4.4 in the package
  workflow, including the HDF5 feature.
- Document resource limits for untrusted `.nir` files and the native libhdf5
  version risk without changing the default read API (LIM-1308, LIM-1309).

### Removed

- Retire the root release image, Docker Hub/GHCR publication workflow, registry
  credentials, and public image documentation (PR #58). `nir-rs` is distributed
  as a Rust crate through crates.io; editor-specific development containers remain.

## [0.4.4] - 2026-09-16

### Added

- Public `NirGraph::MAX_NESTING_DEPTH` bound for in-memory structural validation
  of nested `NirNode::Graph` subgraphs (LIM-1238).
- Hugging Face SNN → NIR load/inspect corpus: two checksummed fixtures converted
  from pinned NeuroCUDA Hub checkpoints with upstream `nir` 1.0.8, plus
  `tests/hdf5_huggingface.rs` (#44 / LIM-1086). The Synfire registry corpus is
  vendored separately under `tests/fixtures/synfire/` (#43 / LIM-1085).
- Opt-in `NirNode::validate_parameters` / `NirGraph::validate_parameters` for
  local convolution and pooling invariants, with typed `ParameterError` /
  `NirError::InvalidNodeParameters`. HDF5 reads stay permissive; the default
  writer does not run these checks (LIM-1239).
- `ReadOptions` node / edge / nested-graph count budgets (`max_nodes`,
  `max_edges`, `max_nested_graphs`) charged globally before collections are
  materialized, with `NirError::ReadCountLimitExceeded` identifying the
  exhausted resource and graph path (LIM-1237). Defaults stay unbounded.
- Opt-in `io::VersionPolicy` on `ReadOptions` for HDF5 reads (LIM-1240):
  default remains permissive; `RequirePresent` and `CompatibleMajor`
  (caller-supplied majors) validate `/version` before the graph body is
  decoded. Failures are `NirError::IncompatibleVersion`.

### Changed

- `NirGraph::validate_structure` walks nested subgraphs on a heap-allocated
  work list instead of recursing, so process-stack usage no longer grows with
  nesting depth. Graphs nested beyond `NirGraph::MAX_NESTING_DEPTH` return
  `NirError::InvalidGraph` with nested path context rather than aborting.
  Missing-endpoint, duplicate-edge, cycle, and first-error ordering behavior
  is unchanged (LIM-1238).
- Package `exclude` list: add `.deepsource.toml` so the crates.io artifact
  does not ship the DeepSource analyzer pin (#47).
- HDF5 dependencies now require `hdf5-metno` 0.14.1 and
  `hdf5-metno-sys` 0.12.3. The static-linking recipe works with its vendored
  HDF5 2.2.0 build again, and CI verifies it separately from system-library
  builds.
- Package CI now requires a clean checkout, tests default, Serde, and static
  HDF5 configurations from the unpacked crate, and compares the public API to
  the published crates.io 0.4.3 baseline for default and Serde features.

### Documentation

- Preserve the NeuroCUDA MIT copyright and permission notice alongside the
  Hugging Face-derived fixtures, with its source and applicability documented.
- Update package metadata for the 0.4.4 release candidate while keeping public
  installation examples on published 0.4.3 until the release is available.

### Removed

- Qodana GitHub Action (`.github/workflows/qodana_code_quality.yml`) and
  `qodana.yaml`. Qodana Cloud membership has expired; `ci.yml`, `docker.yml`,
  and `package.yml` are unchanged.

## [0.4.3] - 2026-09-10

Patch release packaging for the already-merged Rust **1.98.1** pin and crates.io
`exclude` cleanup (#41, #42). No public API or wire changes.

### Changed

- Toolchain pin raised **1.97.1 → 1.98.1** in lockstep (`rust-toolchain.toml`,
  `package.rust-version`, CI, `rust:1.98.1-bookworm` images).
- Package `exclude` list: drop git-tracked Docker/VCS/agent paths that were
  still packing (`.dockerignore`, `.gitignore`, `Dockerfile`,
  `rust-toolchain.toml`, `TESTING.md`). Existing agent/CI excludes kept;
  licenses, README, CHANGELOG, CITATION, COMPATIBILITY, sources, examples, and
  fixtures still ship.

### Documentation

- Cite the NIR Nature Communications paper (BibTeX + `CITATION.cff`) and credit
  Telluride 2023 acknowledgements from upstream neuromorphs/NIR.
- Align toolchain docs with the **1.98.1** pin.
- Bump advertised install / Docker tags to **0.4.3**.

## [0.4.2] - 2026-08-13

Docs-only patch so crates.io serves a consumer-facing README (0.4.1 is
immutable on the registry).

### Changed

- `package.rust-version` raised **1.85.1 → 1.97.1** to match the supported CI /
  `rust-toolchain.toml` pin (stop advertising an untested older floor).

### Documentation

- Rewrite README for public consumers: drop internal sibling-crate roadmap,
  Linear tracking, and CI-only Hub variable language; keep crates.io/docs.rs
  install path, GHCR pulls, and scope clear without org-private context.
- Align crate rustdoc non-goals and a few comments with the same public wording.
- Bump advertised install / Docker tags to **0.4.2**.
- Toolchain docs: single **1.97.1** pin (no separate MSRV floor story).

## [0.4.1] - 2026-08-12

First **crates.io** release of the 0.4 line (package name `nir-rs`).

### Added

- Multi-OS CI: default and HDF5 tests on Linux, macOS, and Windows (#27, #32).
- Package workflow: `cargo package` artifact checks + public-API semver gate vs
  git tag `v0.4.0` (#28, #33).
- Compatibility matrix and changelog policy (#31).
- Expanded real-world fixture corpus: Rockpool LIF + noBias braille variants,
  `MANIFEST.toml`, coverage checklist (#29).
- Property tests (`proptest`) for tensor/graph/wire invariants and HDF5
  write→read; optional `cargo-fuzz` harnesses under `fuzz/` (#30).
- Docker image + dual publish to **GHCR** (`ghcr.io/limen-neural/nir-rs`) and
  **Docker Hub** (`$DOCKER_USER/nir-rs`); PR verify / main+tag push (#26).

### Documentation

- README crates.io / docs.rs badges and dependency snippets (#26).
- README Docker (GHCR + Hub) install/run notes (#26).
- [TESTING.md](https://github.com/Limen-Neural/nir-rs/blob/main/TESTING.md) for property tests and local fuzz invocation.

## [0.4.0] - 2026-08-06

First **git-tagged** library release (`tag = "v0.4.0"`). Superseded as the
crates.io baseline by **0.4.1**.

### Added

- Typed NIR graph model and wire-accurate node types.
- Opt-in HDF5 `.nir` read/write (`hdf5` feature, `hdf5-metno`).
- Opt-in `serde` feature for graph/debug export.
- Vendored real-world fixtures under `tests/fixtures/` for wire compatibility.
- Example `load_inspect_lif` (requires `hdf5`).

### Toolchain

- `package.rust-version = "1.85.1"` (cargo floor).
- Dev / CI pin **Rust 1.97.1**.

## Versioning

| Change class | Version impact (0.x) |
|--------------|----------------------|
| Bug fix, docs, CI, non-public refactors | Patch (`0.4.y`) |
| Additive public API | Prefer patch if compatible; minor if the surface is large |
| Breaking public API | **Minor** (`0.5.0`), never a silent patch |
| Org-only consumer wiring | Does not change crate semver |

Deliberate breaks must update `package.version`, changelog, and the package
workflow baseline (`baseline-rev` / crates.io version) once accepted. Do not
disable the semver job to force green CI.

## Compatibility

See [COMPATIBILITY.md](COMPATIBILITY.md) for the release ↔ upstream NIR matrix,
fidelity semantics, and feature availability.
