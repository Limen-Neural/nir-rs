# Testing

Quality bar for contributors and agents. Also see [REVIEW.md](REVIEW.md) and
[AGENTS.md](AGENTS.md).

## Default CI matrix

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test
cargo test --features serde
cargo test --all-features   # needs libhdf5
cargo doc --no-deps --all-features
```

Deterministic property tests (`tests/prop_*.rs`, powered by **proptest**) run as
part of `cargo test` / `cargo test --features serde` / `--all-features`. They
use a fixed case budget suitable for CI.

## Property tests

| File | Feature | Focus |
|------|---------|--------|
| `tests/prop_invariants.rs` | default | Tensor shape/data, graph insert/validate, link-name preflight |
| `tests/prop_invariants.rs` | `serde` | Tensor and all wire families through JSON (finite floats only) |
| `tests/prop_hdf5.rs` | `hdf5` | All wire families, bitwise non-finites, preflight (no clobber), nested count budgets |

Re-run with more cases locally:

```bash
PROPTEST_CASES=1024 cargo test --features serde --test prop_invariants
PROPTEST_CASES=256 cargo test --features hdf5 --test prop_hdf5
```

## Read-limit integration tests

Deterministic `#[test]` cases (not proptest). Filter locally with `read_limit`:

```bash
cargo test --features hdf5 read_limit
```

| File | Feature | Focus |
|------|---------|--------|
| `tests/hdf5_read_limits.rs` | `hdf5` | Exact `ReadOptions` node/edge/nesting budgets, nested accumulation, hard-link aliases |

## Fuzz harnesses (`cargo-fuzz`)

Tooling: **libFuzzer** via [`cargo-fuzz`](https://github.com/rust-fuzz/cargo-fuzz)
(nightly). Targets live under [`fuzz/`](fuzz/) and do **not** require network
access or system libhdf5.

| Target | What it hammers |
|--------|-----------------|
| `tensor_new` | `Tensor::new` shape × length / overflow |
| `graph_structure` | insert / edges / `validate_structure` panic freedom |
| `link_names` | `check_link_name` / `check_hdf5_string` |

### Local invocation

```bash
# once
cargo install cargo-fuzz
rustup toolchain install nightly

# run (example: 60 seconds)
cargo +nightly fuzz run tensor_new -- -max_total_time=60
cargo +nightly fuzz run graph_structure -- -max_total_time=60
cargo +nightly fuzz run link_names -- -max_total_time=60
```

Corpus artifacts (auto-created by libFuzzer):

```text
fuzz/corpus/<target>/
fuzz/artifacts/<target>/   # crashing inputs if any
```

**Policy:** any confirmed panic or invariant break found by fuzzing must be
turned into a minimal deterministic regression test under `tests/` or a unit
test next to the code, then re-run the harness to confirm the fix.

Fuzz jobs are **not** part of the default GitHub Actions matrix (nondeterministic
runtime, nightly). They are a local / optional hardening path for release work.

## Fixture interoperability

Known-good Python-written `.nir` files: [`tests/fixtures/`](tests/fixtures/).
See that directory’s `README.md` and `MANIFEST.toml`. Hugging Face–derived
conversions (vendored, checksummed; no Hub access in CI) live under
[`tests/fixtures/huggingface/`](tests/fixtures/huggingface/) and are covered by
`tests/hdf5_huggingface.rs`. Synfire registry–derived fixtures (vendored,
checksummed; no registry access in CI) live under
[`tests/fixtures/synfire/`](tests/fixtures/synfire/) and are covered by
`tests/synfire_fixture_checksums.rs`, `tests/synfire_fixture_attribution.rs`,
and `tests/hdf5_synfire.rs`. All three corpora are kept separate. Hostile /
malformed HDF5 layouts are generated at runtime in `tests/hdf5_untrusted.rs` —
keep those separate from the interoperability corpus.

The default-feature `synfire_manifest_comparison` tests exercise the same
checksum and root topology checks with invented bytes and in-memory graphs.
Run them with `cargo test --locked --offline --test synfire_manifest_comparison`.
The scheduled live registry check, failure reporting, and corpus expansion
are tracked in [#71](https://github.com/Limen-Neural/nir-rs/issues/71).

## Opt-in published Python oracle (LIM-1311)

The separate [Python NIR oracle workflow](.github/workflows/python-oracle.yml)
runs manually (`workflow_dispatch`) and nightly at **04:23 UTC**. It has no
push/PR trigger and does not change the default CI matrix. Nightly runs start
only after the workflow reaches the default branch; GitHub's manual dispatch
also requires the workflow to exist on the default branch first. After that,
select the intended ref in Actions to test an unmerged branch explicitly.

Reproduce the workflow from the repository root with **Python 3.12.14**,
**Rust 1.99.0**, and C/C++ build tools, **CMake**, make, and pkg-config:

```bash
python3.12 -m venv .venv-oracle
.venv-oracle/bin/python -m pip install -r scripts/python-oracle/requirements.txt
cargo fmt --manifest-path scripts/python-oracle/Cargo.toml --check
cargo clippy --locked --manifest-path scripts/python-oracle/Cargo.toml --all-targets --features static-hdf5 -- -D warnings
.venv-oracle/bin/python -m unittest discover -s scripts/python-oracle -p 'test_*.py'
.venv-oracle/bin/python scripts/python-oracle/run.py --static-hdf5 --output target/python-oracle
```

Reports always go to `target/python-oracle` inside the checkout; `--output`
accepts only that literal value. Reports are staged together and previous reports
are restored on publication errors, preserving unrelated local files. Individual
replacements are atomic; the pair is not atomic to concurrent readers or process
crashes. Failed rollback retains backups and reports their location. Destination
directory components must not be symbolic links or Windows junctions. This is
local artifact handling, not a sandbox for a hostile checkout.

The requirements pin **nir 1.0.8**, **NumPy 2.2.6**, and **h5py 3.13.0**.
The standalone helper's Cargo.lock pins its native Rust dependency graph;
`--static-hdf5` builds HDF5 and zlib without system libhdf5. Omit the flag only
when native HDF5 development libraries are installed. Python's h5py wheel uses
its own HDF5; the report records both native library versions.

The workflow uploads `execution-status.json` plus any generated
`compatibility.json`, `compatibility.md`, and `run.log` as
`python-nir-1.0.8-<commit>-<attempt>` for 14 days, including on a failing
matrix run. The status file records each setup/check/matrix step's outcome even
when setup fails before the harness starts; it does not invent matrix results.
The job summary includes the matrix when available, or a pointer to the status
artifact and failed Actions step. A runner that never starts or can no longer
execute steps cannot produce or upload evidence.
No secret or write token is required. Failure diagnostics may include tensor
values from the public fixtures and synthetic graphs; graph files are not uploaded.
The scripts and workflow are excluded from crates.io packaging.

Every row is **PASS**, **XFAIL**, **FAIL**, or **XPASS**. XFAIL requires the
observed diagnostic; FAIL and XPASS fail the command/job. An upstream fix must
therefore update the explicit expectation, rather than silently becoming green.
See [oracle coverage and limitations](COMPATIBILITY.md#published-python-oracle-unreleased)
and the [harness guide](scripts/python-oracle/README.md).
