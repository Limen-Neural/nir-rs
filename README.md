# nir-rs

**Pure-Rust implementation of the Neuromorphic Intermediate Representation (NIR)**

[![CI](https://github.com/Limen-Neural/nir-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/Limen-Neural/nir-rs/actions)
[![Codecov](https://codecov.io/gh/Limen-Neural/nir-rs/graph/badge.svg)](https://app.codecov.io/gh/Limen-Neural/nir-rs)
[![Codacy Badge](https://app.codacy.com/project/badge/Grade/93c7a013efe74f2f9f28f18f845d5c67)](https://app.codacy.com/gh/Limen-Neural/nir-rs/dashboard?utm_source=gh&utm_medium=referral&utm_content=&utm_campaign=Badge_grade)
[![CodeFactor grade](https://www.codefactor.io/repository/github/limen-neural/nir-rs/badge)](https://www.codefactor.io/repository/github/limen-neural/nir-rs)
[![Maintainability](https://qlty.sh/gh/Limen-Neural/projects/nir-rs/maintainability.svg)](https://qlty.sh/gh/Limen-Neural/projects/nir-rs)
[![crates.io](https://img.shields.io/crates/v/nir-rs.svg)](https://crates.io/crates/nir-rs)
[![docs.rs](https://docs.rs/nir-rs/badge.svg)](https://docs.rs/nir-rs)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

Typed NIR graphs in Rust, with opt-in HDF5 `.nir` read/write that interoperates
with the official Python reference. The graph model has **no** system
dependencies; only the `hdf5` feature links native libhdf5.

NIR is to spiking neural networks what ONNX is to conventional nets (or GGUF to
LLMs): a framework-agnostic graph format so models can move between simulators
and hardware without being rewritten.

## Why nir-rs?

- Official NIR is primarily Python ([neuromorphs/NIR](https://github.com/neuromorphs/NIR))
- This crate is a pure-Rust graph model with the same wire types and HDF5 layout
- Suitable for embedded, server, and tooling pipelines that should not embed a Python runtime
- Opt-in HDF5 I/O and Serde for debug serialization — enable only what you need

## Upstream

- Spec / reference: [github.com/neuromorphs/NIR](https://github.com/neuromorphs/NIR)
- Primitives docs: [neuroir.org](https://neuroir.org/docs/)
- Paper: [Nature Communications (2024)](https://www.nature.com/articles/s41467-024-52259-9)
  (DOI [10.1038/s41467-024-52259-9](https://doi.org/10.1038/s41467-024-52259-9)) —
  [cite](#citing-nir)

**Wire compatibility:** HDF5 node `type` strings must match the Python IR
(`CubaLIF`, `Conv2d`, `SumPool2d`, …), not informal aliases
(`CurrLIF`, `Convolution`, …).

## Scope

**This crate provides:**

- The NIR graph model and standard node types
- Reading and writing `.nir` (HDF5) files
- Round-trip fidelity checks and structural validation
- An idiomatic Rust API (`NirGraph`, closed `NirNode` enum, tensors, errors)

**This crate does not provide:**

- SNN training or simulation
- Mapping graphs onto specific neuromorphic hardware
- Framework-specific importers/exporters (those belong in the tools that
  produce or consume NIR)

## Status

| Version | Focus |
|---------|--------|
| **0.4.x** (current) | Graph model, HDF5 I/O, Serde/debug DX, crates.io |
| Earlier | Dual license, typed nodes, fixtures, CI hardening |

Release notes and the upstream compatibility matrix:

| Doc | Purpose |
|-----|---------|
| [CHANGELOG.md](CHANGELOG.md) | Keep a Changelog notes + 0.x versioning policy |
| [COMPATIBILITY.md](COMPATIBILITY.md) | Release ↔ upstream NIR, fidelity rules, features, MSRV |

Compatibility claims are **fixture-backed** (`tests/fixtures/`).

## Install

```toml
[dependencies]
nir-rs = "0.4.5"
```

For HDF5 `.nir` I/O, use a checkout containing [the 0.5.0 security
update](https://github.com/Limen-Neural/nir-rs/pull/83) until a patched
release is available. Published 0.4.5 requires the affected 0.14 series.
Adding a separate 0.15 dependency cannot update its reader.

```toml
[dependencies]
nir-rs = { path = "../nir-rs", features = ["hdf5"] }
```

The [File I/O](#file-io) static recipe applies to that patched checkout.
If your code converts binding errors into `NirError` with `?`, also move
your direct `hdf5-metno` dependency to 0.15.5.

Debug Serde (JSON / RON / etc.; not a wire standard):

```toml
[dependencies]
nir-rs = { version = "0.4.5", features = ["serde"] }
```

From git — pin a release tag (same tree as the matching crates.io release once
the tag exists):

```toml
nir-rs = { git = "https://github.com/Limen-Neural/nir-rs", tag = "v0.4.5" }
```

For unreleased work on the default branch:

```toml
nir-rs = { git = "https://github.com/Limen-Neural/nir-rs", branch = "main" }
```

## Quick start

```rust
use nir_rs::nodes::{Input, Output};
use nir_rs::{NirGraph, NirNode};

fn main() -> nir_rs::Result<()> {
    let mut g = NirGraph::new();
    g.insert_node(
        "input",
        NirNode::Input(Input {
            shape: vec![4],
            metadata: Default::default(),
        }),
    )?;
    g.insert_node(
        "output",
        NirNode::Output(Output {
            shape: vec![4],
            metadata: Default::default(),
        }),
    )?;
    g.add_edge("input", "output");
    g.validate_structure()?;
    Ok(())
}
```

`validate_structure` checks edge endpoints and duplicate directed edges.
Convolution and pooling parameter invariants (weight rank, groups, stride,
padding, bias, pooling windows) are a separate opt-in:

```rust
g.validate_parameters()?;
```

Shape agreement along edges is a third opt-in, mirroring Python
`NIRGraph(type_check=True)` (`Conv1d`/`Conv2d`, `SumPool2d`/`AvgPool2d`,
`Flatten`, and port shapes of every other node):

```rust
g.check_types()?;           // would Python accept this graph? never mutates
let types = g.infer_types()?; // per-node shapes + the Input/Output Python would add
g.infer_and_repair()?;      // explicit, atomic: actually insert them
```

Unlike Python, loading never inserts `Input`/`Output` nodes: only
`infer_and_repair` mutates. `ReadOptions::with_check_types(true)` runs
`check_types` after an HDF5 decode. See the `typecheck` module docs for the one
intentional difference (non-square `Conv2d` kernels); inference recurses on the
stack, so subgraphs nested `NirGraph::MAX_TYPE_CHECK_DEPTH` (64) levels deep or
deeper fail with `TypeError::NestingTooDeep` (63 levels still pass).

HDF5 reads run none of these checks by default. The default writer runs
structure validation only.

## File I/O

`.nir` is the official NIR interchange format: an HDF5 container whose layout is
fixed by upstream. Files written here load in Python `nir.read`, and files
written by `nir.write` load here.

```rust
fn main() -> nir_rs::Result<()> {
    let graph = nir_rs::io::read("model.nir")?;
    for (name, node) in &graph.nodes {
        println!("{name}: {}", node.type_name());
    }
    nir_rs::io::write("copy.nir", &graph)?;
    Ok(())
}
```

Default `io::read` is **permissive**, matching Python `nir.read`: a missing
`/version` becomes `None`, and any present string is stored verbatim.
Production importers can fail closed before the graph body is decoded:

```rust
use nir_rs::io::{ReadOptions, VersionPolicy};

fn main() -> nir_rs::Result<()> {
    // Inspection tool: accept whatever `/version` the file carries.
    let graph = nir_rs::io::read("model.nir")?;
    println!("{:?}", graph.version);

    // Fail-closed importer: paper 0.x fixtures and current 1.x writers.
    let opts = ReadOptions::default()
        .with_version_policy(VersionPolicy::compatible_major([0, 1]));
    let graph = nir_rs::io::read_with("model.nir", &opts)?;
    let _ = graph;
    Ok(())
}
```

### Untrusted files

Plain `io::read` is intended for files from trusted producers. For a file
supplied by someone else, first copy it into an application-owned directory
that the supplier cannot change. Check the size of that stable copy, then set
resource limits with `io::read_with`:

```rust
use nir_rs::io::ReadOptions;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = "private-staging/model.nir"; // already copied; supplier cannot replace it
    if std::fs::metadata(path)?.len() > 64 * 1024 * 1024 {
        return Err(std::io::Error::other("NIR file exceeds the file-size limit").into());
    }
    let opts = ReadOptions::default()
        .with_max_bytes(Some(128 * 1024 * 1024))
        .with_max_nodes(Some(10_000))
        .with_max_edges(Some(50_000))
        .with_max_nested_graphs(Some(64));
    let graph = nir_rs::io::read_with(path, &opts)?;
    println!("loaded {} nodes", graph.nodes.len());
    Ok(())
}
```

These are starting limits, not universal safe values. Choose `max_bytes` to
cover the file's on-disk size **plus** the decoded data and temporary buffers
you intend to allow: scalar variable-length strings conservatively charge the
containing file's size. The byte budget does not count node/link names, map
bookkeeping, allocator overhead, or libhdf5's internal caches. The HDF5 read
path also has a separate hard cap of 1,024 graph groups. `read_with` rejects
external links and storage, virtual datasets, and **dataset** filters other
than gzip, shuffle, and Fletcher32; those checks and budgets do not sandbox
libhdf5 or inspect filters on dense HDF5 group link storage.

Parsing an untrusted file still invokes native libhdf5. Use **HDF5 1.14.4 or
a distribution-patched equivalent** for the [2024 parsing fixes](https://www.hdfgroup.org/2024/05/06/new-hdf5-cve-issues-fixed-in-1-14-4/),
and keep that library updated. The static build uses the version vendored by
`hdf5-metno`; check that version when choosing it for untrusted inputs.

I/O is behind the opt-in **`hdf5`** feature, which links native libhdf5.
Without that feature the crate has no system dependencies:

| Platform | System dependency |
|----------|-------------------|
| Debian / Ubuntu | `apt install libhdf5-dev` |
| Fedora | `dnf install hdf5-devel` |
| macOS | `brew install hdf5` |
| Anywhere | Depend on `hdf5-metno = { version = "0.15.5", features = ["static", "zlib"] }`. Cargo feature unification enables the vendored build for this crate too; `nir-rs` requires `hdf5-metno-sys >=0.12.8`, which supports the bundled HDF5 build. A dependency cannot enable `hdf5/static` through this crate's feature list alone; without `zlib` the vendored build has no gzip filter. |

Without the feature, `io::read` / `io::write` still exist and return
`NirError::Unimplemented`, so downstream code compiles either way.

Round-trip fidelity is **graph-level**, not byte-level: node names and types,
ordered edges, and parameter values are preserved; HDF5 group order and chunk
layout may differ from h5py. In-memory dtypes (`f32`, `f64`, `i64`, `bool`)
round-trip exactly; narrower on-disk integers widen to `i64` on read. Absent
optional fields (`v_reset`, `w_in`) use the same defaults as Python so graphs
match `nir.read` in memory.

### Example: load, inspect, save a LIF graph

```bash
cargo run --example load_inspect_lif --features hdf5
# optional paths:
cargo run --example load_inspect_lif --features hdf5 -- model.nir copy.nir
```

Default input is `tests/fixtures/lif_norse.nir`; default output is a
PID-qualified file in the system temp directory.

## Debug serialization

The opt-in `serde` feature implements `Serialize` / `Deserialize` for the graph
model. It is independent of `hdf5`:

```toml
[dependencies]
nir-rs = { version = "0.4.5", features = ["serde"] }
serde_json = "1"
```

**JSON is debug/test output, not a NIR interchange standard.** Use HDF5 `.nir`
for Python and hardware tooling. JSON cannot represent NaN/infinities faithfully.

## Toolchain

**Dev/CI pin: Rust 1.99.0** — `rust-toolchain.toml` and the non-MSRV CI jobs
(Linux / macOS / Windows) all pin the same version. `package.rust-version` is
the measured MSRV floor (**1.88.0**) and may be lower; the `msrv` CI job builds
and tests that floor.

## Develop

```bash
cargo fmt --check
cargo test                 # graph model only — no libhdf5
cargo test --features serde
cargo test --all-features  # + HDF5 fixtures / round-trip
cargo clippy --all-targets --all-features -- -D warnings
cargo doc --no-deps --all-features
```

Wire compatibility is checked against real Python-written `.nir` fixtures under
`tests/fixtures/` (BSD-3; see that directory's README). No Python interpreter is
required for default builds, tests, or CI.

API and fidelity details: [COMPATIBILITY.md](COMPATIBILITY.md),
[docs.rs/nir-rs](https://docs.rs/nir-rs).

## Citing NIR

If you use NIR in your work (including via this crate), please cite the
[Nature Communications paper](https://www.nature.com/articles/s41467-024-52259-9):

```bibtex
@article{NIR2024,
    title={Neuromorphic intermediate representation: A unified instruction set for interoperable brain-inspired computing},
    author={Pedersen, Jens E. and Abreu, Steven and Jobst, Matthias and Lenz, Gregor and Fra, Vittorio and Bauer, Felix Christian and Muir, Dylan Richard and Zhou, Peng and Vogginger, Bernhard and Heckel, Kade and Urgese, Gianvito and Shankar, Sadasivan and Stewart, Terrence C. and Sheik, Sadique and Eshraghian, Jason K.},
    rights={2024 The Author(s)},
    DOI={10.1038/s41467-024-52259-9},
    number={1},
    journal={Nature Communications},
    volume={15},
    year={2024},
    month=sep,
    pages={8122},
}
```

Machine-readable form: [CITATION.cff](CITATION.cff) (GitHub “Cite this repository”).

## Acknowledgements

NIR was originally conceived at the **Telluride Neuromorphic Workshop 2023** by
the authors below (alphabetical order), as listed by upstream
[neuromorphs/NIR](https://github.com/neuromorphs/NIR):

- Steven Abreu
- Felix Bauer
- Jason Eshraghian
- Matthias Jobst
- Gregor Lenz
- Jens Egholm Pedersen
- Sadique Sheik
- Peng Zhou

This crate is an independent pure-Rust implementation of that IR; it is not the
official Python reference package.

## License

Dual-licensed under either:

- Apache License, Version 2.0 ([LICENSE-APACHE-2.0](LICENSE-APACHE-2.0) or
  <https://www.apache.org/licenses/LICENSE-2.0>)
- MIT License ([LICENSE-MIT](LICENSE-MIT) or
  <https://opensource.org/licenses/MIT>)

at your option.
