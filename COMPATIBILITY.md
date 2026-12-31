# Compatibility

How `nir-rs` relates to upstream [neuromorphs/NIR](https://github.com/neuromorphs/NIR)
and what each release line claims.

## Release matrix

| nir-rs line | Git tag / crates.io | Upstream NIR (fixtures) | Notes |
|-------------|---------------------|-------------------------|--------|
| **0.5.0** | Unreleased | Committed fixtures | HDF5 callers using `From<hdf5::Error>` must use `hdf5-metno` 0.15.5 or newer within 0.15 |
| **0.4.5** | `v0.4.5` / crates.io **0.4.5** | Paper fixtures from neuromorphs/NIR @ `7883c3c` plus five pinned Synfire registry artifacts (see `tests/fixtures/README.md`) | Current published release: HDF5 read hardening and untrusted-file guidance; fixture-backed compatibility only |
| 0.4.4 | `v0.4.4` / crates.io **0.4.4** | Paper fixtures from neuromorphs/NIR @ `7883c3c` | Previous published release: graph model, validation, HDF5 I/O, Serde DX |
| 0.4.3 | `v0.4.3` / crates.io **0.4.3** | Same paper fixture commit | Previous published release |
| 0.4.1 | crates.io **0.4.1** | Same fixture commit | First crates.io release; README still org-oriented |
| `v0.4.0` | git tag only (pre-crates.io) | Same fixture commit | First git-tagged consumer pin |

**Only fixture-backed claims are made.** A newer upstream NIR release is **not**
automatically supported until fixtures (and tests) are updated.

### Fixture coverage (0.4.x)

| Fixture | Exercises (node families / structure) |
|---------|----------------------------------------|
| `lif_norse.nir` | Input / Affine / LIF / Output; `f32`; optional `v_reset` **absent** |
| `lif_rockpool.nir` | Rockpool: Input / **Linear** / LIF / Output; underscore names |
| `two_lif_neurons.nir` | Linear + LIF; `f64` |
| `braille_noDelay_bias_zero.nir` | CubaLIF, multi-edge, dotted names; Affine + zero bias |
| `braille_noDelay_noBias_subtract.nir` | CubaLIF RNN with **Linear** (no bias) |
| `braille_noDelay_bias_zero_subgraph.nir` | Nested `NIRGraph` (Affine inner) |
| `braille_noDelay_noBias_subtract_subgraph.nir` | Nested `NIRGraph` (Linear inner) |
| `cnn_sinabs.nir` | Conv2d, IF, SumPool2d, Flatten, Affine |

Provenance, SHAs, MANIFEST, and real-vs-synthetic coverage checklist:
[`tests/fixtures/README.md`](tests/fixtures/README.md).

### Python 1.0.8 load matrix for the paper corpus

Measured on the eight unmodified paper fixtures in
[`tests/fixtures/`](tests/fixtures/README.md), using Python `nir==1.0.8`
and the Rust HDF5 reader. Rust `read` decodes; `validate_structure` is a
separate graph check and does not infer or check tensor shapes.

| Paper fixture | Embedded `/version` | Python `type_check=True` | Python `type_check=False` | Rust `read` | Rust `validate_structure` |
|---------------|---------------------|--------------------------|---------------------------|-------------|---------------------------|
| `lif_norse.nir` | 0.1.1 | Pass | Pass | Pass | Pass |
| `lif_rockpool.nir` | 0.2.0 | Output shape mismatch | Pass | Pass | Pass |
| `two_lif_neurons.nir` | 0.2.0 | Pass | Pass | Pass | Pass |
| `braille_noDelay_bias_zero.nir` | 0.2.0 | Pass | Pass | Pass | Pass |
| `braille_noDelay_noBias_subtract.nir` | 0.2.0 | Pass | Pass | Pass | Pass |
| `braille_noDelay_bias_zero_subgraph.nir` | 0.2.0 | Dangling inner edge | Dangling inner edge | Pass | Dangling inner edge |
| `braille_noDelay_noBias_subtract_subgraph.nir` | 0.2.0 | Dangling inner edge | Dangling inner edge | Pass | Dangling inner edge |
| `cnn_sinabs.nir` | 0.2.0 | Pass | Pass | Pass | Pass |

- **Rockpool:** the LIF node outputs shape `[1]`, but the fixture declares
  `[1, 1, 1]` at Output. Python in strict mode and Rust's opt-in
  `check_types` both reject the mismatch. It does not make the edge
  structurally invalid.
- **Braille subgraphs:** the inner edge from `input` names `lif`, but the
  inner node is named `lif1`. Python 1.0.8's `NIRGraph.from_dict` does not
  pass the parent `type_check=False` to nested graph constructors. Those
  default to checking, so disabling the outer check does not bypass this
  upstream limitation. Rust's default reader keeps the topology as stored;
  `validate_structure` rejects the unresolved endpoint.

Reproduce locally by calling `nir.read(path, type_check=True)` and
`nir.read(path, type_check=False)` on each paper fixture with the pinned
[Python package](https://pypi.org/project/nir/1.0.8/).
Rust's [fixture tests](tests/hdf5_fixtures.rs) and
[opt-in type-check tests](tests/typecheck_fixtures.rs) run without Python.

### Hugging Face–derived fixtures (0.4.x)

Separate from the paper corpus and from Synfire (#43). Converted with
upstream `nir==1.0.8` `nir.write` from pinned Hub checkpoints; CI loads the
vendored files only (no network). See
[`tests/fixtures/huggingface/README.md`](tests/fixtures/huggingface/README.md).

| Fixture | Hub source (pinned revision) | Exercises |
|---------|------------------------------|-----------|
| `huggingface/neurocuda_mlp_mnist.nir` | `Krishnav1234/neurocuda-mlp-mnist-snn` `@5a24224` | Affine + IF MLP; NIR `/version` **1.0.8** |
| `huggingface/neurocuda_cnn_nmnist.nir` | `Krishnav1234/neurocuda-cnn-nmnist-snn` `@1ee6ba2` | Conv2d, IF, **AvgPool2d**, Flatten, Affine |

### Synfire registry–derived fixtures (0.4.x)

Separate from the paper and Hugging Face corpora. Five pinned `.nir` artifacts
vendored offline from the Synfire model registry (#43 / LIM-1085, milestone
v0.4.5); CI loads only the committed bytes and never contacts the registry. See
[`tests/fixtures/synfire/README.md`](tests/fixtures/synfire/README.md).

### Minimal Python reference fixtures (Unreleased)

Three original minimal graphs, written with `nir==1.0.8` and tested by Rust
read → write → read. They extend coverage on `main`, not the published
0.4.5 artifact. See [fixture provenance](tests/fixtures/python-1.0.8/README.md).

| Fixture | Exercises |
|---------|-----------|
| `python-1.0.8/neuron_chain.nir` | Scale, Delay, Threshold, I, LI, CubaLI, explicit `w_in` |
| `python-1.0.8/conv1d_same.nir` | Conv1d, symbolic `same` padding |
| `python-1.0.8/avg_pool2d.nir` | AvgPool2d, integer extents, distinct spatial strides |

## Fidelity semantics

These are intentional, documented behaviors — not bugs:

| Topic | Behavior |
|-------|----------|
| Round-trip | **Graph-level**, not byte-identical HDF5. Field values and topology match after read → write → read. |
| Node order | Insertion / iteration order is stable in-memory (`IndexMap`); wire order may differ from Python producers. |
| Dtype widening | Some metadata may widen (e.g. integer/scalar forms) within documented IO rules; equality checks use graph semantics, not raw HDF5 types. |
| Missing LIF `v_reset` | Read synthesizes zeros with the threshold tensor's dtype and shape. Rewriting makes the zeros explicit, as tested by [`defaulted_v_reset_is_written_back_explicitly`](tests/hdf5_roundtrip.rs) against `lif_norse.nir`. Python 1.0.8 also materializes those zeros when it rewrites that fixture. |
| Missing Cuba `w_in` | Read synthesizes ones with the leak tensor's dtype and shape. Rewriting a decoded graph materializes that default; explicit weights retain their values. |
| Wire type strings | Must match neuromorphs/NIR exactly (`CubaLIF`, `Conv2d`, `SumPool2d`, …). Marketing aliases are rejected. |
| Parameter validation | Opt-in via `NirGraph::validate_parameters`. Reads stay permissive; default writes do not run convolution/pooling checks. |
| Type/shape checking | Opt-in via `NirGraph::check_types` / `infer_types` (Python `type_check=True` acceptance, no mutation) and `ReadOptions::with_check_types`. `infer_and_repair` is the only API that inserts `Input`/`Output`. `lif_rockpool.nir` fails (LIF `[1]` vs Output `[1, 1, 1]`), as in Python 1.0.8. Non-square `Conv2d` kernels are inferred per axis; Python reads only `weight.shape[2]`. Type inference recurses on the stack, so subgraphs nested `NirGraph::MAX_TYPE_CHECK_DEPTH` (64) levels deep or deeper fail with `NestingTooDeep`; Python has no explicit cap. |
| `/version` on read | Default `read` is **permissive** (missing or arbitrary strings stored verbatim). Opt in with `ReadOptions::version_policy`: `RequirePresent`, or `CompatibleMajor` with caller-supplied majors (typically `[0, 1]` for paper fixtures and 1.x writers). Prerelease/build suffixes are parsed then ignored for the major check; the original string is stored. Policy failures use `NirError::IncompatibleVersion` and run before the graph body is decoded. |
| `/version` on write | Python 1.0.8 stamps its package version, `1.0.8`. Rust writes an explicit `WriteOptions::version` first, then the graph's stored version (such as `0.1.1` or `0.2.0` from a paper file), and uses `DEFAULT_NIR_VERSION = "1.0.8"` only if neither is set. |

## Features

| Feature | Default | Requires | What you get |
|---------|---------|----------|--------------|
| *(none)* | yes | No native libs | Graph model, validation, errors |
| `serde` | no | — | `Serialize` / `Deserialize` for graph types |
| `hdf5` | no | System **libhdf5** (or static recipe) | `.nir` read/write + fixture tests |

Default builds and default-feature CI need **no** Python and **no** libhdf5.

For untrusted `.nir` files, use `io::read_with` and caller-selected
decoded-allocation (`max_bytes`) and collection budgets (`max_nodes`,
`max_edges`, and `max_nested_graphs`); there is no on-disk file-size limit (see
the README). The reader permits only unfiltered, gzip/deflate, shuffle, and
Fletcher32 **datasets**; this reduces dataset filter exposure but does not
inspect filters on dense HDF5 group link storage or sandbox native libhdf5. For
the [2024 HDF5 parsing fixes](https://www.hdfgroup.org/2024/05/06/new-hdf5-cve-issues-fixed-in-1-14-4/),
use libhdf5 **1.14.4 or a distribution-patched equivalent** and keep it updated.
The static feature builds the HDF5 version vendored by `hdf5-metno`; check that
version separately. This is guidance, not an enforced minimum library version.

## Toolchain (MSRV)

| Pin | Version | Role |
|-----|---------|------|
| Dev / CI toolchain | **1.99.0** | `rust-toolchain.toml` and every non-MSRV CI job |
| `package.rust-version` (MSRV) | **1.88.0** | Measured floor; a dedicated `msrv` CI job reads it from `Cargo.toml` |

The two pins are intentionally different: `rust-version` is the oldest rustc
that actually builds the crate, while the dev/CI pin tracks current stable
(`rust-version <= toolchain channel`). Raise `rust-version` only when the code
or a dependency requires it; document the bump in the changelog.

The `hdf5` feature is not covered by the `msrv` job (it needs a native libhdf5
and is exercised on the dev pin). Its practical floor is set by `hdf5-metno`,
which may require a newer rustc than 1.88.0 — default-feature and `serde`
consumers are unaffected.

## Updating claims when upstream NIR moves

1. Add or refresh licensed fixtures under `tests/fixtures/` (with provenance).
2. Extend HDF5 / graph tests so claims stay **test-backed**.
3. Update the matrix table above and fixture list.
4. Note the change under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md).
5. Do **not** claim support for upstream versions without fixtures.

## Related issues

- #26 — first crates.io publish
- #27 / #32 — multi-OS CI
- #28 / #33 — package + semver CI
- #29 — expand fixture corpus
- #31 — this document and changelog policy
- #43 / LIM-1085 — Synfire registry model → NIR → nir-rs load (Synfire corpus)
- #44 / LIM-1086 — Hugging Face SNN → NIR → nir-rs load (this corpus)

## Published Python oracle (Unreleased)

The opt-in [LIM-1311](https://linear.app/rpd-34/issue/LIM-1311) oracle tests the
published Python **nir 1.0.8** package against the current Rust checkout. This is
additional unreleased evidence, not a claim about newer upstream releases or a
change to default Rust tests. See the exact pinned dependencies, command, and
manual/nightly artifact instructions in [TESTING.md](https://github.com/Limen-Neural/nir-rs/blob/main/TESTING.md#opt-in-published-python-oracle-lim-1311).

Each of the eight paper originals and its Rust rewrite gets separate Python
`type_check=False` and `type_check=True` rows, plus Rust `read`,
`validate_structure`, `validate_parameters`, and `check_types` rows. Rewrites
also preserve wire versions and graph fields. Rust writes the two nested
braille fixtures with an explicit validation opt-out: their unresolved `lif`
edge remains an expected failure of Rust structure/type checks and of both
Python read modes. Rockpool's `[1]` versus `[1,1,1]` edge mismatch remains an
expected failure of strict Python and Rust type checks, while structural
validation and permissive Python reads pass.

A freshly Python-written graph and an independently Rust-constructed graph
cover Scale, Delay, Threshold, I, LI, CubaLI, Conv1d, and AvgPool2d. Direct
expected-field comparisons include non-unit `w_in`, symbolic `same` padding,
asymmetric pooling strides, names, ordered edges, tensor shapes, values, and
float dtypes. The three valid components are intentionally disconnected to
keep each family's input/output dimensions explicit. Python loads Rust-written
LIF, CNN, and flat braille paper rewrites with strict checking enabled.

The JSON/Markdown artifact is the result of that specific commit/environment.
Reports have a fixed checkout-relative destination, `target/python-oracle`,
and are staged together with rollback on publication errors. Individual file
replacements are atomic, not the pair across concurrent readers or process
crashes. The CLI does not accept arbitrary output paths.
Known failures are diagnostic-matched XFAIL rows linked to LIM-1311, not skips;
unexpected passes and failures both fail the job. Python cannot instantiate
the nested braille graphs, so their rewrite fidelity uses Rust graph equality
instead of a Python field comparison. Integer widths follow the Rust model's
normalization; byte-identical HDF5 output is not required.
