# Opt-in Python NIR oracle (LIM-1311)

This standalone tool exercises published `nir==1.0.8` in both directions.
It is outside root Cargo targets and `/scripts/` is excluded from Cargo packaging.
It never downloads fixtures or installs Python dependencies implicitly.
The locked Cargo build can fetch missing Rust crates on a cold cache.

From the repository root, with Python **3.12.14**, Rust **1.99.0**, and native
HDF5 development libraries installed:

```sh
python3.12 -m venv .venv-oracle
.venv-oracle/bin/python -m pip install -r scripts/python-oracle/requirements.txt
.venv-oracle/bin/python -m unittest discover -s scripts/python-oracle -p 'test_*.py'
.venv-oracle/bin/python scripts/python-oracle/run.py --output target/python-oracle
```

Or add `--static-hdf5` to build vendored Rust HDF5 and zlib (requires C/C++
compiler, CMake, and make). Python's h5py wheel has its own HDF5; both versions
are recorded. The helper has a committed Cargo.lock and uses `cargo build --locked`.
The exact Python/NumPy/h5py/NIR pins are checked before running the corpus.

Reports are always written inside the checkout at `target/python-oracle`.
`--output` accepts only that literal value; arbitrary destinations are unsupported.
Directory components must not be symlinks or Windows junctions. Both reports
are staged before publication; a publication error restores the previous reports.
Each replacement is atomic, but the pair is not atomic to concurrent readers or
process crashes. If rollback itself fails, backup files are retained and their
location is reported. Existing regular reports are updated; unrelated files are
retained. This is normal local artifact handling, not a
sandbox for a concurrently hostile checkout.

Outputs are `compatibility.json` (schema version 1, environment, summary, rows)
and `compatibility.md`. Every row is PASS, XFAIL, FAIL, or XPASS. Both FAIL and
XPASS exit nonzero; a known failure must match its observed diagnostic. Setup
failures also produce a failing report. Temporary generated graphs are removed
when the run finishes; vendored originals are never overwritten.

The eight paper originals and Rust rewrites each exercise Python
`type_check=False/True`, Rust `read`, `validate_structure`,
`validate_parameters`, and `check_types`. Rewrites check Rust graph equality,
wire version, and Python field equality wherever Python can instantiate the graph.
Both nested braille fixtures require an explicit Rust write validation opt-out;
their unresolved inner edges still appear as expected validation failures.
Their Python reads fail in both modes because nested graphs are checked in
`from_dict`. Strict Rockpool fails on the `[1]` / `[1,1,1]` edge shape mismatch.
These limitations are tracked in [LIM-1311](https://linear.app/rpd-34/issue/LIM-1311).

One fresh graph with three disconnected valid components covers Scale, Delay,
Threshold, I, LI, CubaLI (non-unit `w_in`), Conv1d (`same` padding), and AvgPool2d
(asymmetric strides). Independent constructors in each language provide expected
node names/types, edges, shapes, values, and float dtypes. Rust compares the first
Python decode directly to its constructed graph; Python compares Rust output to
its own constructors, in both read modes. This is semantic interoperability,
not byte-identical HDF5 output. Integer widths are normalized by the Rust model.
