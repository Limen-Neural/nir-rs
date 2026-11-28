#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in interoperability oracle. Exit nonzero on FAIL or XPASS; never skip rows."""

import argparse
from collections import Counter
import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import tomllib

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ISSUE = "https://linear.app/rpd-34/issue/LIM-1311"
NESTED = {"braille_noDelay_bias_zero_subgraph.nir", "braille_noDelay_noBias_subtract_subgraph.nir"}
PINS = {"nir": "1.0.8", "numpy": "2.2.6", "h5py": "3.13.0"}


def command(args):
    p = subprocess.run([str(a) for a in args], cwd=ROOT, text=True, capture_output=True, timeout=900)
    if p.returncode:
        raise RuntimeError(f"command exited {p.returncode}: {p.stderr.strip()} {p.stdout.strip()}")
    return p.stdout


def synthetic():
    """Fresh Python constructors, independent of the Rust constructors and fixtures."""
    import nir
    import numpy as np

    f = lambda values: np.array(values, dtype=np.float32)
    i = lambda values: np.array(values, dtype=np.int64)
    chains = {
        "n": nir.NIRGraph.from_list(
            nir.Scale(f([0.5, 2.0])), nir.Delay(f([0.001, 0.002])),
            nir.Threshold(f([0.25, 0.75])), nir.I(f([1.0, 2.0])),
            nir.LI(f([0.01, 0.02]), f([1.5, 2.5]), f([-0.1, -0.2])),
            nir.CubaLI(f([0.003, 0.004]), f([0.01, 0.02]), f([1.0, 2.0]),
                       f([-0.3, -0.4]), f([0.75, 1.25])),
        ),
        "c": nir.NIRGraph.from_list(nir.Conv1d(
            input_shape=4, weight=f([[[0.25, 0.5, 0.25]]]), stride=1,
            padding="same", dilation=1, groups=1, bias=f([0.0]),
        )),
        "p": nir.NIRGraph.from_list(
            nir.Input(i([1, 4, 4])), nir.AvgPool2d(i([2, 2]), i([1, 2]), i([0, 0])),
            nir.Output(i([1, 3, 2])),
        ),
    }
    return nir.NIRGraph(
        nodes={f"{prefix}_{name}": node for prefix, graph in chains.items() for name, node in graph.nodes.items()},
        edges=[(f"{prefix}_{a}", f"{prefix}_{b}") for prefix, graph in chains.items() for a, b in graph.edges],
        metadata={},
    )


def equal(actual, expected, field="graph"):
    """Exact fields/shapes/values; float tensor dtypes are part of the contract.

    Python/h5py scalar integers and strings may change representation on read.
    Integer tensor widths are normalized by nir-rs (documented wire behavior).
    """
    import numpy as np

    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise AssertionError(f"{field}: keys {actual.keys()} != {expected.keys()}")
        for key in expected:
            equal(actual[key], expected[key], f"{field}.{key}")
    elif isinstance(expected, np.ndarray):
        a = np.asarray(actual)
        if a.shape != expected.shape:
            raise AssertionError(f"{field}: shape {a.shape} != {expected.shape}")
        if expected.dtype.kind == "f" and a.dtype != expected.dtype:
            raise AssertionError(f"{field}: dtype {a.dtype} != {expected.dtype}")
        np.testing.assert_array_equal(a, expected, err_msg=field)
    elif isinstance(expected, (tuple, list)):
        if len(actual) != len(expected):
            raise AssertionError(f"{field}: sequence length")
        for index, (a, b) in enumerate(zip(actual, expected)):
            equal(a, b, f"{field}[{index}]")
    else:
        a = actual.decode() if isinstance(actual, bytes) else actual
        b = expected.decode() if isinstance(expected, bytes) else expected
        if a != b:
            raise AssertionError(f"{field}: {a!r} != {b!r}")


class Matrix:
    def __init__(self):
        self.rows = []

    def check(self, fixture, variant, check, action, known=None):
        row = dict(fixture=fixture, variant=variant, check=check,
                   expected="failure" if known else "pass", expected_diagnostic=known,
                   issue=ISSUE if known else None)
        try:
            # Reference graph inference can print; preserve it as row evidence.
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = action()
            row.update(status="XPASS" if known else "PASS", detail=output.getvalue().strip())
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            row.update(status="XFAIL" if known and re.search(known, detail) else "FAIL", detail=detail)
            result = None
        self.rows.append(row)
        print(f"{row['status']:5} {fixture} / {variant} / {check}")
        return result

    def save(self, output, environment):
        output.mkdir(parents=True, exist_ok=True)
        counts = dict(Counter(row["status"] for row in self.rows))
        report = dict(schema_version=1, environment=environment, summary=counts, rows=self.rows)
        (output / "compatibility.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        lines = ["# Python NIR 1.0.8 interoperability", "", f"Tracked by {ISSUE}", "",
                 "```json", json.dumps(environment, indent=2, sort_keys=True), "```", "",
                 f"Results: {counts}", "", "| Fixture | Variant | Check | Status | Detail |",
                 "|---|---|---|---|---|"]
        for row in self.rows:
            cells = [str(row[k]).replace("|", "\\|").replace("\n", "<br>") for k in ("fixture", "variant", "check", "status", "detail")]
            lines.append("| " + " | ".join(cells) + " |")
        (output / "compatibility.md").write_text("\n".join(lines) + "\n")
        return 1 if counts.get("FAIL", 0) or counts.get("XPASS", 0) else 0


def python_failure(name, strict):
    if name in NESTED:
        return r"ValueError: Edge \('input', 'lif'\) references destination node 'lif' which does not exist"
    if name == "lif_rockpool.nir" and strict:
        return r"ValueError: Type inference error: type mismatch: 1_LIFNeuronTorch.output: \[\[1\]\] -> output.input: \[\[1 1 1\]\]"
    return None


def run(matrix, environment, static_hdf5):
    import h5py
    import nir
    from nir.serialization import read_version

    if platform.python_version() != "3.12.14":
        raise RuntimeError(f"requires Python 3.12.14, got {platform.python_version()}")
    for package, version in PINS.items():
        actual = importlib.metadata.version(package)
        if actual != version:
            raise RuntimeError(f"requires {package}=={version}, got {actual}")
    environment.update(packages=PINS, python_hdf5=h5py.version.hdf5_version,
                       rust=command(["rustc", "--version"]).strip(),
                       git_head=command(["git", "rev-parse", "HEAD"]).strip(),
                       static_hdf5=static_hdf5,
                       git_dirty=bool(command(["git", "status", "--porcelain"]).strip()))
    manifest = HERE / "Cargo.toml"
    args = ["cargo", "build", "--locked", "--manifest-path", manifest]
    if static_hdf5:
        args += ["--features", "static-hdf5"]
    command(args)
    metadata = json.loads(command(["cargo", "metadata", "--no-deps", "--format-version=1", "--manifest-path", manifest]))
    binary = Path(metadata["target_directory"]) / "debug" / ("nir-python-oracle.exe" if os.name == "nt" else "nir-python-oracle")

    def rust_checks(path, name, variant):
        data = matrix.check(name, variant, "rust.read", lambda: json.loads(command([binary, "inspect", path])))
        for check in ("validate_structure", "validate_parameters", "check_types"):
            known = None
            if name in NESTED and check in ("validate_structure", "check_types"):
                known = re.escape('ValueError: invalid graph: in subgraph "lif1": missing node: lif')
            if name == "lif_rockpool.nir" and check == "check_types":
                known = re.escape("ValueError: type check failed: type mismatch: 1_LIFNeuronTorch (LIF).output [1] -> output (Output).input [1, 1, 1]")
            def validate(check=check):
                if data is None:
                    raise RuntimeError("Rust read failed; validation could not run")
                if not data[check]["ok"]:
                    raise ValueError(data[check]["detail"])
            matrix.check(name, variant, "rust." + check, validate, known)
        if data is not None:
            environment["rust_hdf5"] = data["hdf5"]

    with tempfile.TemporaryDirectory(prefix="nir-python-oracle-") as tmp:
        scratch = Path(tmp)
        inventory = tomllib.loads((ROOT / "tests/fixtures/MANIFEST.toml").read_text())["fixture"]
        environment["paper_sha256"] = {f["file"]: f["sha256"] for f in inventory}
        for fixture in inventory:
            name = fixture["file"]
            original = ROOT / "tests/fixtures" / name
            rewritten = scratch / name
            def checksum():
                if hashlib.sha256(original.read_bytes()).hexdigest() != fixture["sha256"]:
                    raise AssertionError("paper fixture checksum differs from manifest")
            matrix.check(name, "original", "sha256", checksum)
            matrix.check(name, "rewrite", "rust.write(validate=False)" if name in NESTED else "rust.write(validate=True)",
                         lambda: command([binary, "rewrite", original, rewritten, "no-validate" if name in NESTED else "validate"]))
            for variant, path in (("original", original), ("rewrite", rewritten)):
                rust_checks(path, name, variant)
                for strict in (False, True):
                    matrix.check(name, variant, f"python.read(type_check={strict})",
                                 lambda path=path, strict=strict: nir.read(path, type_check=strict),
                                 python_failure(name, strict))
            matrix.check(name, "rewrite", "wire_version", lambda: equal(read_version(rewritten), read_version(original)))
            # Nested graphs cannot be instantiated by nir==1.0.8 in either mode;
            # their Rust graph-level equality is already asserted by rewrite.
            if name not in NESTED:
                matrix.check(name, "rewrite", "python.fields", lambda: equal(
                    nir.read(rewritten, type_check=False).to_dict(), nir.read(original, type_check=False).to_dict()))

        expected = synthetic()
        fresh = scratch / "python-synthetic.nir"
        emitted = scratch / "rust-synthetic.nir"
        matrix.check("all_families", "python-written", "python.write", lambda: nir.write(fresh, expected))
        matrix.check("all_families", "rust-written", "rust.write", lambda: command([binary, "generate", emitted]))
        for variant, path in (("python-written", fresh), ("rust-written", emitted)):
            rust_checks(path, "all_families", variant)
            matrix.check("all_families", variant, "rust.expected_fields", lambda: command([binary, "assert-synthetic", path]))
            matrix.check("all_families", variant, "wire_version", lambda: equal(read_version(path), "1.0.8"))
            for strict in (False, True):
                matrix.check("all_families", variant, f"python.read(type_check={strict})",
                             lambda strict=strict: nir.read(path, type_check=strict))
                matrix.check("all_families", variant, f"python.expected_fields(type_check={strict})",
                             lambda strict=strict: equal(nir.read(path, type_check=strict).to_dict(), expected.to_dict()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "target/python-oracle")
    parser.add_argument("--static-hdf5", action="store_true", help="build vendored Rust HDF5 + zlib instead of system HDF5")
    args = parser.parse_args()
    matrix = Matrix()
    environment = {"python": platform.python_version()}
    try:
        run(matrix, environment, args.static_hdf5)
    except Exception as exc:
        matrix.rows.append(dict(fixture="harness", variant="setup", check="execution", expected="pass",
                                status="FAIL", detail=f"{type(exc).__name__}: {exc}", issue=None))
    return matrix.save(args.output, environment)


if __name__ == "__main__":
    sys.exit(main())
