# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in interoperability oracle. Exit nonzero on FAIL or XPASS; never skip rows."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re

# Commands below are fixed tool invocations with argv lists, never shell text.
import subprocess  # nosec B404
import sys
import tempfile
from pathlib import Path

import tomllib
from graphs import equal, synthetic
from matrix import Matrix

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
NESTED = {
    "braille_noDelay_bias_zero_subgraph.nir",
    "braille_noDelay_noBias_subtract_subgraph.nir",
}
PINS = {"nir": "1.0.8", "numpy": "2.2.6", "h5py": "3.13.0"}


def command(args):
    # All callers supply fixed executable/option names or local fixture paths.
    p = subprocess.run(  # nosec B603
        [str(a) for a in args],
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=900,
        check=False,
        shell=False,
    )
    if p.returncode:
        raise RuntimeError(
            f"command exited {p.returncode}: {p.stderr.strip()} {p.stdout.strip()}"
        )
    return p.stdout


def python_failure(name, strict):
    if name in NESTED:
        return re.escape(
            "ValueError: Edge ('input', 'lif') references destination node 'lif' "
            "which does not exist in the graph. "
            "Available nodes: ['input', 'lif1', 'lin', 'output']"
        )
    if name == "lif_rockpool.nir" and strict:
        return re.escape(
            "ValueError: Type inference error: type mismatch: 1_LIFNeuronTorch.output: [[1]] -> output.input: [[1 1 1]]"
        )
    return None


def rust_failure(name, check):
    if name in NESTED and check in ("validate_structure", "check_types"):
        return re.escape(
            'ValueError: invalid graph: in subgraph "lif1": missing node: lif'
        )
    if name == "lif_rockpool.nir" and check == "check_types":
        return re.escape(
            "ValueError: type check failed: type mismatch: 1_LIFNeuronTorch (LIF).output [1] -> output (Output).input [1, 1, 1]"
        )
    return None


def validate_result(data, check):
    if data is None:
        raise RuntimeError("Rust read failed; validation could not run")
    if not data[check]["ok"]:
        raise ValueError(data[check]["detail"])


def checksum(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise AssertionError("paper fixture checksum differs from manifest")


def prepare(environment, static_hdf5):
    import h5py

    if platform.python_version() != "3.12.14":
        raise RuntimeError(f"requires Python 3.12.14, got {platform.python_version()}")
    for package, version in PINS.items():
        actual = importlib.metadata.version(package)
        if actual != version:
            raise RuntimeError(f"requires {package}=={version}, got {actual}")
    environment.update(
        packages=PINS,
        python_hdf5=h5py.version.hdf5_version,
        rust=command(["rustc", "--version"]).strip(),
        git_head=command(["git", "rev-parse", "HEAD"]).strip(),
        static_hdf5=static_hdf5,
        git_dirty=bool(command(["git", "status", "--porcelain"]).strip()),
    )
    manifest = HERE / "Cargo.toml"
    args = ["cargo", "build", "--locked", "--manifest-path", manifest]
    if static_hdf5:
        args += ["--features", "static-hdf5"]
    command(args)
    metadata = json.loads(
        command(
            [
                "cargo",
                "metadata",
                "--no-deps",
                "--format-version=1",
                "--manifest-path",
                manifest,
            ]
        )
    )
    binary = (
        Path(metadata["target_directory"])
        / "debug"
        / ("nir-python-oracle.exe" if os.name == "nt" else "nir-python-oracle")
    )

    return binary


class Oracle:
    """Run each independent matrix stage synchronously on fresh files."""

    def __init__(self, matrix, environment, binary):
        """Share the matrix, recorded environment, and built helper between stages."""
        self.matrix = matrix
        self.environment = environment
        self.binary = binary

    def rust_checks(self, path, name, variant):
        data = self.matrix.check(
            name,
            variant,
            "rust.read",
            lambda: json.loads(command([self.binary, "inspect", path])),
        )
        for check in ("validate_structure", "validate_parameters", "check_types"):
            self.matrix.check(
                name,
                variant,
                "rust." + check,
                lambda check=check: validate_result(data, check),
                rust_failure(name, check),
            )
        if data is not None:
            self.environment["rust_hdf5"] = data["hdf5"]

    def python_checks(self, path, name, variant):
        import nir

        for strict in (False, True):
            self.matrix.check(
                name,
                variant,
                f"python.read(type_check={strict})",
                lambda strict=strict: nir.read(path, type_check=strict),
                python_failure(name, strict),
            )

    def paper(self, fixture, scratch):
        import nir
        from nir.serialization import read_version

        name = fixture["file"]
        original = ROOT / "tests/fixtures" / name
        rewritten = scratch / name
        validate = name not in NESTED
        self.matrix.check(
            name, "original", "sha256", lambda: checksum(original, fixture["sha256"])
        )
        self.matrix.check(
            name,
            "rewrite",
            f"rust.write(validate={validate})",
            lambda: command(
                [
                    self.binary,
                    "rewrite",
                    original,
                    rewritten,
                    "validate" if validate else "no-validate",
                ]
            ),
        )
        for variant, path in (("original", original), ("rewrite", rewritten)):
            self.rust_checks(path, name, variant)
            self.python_checks(path, name, variant)
        self.matrix.check(
            name,
            "rewrite",
            "wire_version",
            lambda: equal(read_version(rewritten), read_version(original)),
        )
        # Nested graphs cannot be instantiated by the reference in either mode.
        # Their Rust graph equality is already asserted in the rewrite command.
        if name not in NESTED:
            self.matrix.check(
                name,
                "rewrite",
                "python.fields",
                lambda: equal(
                    nir.read(rewritten, type_check=False).to_dict(),
                    nir.read(original, type_check=False).to_dict(),
                ),
            )

    def synthetic_checks(self, path, variant, expected):
        import nir
        from nir.serialization import read_version

        self.rust_checks(path, "all_families", variant)
        self.matrix.check(
            "all_families",
            variant,
            "rust.expected_fields",
            lambda: command([self.binary, "assert-synthetic", path]),
        )
        self.matrix.check(
            "all_families",
            variant,
            "wire_version",
            lambda: equal(read_version(path), "1.0.8"),
        )
        for strict in (False, True):
            self.matrix.check(
                "all_families",
                variant,
                f"python.read(type_check={strict})",
                lambda strict=strict: nir.read(path, type_check=strict),
            )
            self.matrix.check(
                "all_families",
                variant,
                f"python.expected_fields(type_check={strict})",
                lambda strict=strict: equal(
                    nir.read(path, type_check=strict).to_dict(), expected.to_dict()
                ),
            )

    def fresh_graphs(self, scratch):
        import nir

        expected = synthetic()
        fresh = scratch / "python-synthetic.nir"
        emitted = scratch / "rust-synthetic.nir"
        self.matrix.check(
            "all_families",
            "python-written",
            "python.write",
            lambda: nir.write(fresh, expected),
        )
        self.matrix.check(
            "all_families",
            "rust-written",
            "rust.write",
            lambda: command([self.binary, "generate", emitted]),
        )
        for variant, path in (("python-written", fresh), ("rust-written", emitted)):
            self.synthetic_checks(path, variant, expected)


def run(matrix, environment, static_hdf5):
    oracle = Oracle(matrix, environment, prepare(environment, static_hdf5))
    inventory = tomllib.loads((ROOT / "tests/fixtures/MANIFEST.toml").read_text())[
        "fixture"
    ]
    environment["paper_sha256"] = {f["file"]: f["sha256"] for f in inventory}
    with tempfile.TemporaryDirectory(prefix="nir-python-oracle-") as tmp:
        scratch = Path(tmp)
        for fixture in inventory:
            oracle.paper(fixture, scratch)
        oracle.fresh_graphs(scratch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        choices=["target/python-oracle"],
        default="target/python-oracle",
        help="fixed destination inside the checkout (the only supported value)",
    )
    parser.add_argument(
        "--static-hdf5",
        action="store_true",
        help="build vendored Rust HDF5 + zlib instead of system HDF5",
    )
    args = parser.parse_args()
    matrix = Matrix()
    environment = {"python": platform.python_version()}
    try:
        run(matrix, environment, args.static_hdf5)
    except Exception as exc:
        matrix.rows.append(
            {
                "fixture": "harness",
                "variant": "setup",
                "check": "execution",
                "expected": "pass",
                "status": "FAIL",
                "detail": f"{type(exc).__name__}: {exc}",
                "issue": None,
            }
        )
    # The accepted CLI spelling documents the location; it is never a write path.
    return matrix.save(ROOT, environment)


if __name__ == "__main__":
    sys.exit(main())
