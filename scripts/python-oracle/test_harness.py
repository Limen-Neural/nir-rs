# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in checks of failure accounting and field assertions (never Cargo tests)."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graphs import equal
from matrix import Matrix, write_artifact
from run import python_failure, rust_failure


class OracleTests(unittest.TestCase):
    def test_known_failure_requires_matching_diagnostic(self):
        matrix = Matrix()

        def missing():
            raise ValueError("missing node lif")

        def unrelated():
            raise OSError("could not open file")

        matrix.check(
            ("nested", "original", "python"), missing, r"ValueError: missing node lif"
        )
        matrix.check(
            ("nested", "rewrite", "python"), unrelated, r"ValueError: missing node lif"
        )
        matrix.check(
            ("nested", "fixed", "python"), lambda: None, r"ValueError: missing node lif"
        )
        self.assertEqual([r["status"] for r in matrix.rows], ["XFAIL", "FAIL", "XPASS"])
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 1)
            report = json.loads(
                (
                    Path(directory) / "target/python-oracle/compatibility.json"
                ).read_text()
            )
            self.assertEqual(report["summary"], {"XFAIL": 1, "FAIL": 1, "XPASS": 1})

    def test_observed_diagnostics_match_production_expectations(self):
        nested = (
            "braille_noDelay_bias_zero_subgraph.nir",
            "braille_noDelay_noBias_subtract_subgraph.nir",
        )
        python_nested = (
            "Edge ('input', 'lif') references destination node 'lif' "
            "which does not exist in the graph. "
            "Available nodes: ['input', 'lif1', 'lin', 'output']"
        )
        rust_nested = 'invalid graph: in subgraph "lif1": missing node: lif'
        cases = [
            (
                name,
                f"python.read(type_check={strict})",
                python_nested,
                python_failure(name, strict),
            )
            for name in nested
            for strict in (False, True)
        ] + [
            (name, "rust." + check, rust_nested, rust_failure(name, check))
            for name in nested
            for check in ("validate_structure", "check_types")
        ] + [
            (
                "lif_rockpool.nir",
                "python.read(type_check=True)",
                "Type inference error: type mismatch: 1_LIFNeuronTorch.output: [[1]] -> output.input: [[1 1 1]]",
                python_failure("lif_rockpool.nir", True),
            ),
            (
                "lif_rockpool.nir",
                "rust.check_types",
                "type check failed: type mismatch: 1_LIFNeuronTorch (LIF).output [1] -> output (Output).input [1, 1, 1]",
                rust_failure("lif_rockpool.nir", "check_types"),
            ),
        ]
        matrix = Matrix()
        for name, check, diagnostic, expected in cases:
            with self.subTest(fixture=name, check=check):
                self.assertIsNotNone(expected)

                def failure():
                    raise ValueError(diagnostic)

                matrix.check((name, "original", check), failure, expected)
                self.assertEqual(matrix.rows[-1]["status"], "XFAIL")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 0)
            report = json.loads(
                (Path(directory) / "target/python-oracle/compatibility.json").read_text()
            )
            self.assertEqual(report["summary"], {"XFAIL": len(cases)})

    def test_known_failure_rejects_longer_node_name(self):
        matrix = Matrix()

        def different_node():
            raise ValueError(
                'invalid graph: in subgraph "lif1": missing node: lif_extra'
            )

        matrix.check(
            ("nested", "rewrite", "rust.validate_structure"),
            different_node,
            rust_failure(
                "braille_noDelay_bias_zero_subgraph.nir", "validate_structure"
            ),
        )
        self.assertEqual(matrix.rows[0]["status"], "FAIL")

    def test_xpass_alone_is_fatal(self):
        matrix = Matrix()
        matrix.check(("fixed", "original", "python"), lambda: None, "old failure")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 1)

    def test_expected_failure_alone_is_success(self):
        matrix = Matrix()

        def failure():
            raise ValueError("known")

        matrix.check(("nested", "original", "python"), failure, "ValueError: known")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 0)

    def test_reports_create_and_replace_only_named_artifacts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix = Matrix()
            self.assertEqual(matrix.save(root, {"run": 1}), 0)
            output = root / "target/python-oracle"
            unrelated = output / "notes.txt"
            unrelated.write_text("keep this local note", encoding="utf-8")
            self.assertEqual(matrix.save(root, {"run": 2}), 0)
            report = json.loads((output / "compatibility.json").read_text())
            self.assertEqual(report["environment"], {"run": 2})
            self.assertEqual(unrelated.read_text(), "keep this local note")
            self.assertEqual(
                sorted(p.name for p in output.iterdir()),
                ["compatibility.json", "compatibility.md", "notes.txt"],
            )

    def test_failed_report_replacement_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            report = output / "compatibility.json"
            report.write_text("previous report", encoding="utf-8")
            with patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    write_artifact(output, "compatibility.json", "new report")
            self.assertEqual(report.read_text(), "previous report")
            self.assertEqual(list(output.iterdir()), [report])

    def test_field_shape_dtype_and_value_changes_are_rejected(self):
        import numpy as np

        expected = np.array([0.5, 2.0], dtype=np.float32)
        for bad in (expected.reshape(1, 2), expected.astype(np.float64), expected + 1):
            with self.assertRaises(AssertionError):
                equal({"scale": bad}, {"scale": expected})
        equal({"scale": expected.copy()}, {"scale": expected})


if __name__ == "__main__":
    unittest.main()
