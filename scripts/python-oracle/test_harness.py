# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in checks of failure accounting and field assertions (never Cargo tests)."""

import json
import tempfile
import unittest
from pathlib import Path

from graphs import equal
from matrix import Matrix
from run import rust_failure


class OracleTests(unittest.TestCase):
    def test_known_failure_requires_matching_diagnostic(self):
        matrix = Matrix()

        def missing():
            raise ValueError("missing node lif")

        def unrelated():
            raise OSError("could not open file")

        matrix.check(
            "nested", "original", "python", missing, r"ValueError: missing node lif"
        )
        matrix.check(
            "nested", "rewrite", "python", unrelated, r"ValueError: missing node lif"
        )
        matrix.check(
            "nested", "fixed", "python", lambda: None, r"ValueError: missing node lif"
        )
        self.assertEqual([r["status"] for r in matrix.rows], ["XFAIL", "FAIL", "XPASS"])
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 1)
            report = json.loads((Path(directory) / "compatibility.json").read_text())
            self.assertEqual(report["summary"], {"XFAIL": 1, "FAIL": 1, "XPASS": 1})

    def test_known_failure_rejects_longer_node_name(self):
        matrix = Matrix()

        def different_node():
            raise ValueError(
                'invalid graph: in subgraph "lif1": missing node: lif_extra'
            )

        matrix.check(
            "nested",
            "rewrite",
            "rust.validate_structure",
            different_node,
            rust_failure(
                "braille_noDelay_bias_zero_subgraph.nir", "validate_structure"
            ),
        )
        self.assertEqual(matrix.rows[0]["status"], "FAIL")

    def test_xpass_alone_is_fatal(self):
        matrix = Matrix()
        matrix.check("fixed", "original", "python", lambda: None, "old failure")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 1)

    def test_expected_failure_alone_is_success(self):
        matrix = Matrix()

        def failure():
            raise ValueError("known")

        matrix.check("nested", "original", "python", failure, "ValueError: known")
        with tempfile.TemporaryDirectory() as directory:
            self.assertEqual(matrix.save(Path(directory), {}), 0)

    def test_field_shape_dtype_and_value_changes_are_rejected(self):
        import numpy as np

        expected = np.array([0.5, 2.0], dtype=np.float32)
        for bad in (expected.reshape(1, 2), expected.astype(np.float64), expected + 1):
            with self.assertRaises(AssertionError):
                equal({"scale": bad}, {"scale": expected})
        equal({"scale": expected.copy()}, {"scale": expected})


if __name__ == "__main__":
    unittest.main()
