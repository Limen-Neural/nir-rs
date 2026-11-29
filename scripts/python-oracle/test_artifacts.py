# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regression checks for fixed artifact boundaries and report rollback."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from matrix import Matrix, artifact_directory


class ArtifactTests(unittest.TestCase):
    def test_publication_failure_restores_previous_report_set(self):
        for existing in (False, True):
            for failed_name in ("compatibility.json", "compatibility.md"):
                with self.subTest(existing=existing, failed_name=failed_name):
                    self.check_publication_failure(existing, failed_name)

    def check_publication_failure(self, existing, failed_name):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = artifact_directory(root)
            matrix = Matrix()
            if existing:
                matrix.save(root, {"run": "previous"})
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            real_replace = Path.replace

            def fail_publication(source, destination):
                if (
                    source.parent.name.startswith(".reports-")
                    and source.name == failed_name
                ):
                    raise OSError("publication failed")
                return real_replace(source, destination)

            with patch.object(Path, "replace", fail_publication):
                with self.assertRaisesRegex(OSError, "publication failed"):
                    matrix.save(root, {"run": "new"})
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)

    def test_staging_failure_leaves_previous_reports_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix = Matrix()
            matrix.save(root, {"run": "previous"})
            output = root / "target/python-oracle"
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            real_write = Path.write_text

            def fail_markdown(path, content, **kwargs):
                if path.name == "compatibility.md":
                    raise OSError("staging failed")
                return real_write(path, content, **kwargs)

            with patch.object(Path, "write_text", fail_markdown):
                with self.assertRaisesRegex(OSError, "staging failed"):
                    matrix.save(root, {"run": "new"})
            self.assertEqual({p.name: p.read_bytes() for p in output.iterdir()}, before)

    def test_failed_rollback_retains_previous_report_backups(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            matrix = Matrix()
            matrix.save(root, {"run": "previous"})
            output = root / "target/python-oracle"
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            real_replace = Path.replace

            def fail_publication_and_rollback(source, destination):
                if source.parent.name.startswith(".reports-") and source.name in (
                    "compatibility.md",
                    "compatibility.json.previous",
                ):
                    raise OSError("replacement failed")
                return real_replace(source, destination)

            with patch.object(Path, "replace", fail_publication_and_rollback):
                with self.assertRaisesRegex(RuntimeError, "backups retained at"):
                    matrix.save(root, {"run": "new"})
            (staging,) = output.glob(".reports-*")
            for name, content in before.items():
                self.assertEqual((staging / (name + ".previous")).read_bytes(), content)

    @unittest.skipUnless(os.name == "nt", "Windows junction regression")
    def test_windows_junctions_are_rejected_at_both_directory_components(self):
        for component in ("target", "target/python-oracle"):
            with self.subTest(component=component):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory) / "checkout"
                    outside = Path(directory) / "outside"
                    root.mkdir()
                    outside.mkdir()
                    link = root / component
                    link.parent.mkdir(parents=True, exist_ok=True)
                    sentinel = outside / "compatibility.json"
                    sentinel.write_text("outside report")
                    command = Path(os.environ["SystemRoot"]) / "System32/cmd.exe"
                    subprocess.run(
                        [str(command), "/c", "mklink", "/J", str(link), str(outside)],
                        check=True,
                        capture_output=True,
                    )
                    try:
                        self.assertTrue(link.is_junction())
                        self.assertFalse(link.is_symlink())
                        with self.assertRaisesRegex(ValueError, "junction"):
                            Matrix().save(root, {})
                        self.assertEqual(sentinel.read_text(), "outside report")
                        self.assertEqual(list(outside.iterdir()), [sentinel])
                    finally:
                        link.rmdir()


if __name__ == "__main__":
    unittest.main()
