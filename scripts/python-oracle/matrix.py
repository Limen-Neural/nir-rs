# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed matrix accounting and artifact rendering."""

import contextlib
import io
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

ISSUE = "https://linear.app/rpd-34/issue/LIM-1311"


class Matrix:
    def __init__(self):
        """Accumulate every observed outcome, including expected failures."""
        self.rows = []

    def check(self, case, action, known=None):
        """Run one (fixture, variant, check) case and retain its result."""
        fixture, variant, check = case
        row = {
            "fixture": fixture,
            "variant": variant,
            "check": check,
            "expected": "failure" if known else "pass",
            "expected_diagnostic": known,
            "issue": ISSUE if known else None,
        }
        try:
            # Reference graph inference can print; preserve it as row evidence.
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                result = action()
            row.update(
                status="XPASS" if known else "PASS", detail=output.getvalue().strip()
            )
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            row.update(
                status="XFAIL" if known and re.fullmatch(known, detail) else "FAIL",
                detail=detail,
            )
            result = None
        self.rows.append(row)
        print(f"{row['status']:5} {fixture} / {variant} / {check}")
        return result

    def save(self, repository_root, environment):
        """Save fixed report names under this checkout's artifact directory."""
        output = artifact_directory(repository_root)
        counts = dict(Counter(row["status"] for row in self.rows))
        report = {
            "schema_version": 1,
            "environment": environment,
            "summary": counts,
            "rows": self.rows,
        }
        write_artifact(
            output,
            "compatibility.json",
            json.dumps(report, indent=2, sort_keys=True) + "\n",
        )
        lines = [
            "# Python NIR 1.0.8 interoperability",
            "",
            f"Tracked by {ISSUE}",
            "",
            "```json",
            json.dumps(environment, indent=2, sort_keys=True),
            "```",
            "",
            f"Results: {counts}",
            "",
            "| Fixture | Variant | Check | Status | Detail |",
            "|---|---|---|---|---|",
        ]
        for row in self.rows:
            cells = [
                str(row[k]).replace("|", "\\|").replace("\n", "<br>")
                for k in ("fixture", "variant", "check", "status", "detail")
            ]
            lines.append("| " + " | ".join(cells) + " |")
        write_artifact(output, "compatibility.md", "\n".join(lines) + "\n")
        return 1 if counts.get("FAIL", 0) or counts.get("XPASS", 0) else 0


def artifact_directory(repository_root):
    """Create the fixed artifact location; directory links are not followed."""
    directory = repository_root.resolve(strict=True)
    for component in ("target", "python-oracle"):
        directory = directory / component
        if directory.is_symlink():
            raise ValueError(f"artifact directory must not be a symlink: {directory}")
        directory.mkdir(exist_ok=True)
    return directory


def write_artifact(directory, name, content):
    """Replace one fixed-name report atomically using a sibling temporary file."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".report-", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(content)
        temporary.replace(directory / name)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
