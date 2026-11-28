# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed matrix accounting and artifact rendering."""

import contextlib
import io
import json
import re
from collections import Counter

ISSUE = "https://linear.app/rpd-34/issue/LIM-1311"


class Matrix:
    def __init__(self):
        """Accumulate every observed outcome, including expected failures."""
        self.rows = []

    def check(self, fixture, variant, check, action, known=None):
        row = dict(
            fixture=fixture,
            variant=variant,
            check=check,
            expected="failure" if known else "pass",
            expected_diagnostic=known,
            issue=ISSUE if known else None,
        )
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

    def save(self, output, environment):
        output.mkdir(parents=True, exist_ok=True)
        counts = dict(Counter(row["status"] for row in self.rows))
        report = dict(
            schema_version=1, environment=environment, summary=counts, rows=self.rows
        )
        (output / "compatibility.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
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
        (output / "compatibility.md").write_text("\n".join(lines) + "\n")
        return 1 if counts.get("FAIL", 0) or counts.get("XPASS", 0) else 0
