# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fail-closed matrix accounting and artifact rendering."""

import contextlib
import io
import json
import re
import shutil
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
        write_artifacts(
            output,
            {
                "compatibility.json": json.dumps(report, indent=2, sort_keys=True)
                + "\n",
                "compatibility.md": "\n".join(lines) + "\n",
            },
        )
        return 1 if counts.get("FAIL", 0) or counts.get("XPASS", 0) else 0


def artifact_directory(repository_root):
    """Create the fixed artifact location; directory links are not followed."""
    directory = repository_root.resolve(strict=True)
    for component in ("target", "python-oracle"):
        directory = directory / component
        if directory.is_symlink() or directory.is_junction():
            raise ValueError(
                f"artifact directory must not be a symlink or junction: {directory}"
            )
        directory.mkdir(exist_ok=True)
    return directory


def write_artifact(directory, name, content):
    """Replace one fixed-name report using the same staged publication path."""
    write_artifacts(directory, {name: content})


def write_artifacts(directory, contents):
    """
    Stage reports together and restore previous files on publication errors.

    Individual renames are atomic; concurrent readers and process crashes are
    outside this local rollback guarantee. Failed rollback retains its backups.
    """
    staging = Path(tempfile.mkdtemp(dir=directory, prefix=".reports-"))
    backups = {}
    published = []
    cleanup = True
    try:
        for name, content in contents.items():
            (staging / name).write_text(content, encoding="utf-8")
        publish_reports(directory, staging, backups, published)
    except OSError:
        try:
            restore_reports(backups, published)
        except OSError as error:
            cleanup = False
            raise RuntimeError(
                f"report rollback failed; backups retained at {staging}"
            ) from error
        raise
    finally:
        if cleanup:
            shutil.rmtree(staging)


def publish_reports(directory, staging, backups, published):
    """Keep original entries beside staged files until every rename succeeds."""
    for staged in sorted(staging.iterdir()):
        destination = directory / staged.name
        if destination.is_dir():
            raise IsADirectoryError(f"report destination is a directory: {destination}")
        if destination.exists() or destination.is_symlink():
            backup = staging / (staged.name + ".previous")
            destination.replace(backup)
            backups[destination] = backup
        staged.replace(destination)
        published.append(destination)


def restore_reports(backups, published):
    """Remove new reports and put each previous directory entry back."""
    for destination in reversed(published):
        destination.unlink()
    for destination, backup in backups.items():
        backup.replace(destination)
