"""Privacy check of AGENTS.md rule 9 (SPEC §12.4).

Scans the versioned files and fails on local paths, e-mail addresses, ``.env``
files, data files outside the bundled synthetic datasets and database
connection strings.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Files that quote the forbidden patterns to define the rule ([DECISIÓN] SPEC §12.4).
# They are exempt only from the path and connection patterns.
RULE_DOCUMENTS = {"AGENTS.md", "docs/SPEC.md", "tests/test_privacy.py"}

EMAIL_ALLOWLIST: set[str] = set()

DATA_DIR = "src/enredado/datasets/data/"
DATA_SUFFIXES = {".csv", ".xlsx", ".xls", ".parquet", ".json", ".tsv", ".feather"}
NON_DATA_JSON = {".pre-commit-hooks.json"}

PATH_PATTERN = re.compile(r"[A-Za-z]:[\\/]Users[\\/]|(?<![\w.])/home/\w|(?<![\w.])/Users/\w")
CONNECTION_PATTERN = re.compile(r"neo4j(\+s)?://|bolt://|password\s*=", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")


def _versioned_files() -> list[str]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available; the pre-commit hook covers this case")
    return [f for f in out.splitlines() if (ROOT / f).is_file()]


FILES = _versioned_files()


def _text(name: str) -> str | None:
    data = (ROOT / name).read_bytes()
    if b"\0" in data[:4096]:
        return None
    return data.decode("utf-8", errors="replace")


def test_no_env_files() -> None:
    env = [f for f in FILES if Path(f).name == ".env" or Path(f).name.startswith(".env.")]
    assert not env, f"credential files are versioned: {env}"


def test_data_files_only_in_bundled_datasets() -> None:
    bad = [
        f
        for f in FILES
        if Path(f).suffix.lower() in DATA_SUFFIXES
        and not f.startswith(DATA_DIR)
        and Path(f).name not in NON_DATA_JSON
    ]
    assert not bad, f"data files outside {DATA_DIR}: {bad}"


@pytest.mark.parametrize("name", FILES)
def test_file_has_no_private_information(name: str) -> None:
    text = _text(name)
    if text is None:
        return
    problems = []
    if name not in RULE_DOCUMENTS:
        if m := PATH_PATTERN.search(text):
            problems.append(f"local path {m.group(0)!r}")
        if m := CONNECTION_PATTERN.search(text):
            problems.append(f"database connection {m.group(0)!r}")
    emails = {m.group(0) for m in EMAIL_PATTERN.finditer(text)} - EMAIL_ALLOWLIST
    if emails:
        problems.append(f"e-mail addresses {sorted(emails)}")
    assert not problems, f"{name}: {'; '.join(problems)} (AGENTS.md rule 9)"
