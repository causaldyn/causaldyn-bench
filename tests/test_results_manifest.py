"""Every file git tracks under ``results/`` has a row in ``docs/results-manifest.csv``: the command
that wrote it, the bench commit, the library version, the precision, the machine class and its
status, which ``docs/results-policy.md`` defines. A result file committed without a row, a row whose
file is gone, and a path the README names without a row fail here, each named."""

from __future__ import annotations

import csv
import fnmatch
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "docs" / "results-manifest.csv"
COLUMNS = [
    "path",
    "status",
    "successor",
    "command",
    "bench_commit",
    "chc",
    "precision",
    "machine",
    "note",
]
ALLOWED = {
    "status": re.compile(r"frozen|current|superseded"),
    "command": re.compile(r".+"),
    "bench_commit": re.compile(r"[0-9a-f]{7,40}|unknown"),
    "chc": re.compile(r"[0-9]+\.[0-9]+\.[0-9]+|none|unknown"),
    "precision": re.compile(r"float32|float64|both|none|unknown"),
    "machine": re.compile(r".+"),
}
# A path in backticks, in a link or in a recipe's comment; its `{md,json}` groups are expanded.
NAMED = re.compile(r"(?<![\w/])results/[\w./{},*+-]*[\w/}*]")


def _read() -> tuple[list[str], list[dict[str, str]]]:
    """The manifest's header and its rows."""
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


HEADER, ROWS = _read()
PATHS = {row["path"] for row in ROWS}


def _tracked() -> set[str]:
    """Every file git tracks under ``results/``."""
    listing = subprocess.run(
        ["git", "ls-files", "-z", "results"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    return {name.decode() for name in listing.split(b"\0") if name}


def _expanded(path: str) -> list[str]:
    """``path`` with every ``{a,b}`` group expanded."""
    group = re.search(r"\{([^{}]*)\}", path)
    if group is None:
        return [path]
    return [
        expanded
        for choice in group[1].split(",")
        for expanded in _expanded(path[: group.start()] + choice + path[group.end() :])
    ]


def _named() -> set[str]:
    """Every path under ``results/`` the README names."""
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    return {path for found in NAMED.findall(text) for path in _expanded(found)}


def _listed(path: str) -> bool:
    """A row's path is ``path``, matches it as a glob, or lies under it as a directory."""
    under = path.rstrip("/") + "/"
    return any(fnmatch.fnmatchcase(p, path) or p.startswith(under) for p in PATHS)


def _successor_holds(row: dict[str, str]) -> bool:
    """A superseded row names a file that has a row; any other row names none."""
    if row["status"] == "superseded":
        return row["successor"] in PATHS
    return row["successor"] == ""


def test_the_manifest_has_its_columns() -> None:
    assert HEADER == COLUMNS


def test_every_tracked_result_file_has_a_row() -> None:
    missing = sorted(_tracked() - PATHS)
    assert not missing, (
        f"no row in docs/results-manifest.csv for {', '.join(missing)}: add one for each, "
        "as docs/results-policy.md says"
    )


def test_every_row_names_a_tracked_result_file() -> None:
    stale = sorted(PATHS - _tracked())
    assert not stale, f"rows in docs/results-manifest.csv for no tracked file: {', '.join(stale)}"


def test_the_rows_are_unique_and_sorted_by_path() -> None:
    paths = [row["path"] for row in ROWS]
    assert paths == sorted(set(paths))


def test_every_value_is_one_the_policy_allows() -> None:
    wrong = [
        f"{row['path']}: {column} {row[column]!r}"
        for row in ROWS
        for column, allowed in ALLOWED.items()
        if not allowed.fullmatch(row[column])
    ]
    assert wrong == []


def test_a_row_names_a_successor_exactly_when_it_is_superseded() -> None:
    wrong = [
        f"{row['path']}: {row['status']}, successor {row['successor']!r}"
        for row in ROWS
        if not _successor_holds(row)
    ]
    assert wrong == []


def test_the_readme_names_only_files_with_a_row() -> None:
    unlisted = sorted(path for path in _named() if not _listed(path))
    assert not unlisted, f"README.md names {', '.join(unlisted)}, which no manifest row lists"


def test_the_readme_scan_finds_what_it_must() -> None:
    # A pattern that matched nothing would pass on any README.
    assert {
        "results/leaderboard.md",
        "results/track_h_markets_v4_x64.json",
        "results/dither_persistence/",
    } <= _named()
