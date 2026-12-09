"""Every track carries the label of its oracle, the label quotes the code that builds the oracle,
and the committed leaderboard prints the label beside every regret. A track added without a label,
a label whose code moved, a page that drops a label, and a negative regret against an oracle that
is not a reference are caught here."""

import json
import re
from importlib.util import find_spec
from pathlib import Path
from typing import get_args

import pytest

from causaldyn_bench.leaderboard import save_results, to_markdown
from causaldyn_bench.oracles import (
    LEADERBOARD,
    ORACLES,
    WEAK,
    Oracle,
    OracleClass,
    oracle_line,
    oracle_of,
)
from causaldyn_bench.tracks import TrackResult

ROOT = Path(__file__).resolve().parents[1]


def _sections(board: str) -> dict[str, str]:
    sections = re.split(r"^## ", board, flags=re.MULTILINE)[1:]
    return {section.split("  (metric: ", 1)[0]: section for section in sections}


def _classes(entry: Oracle) -> set[str]:
    return {entry.oracle, *(cls for _, cls in entry.parts)}


def _mislabelled(board: str) -> list[str]:
    """Each section that does not state its track's label exactly once, before its table."""
    found = []
    for track, section in _sections(board).items():
        if track not in ORACLES:
            found.append(f"{track}: no label")
            continue
        head = section.split("\n| rank |", 1)[0].splitlines()
        stated = [line for line in section.splitlines() if line.startswith("oracle: ")]
        if stated != [oracle_line(track)] or oracle_line(track) not in head:
            found.append(f"{track}: the page states another")
    return found


def _unlabelled_regret(board: str) -> list[str]:
    """Each section that prints "regret" against a weak oracle without its label beside it."""
    return [
        track
        for track, section in _sections(board).items()
        if "regret" in section
        and (track not in ORACLES or _classes(ORACLES[track]) & WEAK)
        and oracle_line(track) not in section.split("\n| rank |", 1)[0].splitlines()
    ]


def test_the_committed_leaderboard_states_every_tracks_label_beside_its_heading() -> None:
    board = (ROOT / "results" / "leaderboard.md").read_text()
    rows = json.loads((ROOT / "results" / "leaderboard.json").read_text())
    tracks = list(_sections(board))
    assert len(tracks) == len({row["track"] for row in rows}) > 1
    assert _mislabelled(board) == []
    assert _unlabelled_regret(board) == []
    assert [row["oracle"] for row in rows] == [oracle_of(r["track"], r["method"]) for r in rows]
    on_page = {track for track, entry in ORACLES.items() if entry.report == LEADERBOARD}
    assert on_page == set(tracks)
    for track, entry in ORACLES.items():
        assert (ROOT / entry.report).is_file(), track


def test_a_page_that_drops_a_weak_label_is_caught() -> None:
    board = (ROOT / "results" / "leaderboard.md").read_text()
    dropped = board.replace(oracle_line("D-planner") + "\n", "")
    assert _unlabelled_regret(dropped) == ["D-planner"]
    assert _mislabelled(dropped) == ["D-planner: the page states another"]
    exact = board.replace(oracle_line("C-effect") + "\n", "")
    assert _unlabelled_regret(exact) == []  # its metric is an error, and its oracle is exact
    assert _mislabelled(exact) == ["C-effect: the page states another"]


def test_every_label_is_one_of_the_standards_classes_and_quotes_its_code() -> None:
    classes = set(get_args(OracleClass))
    assert len(classes) == 7 and classes >= WEAK
    for track, entry in ORACLES.items():
        assert _classes(entry) <= classes, track
        assert entry.seeds >= 1 and entry.estimand and entry.basis and entry.evidence, track
        for module, text in entry.evidence:
            spec = find_spec(module)
            assert spec is not None and spec.origin is not None, module
            assert "\n" not in text
            assert text in Path(spec.origin).read_text(), (
                f"{track}: {module} no longer reads {text!r}"
            )


def test_the_standard_lists_every_track_with_its_class() -> None:
    page = (ROOT / "docs" / "oracle-standard.md").read_text()
    rows = {
        line.split(" | ", 1)[0][3:-1]: line for line in page.splitlines() if line.startswith("| `")
    }
    for cls in get_args(OracleClass):
        assert f"| `{cls}` |" in page, cls
    for track, entry in ORACLES.items():
        assert track in rows, track
        for cls in _classes(entry):
            assert f"`{cls}`" in rows[track].split(" | ")[2], track
        assert f"| {entry.seeds} |" in rows[track], track


def test_a_negative_regret_raises_unless_the_oracle_is_a_reference_or_monte_carlo() -> None:
    below = -1e-9
    # Inventory's fractile is optimal in expectation; on its 5000 scored draws an order that reads
    # the draws costs 5.7e-5 less, so a negative regret there is noise, not a broken oracle.
    to_markdown([TrackResult("D-control", "inventory/causal-CHC", "regret", -5.7e-5)])
    to_markdown([TrackResult("M-allocation", "naive-MMM", "lift", below, False)])
    for track, method, metric in (
        ("D-adaptive-cv", "CHC-MPC", "regret"),
        ("D-interference", "equilibrium-CHC", "regret"),
        ("M-allocation", "CHC-adjusted", "regret"),
        ("D-control", "pricing/causal-CHC", "regret"),
        ("D-control", "support-shift/causal-CHC", "regret"),
        ("K-payoff", "adjusted-LP", "closed-loop regret"),
    ):
        with pytest.raises(ValueError, match="below a"):
            to_markdown([TrackResult(track, method, metric, below)])
    with pytest.raises(ValueError, match="has no oracle label"):
        to_markdown([TrackResult("Z-unlabelled", "m", "rmse", 0.1)])


def test_a_written_snapshot_holds_each_rows_oracle(tmp_path: Path) -> None:
    results = [
        TrackResult("D-control", "pricing/causal-CHC", "regret", 0.0009),
        TrackResult("D-control", "inventory/causal-CHC", "regret", 0.0),
        TrackResult("D-planner", "plant/cem", "regret", 0.002),
    ]
    out = save_results(results, out_dir=str(tmp_path))
    board = (out / "leaderboard.md").read_text()
    rows = json.loads((out / "leaderboard.json").read_text())
    assert [row["oracle"] for row in rows] == ["exact", "monte-carlo", "best-of-arms"]
    assert _mislabelled(board) == [] and _unlabelled_regret(board) == []
