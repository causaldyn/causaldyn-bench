"""The rival re-pin pilot's reading: its pairs, their interval and the trigger fixed first."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_PATH = ROOT / "scripts" / "rival_repin_pilot.py"
_SPEC = importlib.util.spec_from_file_location("rival_repin_pilot", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
pilot = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = pilot
_SPEC.loader.exec_module(pilot)

TRIGGER = ROOT / "results" / "rival_repin" / "trigger.json"


def _stored(regret: float | None) -> dict[str, object]:
    return {"regret": regret, "failure": None if regret is not None else "ValueError"}


def _work(
    tmp_path: Path,
    old: Sequence[float | None],
    new: Sequence[float | None],
    failure: str = "no record",
) -> Path:
    """Family 6 at k = 4, one environment, PyMC-Marketing's old and new regrets a world."""
    work = tmp_path / "f6"
    work.mkdir()
    worlds = [
        {
            "environment": "cliff",
            "seed": seed,
            "index": seed,
            "oracle": False,
            "stored": {
                "4": {"world": {}, "rivals": {"pymc-marketing": _stored(o), "meridian": None}}
            },
        }
        for seed, o in enumerate(old)
    ]
    (work / "plan.json").write_text(json.dumps({"family": 6, "worlds": worlds}))
    lines = [
        {
            "tool": "pymc-marketing",
            "label": "1.5.0",
            "environment": "cliff",
            "seed": seed,
            "k": 4,
            "regret": n,
            "failure": None if n is not None else failure,
        }
        for seed, n in enumerate(new)
    ]
    (work / "scores.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))
    return work


def _read(work: Path, floor: int = 30) -> None:
    args = argparse.Namespace(
        work=[work], new=[["pymc-marketing", "1.5.0"]], trigger=TRIGGER, out=None, floor=floor
    )
    pilot.table(args)


def test_the_pairs_leave_a_failure_on_either_side_out(tmp_path, capsys):
    work = _work(tmp_path, old=[0.10, None, 0.12, 0.11], new=[0.09, 0.08, None, 0.10])
    _read(work)
    printed = capsys.readouterr().out
    # two pairs, each 0.01 below the old: one failure each side, counted on its side
    assert "| 6 | 4 | pymc-marketing | 1.5.0 | 2 (2) | 1 / 1 | 0 | -0.0100" in printed


@pytest.mark.parametrize(
    ("fall", "fires"),
    [(0.0050, False), (0.0100, True)],
    ids=["within the slack", "past the slack"],
)
def test_the_trigger_fires_where_the_fall_exceeds_the_slack(tmp_path, capsys, fall, fires):
    # family 6 at k = 4 against PyMC-Marketing has the least slack the trigger fixed: 0.0073
    old = [0.10 + 0.001 * i for i in range(4)]
    work = _work(tmp_path, old=old, new=[o - fall for o in old])
    _read(work, floor=1)
    printed = capsys.readouterr().out
    assert ("M6 justified for family 6 k = 4 (pymc-marketing)" in printed) is fires
    assert ("| 0.0073 | yes" in printed) is fires


def test_the_slack_is_the_margin_less_each_claimed_upper_end():
    trigger = json.loads(TRIGGER.read_text())
    for row in trigger["slack"]:
        if row["slack"] is None:
            assert row["upper_end"] is None
            continue
        assert abs(float(trigger["margin"]) - float(row["upper_end"]) - float(row["slack"])) < 1e-12


def test_a_cell_with_a_cap_killed_fit_is_not_read(tmp_path, capsys):
    # the fall past the slack is over the survivors alone, so it neither fires nor is imputed
    work = _work(tmp_path, old=[0.10, 0.11, 0.12], new=[0.05, 0.06, None], failure="cap-killed")
    _read(work, floor=1)
    printed = capsys.readouterr().out
    assert "M6 justified" not in printed
    assert "not read at 4 GiB: family 6 k = 4 (pymc-marketing)" in printed
    assert "| 2 (2) | 0 / 0 | 1 | -0.0500 [" in printed
    assert "survivors only | 0.0073 | not read at 4 GiB |" in printed
