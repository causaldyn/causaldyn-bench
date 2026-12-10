"""Level 2 of the reproduction kit, ``scripts/recompute_regrets.py``: a run's stored records give
its stored regrets again within the tie, and a planted change to one stored plan is caught, named
by its world and its arm.

The committed run under ``tests/fixtures/recompute_regrets/f1`` is two pilot worlds of family 1's
walk at rung 0, in the layout mixdyn's harness writes: :func:`_write` wrote it, scoring an arm
halfway between the status quo and the best plan and an arm whose fit failed. The worlds are drawn
again from their seeds on whatever machine runs the test, so the committed regrets hold within the
tie on any machine class.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import jax
import numpy as np

from causaldyn_bench.budget_regret import TIE
from causaldyn_bench.scorecard.drift import DRIFT
from causaldyn_bench.scorecard.family import number
from causaldyn_bench.scorecard.observe import export, read
from causaldyn_bench.scorecard.scoring import score_world

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "recompute_regrets.py"
_SPEC = importlib.util.spec_from_file_location("recompute_regrets", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
recompute_regrets = importlib.util.module_from_spec(_SPEC)
# dataclasses resolve a module's annotations through sys.modules
sys.modules[_SPEC.name] = recompute_regrets
_SPEC.loader.exec_module(recompute_regrets)

COMMITTED = Path(__file__).resolve().parent / "fixtures" / "recompute_regrets" / "f1"
ENVIRONMENT = "walk"
K = 0


def _write(root: Path) -> None:
    """A run of family 1's first two pilot walk worlds at rung :data:`K`, as mixdyn's harness lays
    one out: its declaration, each world's export, each arm's record and each world's score."""
    f = number(DRIFT)
    (root / "run.json").write_text(
        json.dumps({"family": f, "environments": [ENVIRONMENT], "worlds": 2, "pilot": True})
    )
    lines = []
    for seed in DRIFT.pilots[ENVIRONMENT][:2]:
        world = DRIFT.world(ENVIRONMENT, seed)
        observation = DRIFT.observe(world, K)
        path = export(observation, root / "exports" / f"family-{f}" / ENVIRONMENT / f"k{K}")
        truth = DRIFT.truth(world)
        signed = {"version": observation.version, "seed": seed, "digest": observation.digest()}
        halfway = (truth.best.weekly + truth.quarter.status_quo) / 2.0
        records = {
            "halfway": signed | {"error": None, "weekly": halfway.tolist()},
            "failed": signed | {"error": "RuntimeError: a fit that raised"},
        }
        for arm, record in records.items():
            held = root / "records" / arm / f"family-{f}" / ENVIRONMENT / f"k{K}"
            held.mkdir(parents=True, exist_ok=True)
            (held / f"world_{seed}.json").write_text(json.dumps(record))
        scored = score_world(DRIFT, ENVIRONMENT, seed, K, records, pilot=True, archived=read(path))
        lines.append(json.dumps(scored.as_json(), allow_nan=False) + "\n")
    (root / "scores.jsonl").write_text("".join(lines))


def _recompute(root: Path):
    with jax.enable_x64(True):
        return recompute_regrets.recompute([recompute_regrets.Root.at(root)], None).roots[str(root)]


def _whole(tally) -> None:
    assert tally.beyond == [] and not tally.skipped
    assert tally.lines == 2
    # every arm's regret on both paths: the two recorded arms beside the status quo and the split
    assert tally.compared == {"regret": 8, "realised": 8}
    assert max(tally.largest.values()) <= TIE


def test_the_committed_run_gives_its_regrets_again() -> None:
    _whole(_recompute(COMMITTED))


def test_a_run_written_here_gives_its_regrets_again(tmp_path: Path) -> None:
    with jax.enable_x64(True):
        _write(tmp_path)
    _whole(_recompute(tmp_path))


def test_a_planted_change_to_one_stored_plan_is_caught(tmp_path: Path) -> None:
    """A thousandth of the weekly budget moved from one channel to another in one record."""
    planted = tmp_path / "f1"
    shutil.copytree(COMMITTED, planted)
    seed = DRIFT.pilots[ENVIRONMENT][1]
    path = (
        planted / "records" / "halfway" / "family-1" / ENVIRONMENT / f"k{K}" / f"world_{seed}.json"
    )
    record = json.loads(path.read_text())
    weekly = np.asarray(record["weekly"])
    moved = 1e-3 * weekly.sum()
    weekly[0] += moved
    weekly[1] -= moved
    path.write_text(json.dumps(record | {"weekly": weekly.tolist()}))
    tally = _recompute(planted)
    caught = {(gap.seed, gap.what) for gap in tally.beyond}
    assert caught == {(seed, "halfway's regret"), (seed, "halfway's realised")}
    assert all(TIE < gap.size < 0.05 for gap in tally.beyond)
    assert not tally.skipped and tally.lines == 2


def test_a_record_of_another_export_is_refused(tmp_path: Path) -> None:
    planted = tmp_path / "f1"
    shutil.copytree(COMMITTED, planted)
    seed = DRIFT.pilots[ENVIRONMENT][0]
    path = (
        planted / "records" / "failed" / "family-1" / ENVIRONMENT / f"k{K}" / f"world_{seed}.json"
    )
    path.write_text(json.dumps(json.loads(path.read_text()) | {"digest": "0" * 16}))
    (gap,) = _recompute(planted).beyond
    assert gap.seed == seed and "fitted to another export" in gap.what


def test_an_arm_s_directory_is_its_name_as_the_harness_writes_it() -> None:
    assert recompute_regrets.slug("margin held") == "margin-held"
    assert recompute_regrets.slug("PyMC-Marketing") == "pymc-marketing"
    assert recompute_regrets.slug("dlm plug-in, split by population") == (
        "dlm-plug-in-split-by-population"
    )
