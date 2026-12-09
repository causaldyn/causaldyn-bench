"""Level 2 of the reproduction kit: every regret a scored run recorded, recomputed from the plans
its records hold on worlds drawn again from their seeds, and held to the run's own within the
bench's tie (``docs/reproduction.md``).

    JAX_ENABLE_X64=1 uv run python scripts/recompute_regrets.py [--worlds DIR] ROOT [ROOT ...]

A root is one directory of a scored run as mixdyn's harness wrote it and as mixdyn's release v0.3.0
holds it:

* ``run.json``, the run's declaration, which names its family;
* ``scores.jsonl``, each world-rung's score, a line each, every arm's regret in it
  (:class:`~causaldyn_bench.scorecard.scoring.WorldRecord`);
* ``exports/family-<f>/<environment>/k<k>/world_<seed>.npz``, what every arm read of the world at
  the rung, as the bench exports it (:func:`causaldyn_bench.scorecard.observe.export`);
* ``records/<arm>/family-<f>/<environment>/k<k>/world_<seed>.json``, each arm's record of it, with
  the plan it chose under ``weekly``; the arm's directory is its name in lower case, every run of
  other characters one hyphen (:func:`slug`).

Each world is drawn again from its seed and its truth solved on this bench's oracle
(:mod:`causaldyn_bench.scorecard.truth`), once for all of its lines in every root handed. Every
arm's stored record is scored on that truth as the run scored it
(:func:`causaldyn_bench.scorecard.scoring.score_world`), the status quo and the equal split on the
truth alone. Each arm's regret, and its regret on the realised path where the line holds one, must
be the line's within :data:`~causaldyn_bench.budget_regret.TIE`, 1e-9 a euro of the budget, the
bench's tie between two regrets, so a match moves no verdict. Beside them each family's largest
move of the best plan's worth, per euro of the budget, is printed and held to nothing: every
regret carries it.

**What it does not do.** It fits nothing and runs no tool. It reads no response and no forecast:
the regrets are all it holds to the run's. It writes no export and compares no digest of anything
it draws. A record is scored only where it echoes the digest of its stored export, and an export
is read only where its stored digest is that of what it holds
(:func:`~causaldyn_bench.scorecard.observe.read`) and it names the line's world.

**Machine class.** A world drawn again moves in its last bits with numpy's AVX-512 kernels
(:func:`causaldyn_bench.scorecard.reproduce.machine_class`), and the best plan's worth with them by
at most 1.6e-12 of it (``tests/test_scorecard_truth.py``). So the tie is the tolerance on every
machine class. The script prints its machine class and versions; a regret beyond the tie on any
class is a finding, reported with its world, arm and size, and the tie is not widened.

**Family 15.** Its worlds are siMMMulator's records, which the bench reads from files and draws
from no seed (:mod:`causaldyn_bench.scorecard.simmmulator`), and the release does not hold them.
``--worlds`` names their directory, ``<seed>.json`` a world, each read only where its SHA-256 is
the one the bench pins; ``scripts/simmmulator_worlds.R`` writes them. A line whose world is not
there is counted and not recomputed.

**Arms not recomputed.** An arm of :data:`HARNESS` is scored by mixdyn's harness beside the bench's
scorer, and may carry a regret this bench does not compute: it is counted and not compared.

The exit status is 0 where every regret of every line is recomputed within the tie, 1 where one is
not, and 2 where none is beyond the tie but some line or arm was not recomputed.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from itertools import groupby
from pathlib import Path
from typing import Any, NamedTuple

import jax.numpy as jnp

from causaldyn_bench.budget_regret import TIE
from causaldyn_bench.scorecard.collinear import COLLINEAR
from causaldyn_bench.scorecard.confounded import CONFOUNDED
from causaldyn_bench.scorecard.drift import DRIFT
from causaldyn_bench.scorecard.family import Family, Truth
from causaldyn_bench.scorecard.few_geos import FEW_GEOS
from causaldyn_bench.scorecard.flat import FLAT
from causaldyn_bench.scorecard.geo import GEO
from causaldyn_bench.scorecard.long_term import LONG_TERM
from causaldyn_bench.scorecard.meridian import MERIDIAN
from causaldyn_bench.scorecard.observe import FIRST, read
from causaldyn_bench.scorecard.outside import OUTSIDE
from causaldyn_bench.scorecard.performance import PERFORMANCE
from causaldyn_bench.scorecard.promotions import PROMOTIONS
from causaldyn_bench.scorecard.pymc_marketing import PYMC_MARKETING
from causaldyn_bench.scorecard.reproduce import machine_class, versions
from causaldyn_bench.scorecard.robyn import ROBYN
from causaldyn_bench.scorecard.s_curves import S_CURVES
from causaldyn_bench.scorecard.scoring import BUILT_IN, ArmScore, _score, built_in
from causaldyn_bench.scorecard.short import SHORT
from causaldyn_bench.scorecard.simmmulator import FAMILY as SIMMMULATOR
from causaldyn_bench.scorecard.simmmulator import Simmmulator
from causaldyn_bench.scorecard.spillover import SPILLOVER
from causaldyn_bench.scorecard.track_m2 import TRACK_M2
from causaldyn_bench.scorecard.twins import TWINS

FAMILIES: Mapping[int, Family[Any]] = {
    0: TRACK_M2,
    1: DRIFT,
    2: CONFOUNDED,
    3: COLLINEAR,
    4: S_CURVES,
    5: PERFORMANCE,
    6: OUTSIDE,
    7: SHORT,
    8: GEO,
    9: SPILLOVER,
    10: FEW_GEOS,
    12: MERIDIAN,
    13: PYMC_MARKETING,
    14: ROBYN,
    17: TWINS,
    18: LONG_TERM,
    19: FLAT,
    20: PROMOTIONS,
}
"""The families whose worlds are drawn from a seed, by number: every family of M3, M4 and M5 but
family 15, whose worlds are files."""
HARNESS = frozenset({"flighting"})
"""Arms whose score mixdyn's harness replaces beside the bench's scorer: M3's ``flighting`` may
carry a schedule's regret against the best plan (``scorecard/arms/decisions.py``)."""
AXES = ("regret", "realised")  # an arm score's regrets, on the expected path and the realised one
SHOWN = 20  # the gaps beyond the tie printed
PROGRESS = 100  # the worlds between two lines of progress


def slug(arm: str) -> str:
    """An arm's name as the directory its records are kept in: lower case, every run of other
    characters one hyphen, as mixdyn's harness names it."""
    return re.sub(r"[^a-z0-9]+", "-", arm.lower()).strip("-")


@dataclass(frozen=True)
class Root:
    """One directory of a scored run, which holds one family's worlds."""

    path: Path
    family: int

    @classmethod
    def at(cls, path: Path) -> Root:
        return cls(path, int(json.loads((path / "run.json").read_text())["family"]))

    def export(self, line: Mapping[str, Any]) -> Path:
        return self._world(self.path / "exports", line).with_suffix(".npz")

    def record(self, arm: str, line: Mapping[str, Any]) -> Path:
        return self._world(self.path / "records" / slug(arm), line).with_suffix(".json")

    def _world(self, under: Path, line: Mapping[str, Any]) -> Path:
        where = under / f"family-{self.family}" / line["environment"] / f"k{line['k']}"
        return where / f"world_{line['seed']}"


@dataclass(frozen=True, order=True)
class Line:
    """Where one line of a root's ``scores.jsonl`` starts, beside the world it scores."""

    family: int
    environment: str
    seed: int
    k: int
    root: int  # its root's place among the roots handed
    offset: int

    @property
    def world(self) -> tuple[int, str, int]:
        return self.family, self.environment, self.seed


def lines(roots: list[Root]) -> list[Line]:
    """Every line of every root, ordered by world, so a world's lines in every root are read
    together; each is read again from its offset when it is checked, so no root is held whole."""
    out = []
    for r, root in enumerate(roots):
        with (root.path / "scores.jsonl").open("rb") as scores:
            for offset, raw in _offsets(scores):
                line = json.loads(raw)
                if line["family"] != root.family:
                    raise ValueError(f"{root.path} declares family {root.family}: {line['family']}")
                out.append(
                    Line(root.family, line["environment"], line["seed"], line["k"], r, offset)
                )
    return sorted(out)


def _offsets(scores: Any) -> Iterator[tuple[int, bytes]]:
    while True:
        offset = scores.tell()
        raw = scores.readline()
        if not raw:
            return
        yield offset, raw


@dataclass(frozen=True)
class Gap:
    """A regret recomputed beyond the tie of the line's or on one side only, or a line the bench
    refused to score, with its reason: on ``root``'s world ``seed`` of ``environment`` at rung
    ``k``."""

    root: str
    environment: str
    seed: int
    k: int
    what: str  # the arm and the axis, or the bench's reason
    stored: float | None = None
    recomputed: float | None = None

    @property
    def size(self) -> float:
        if self.stored is None or self.recomputed is None:
            return math.inf
        return abs(self.recomputed - self.stored)

    def __str__(self) -> str:
        where = f"{self.root} {self.environment} world {self.seed} k = {self.k}"
        if self.stored is None and self.recomputed is None:
            return f"{where}: {self.what}"
        return (
            f"{where}, {self.what}: {self.stored!r} stored, {self.recomputed!r} recomputed, "
            f"{self.size:.3g} apart"
        )


@dataclass
class Tally:
    """What one root's lines, or one family's, came to."""

    lines: int = 0
    compared: Counter[str] = field(default_factory=Counter)  # regrets compared, by axis
    largest: dict[str, float] = field(default_factory=lambda: dict.fromkeys(AXES, 0.0))
    beyond: list[Gap] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)  # lines or arms not recomputed, by why
    best: float = 0.0  # the best plan's largest move, per euro of the budget

    def add(self, other: Tally) -> None:
        self.lines += other.lines
        self.compared.update(other.compared)
        for axis in AXES:
            self.largest[axis] = max(self.largest[axis], other.largest[axis])
        self.beyond += other.beyond
        self.skipped.update(other.skipped)
        self.best = max(self.best, other.best)


def check(root: Root, line: Mapping[str, Any], truth: Truth) -> Tally:
    """``line``'s every regret recomputed on ``truth``, from the records and the export ``root``
    holds of the line's world.

    Raises:
        RuntimeError: the export names another world, a record was fitted to another export, or a
            plan beats the best plan.
    """
    where = str(root.path), line["environment"], line["seed"], line["k"]
    tally = Tally(lines=1, best=abs(truth.best.worth - line["best"]) / line["budget"])
    export = read(root.export(line))
    named = (export.family, export.environment, export.seed, export.k)
    if named != (root.family, line["environment"], line["seed"], line["k"]):
        raise RuntimeError(f"its export is family {named[0]}'s {named[1:]}")
    scored: dict[str, ArmScore] = built_in(truth)
    for arm in line["arms"]:
        if arm in BUILT_IN:
            continue
        if arm in HARNESS:
            tally.skipped[f"{arm}, scored by mixdyn's harness"] += 1
            continue
        record = json.loads(root.record(arm, line).read_text())
        if record["digest"] != export.digest(int(record.get("version", FIRST))):
            raise RuntimeError(f"{arm}'s record was fitted to another export")
        scored[arm] = _score(truth, record)
    for arm, score in scored.items():
        for axis in AXES:
            ours, theirs = getattr(score, axis), line["arms"][arm][axis]
            if ours is None and theirs is None:
                continue
            gap = Gap(*where, f"{arm}'s {axis}", theirs, ours)
            tally.compared[axis] += 1
            if gap.size > TIE:
                tally.beyond.append(gap)
            else:
                tally.largest[axis] = max(tally.largest[axis], gap.size)
    return tally


class Recomputed(NamedTuple):
    """A tally a root, by its path, and one a family, by its number."""

    roots: dict[str, Tally]
    families: dict[int, Tally]


def recompute(roots: list[Root], worlds: Path | None) -> Recomputed:
    """Every root's lines checked (:func:`check`), each world drawn and solved once. A world or a
    line the bench refuses to score is a gap with the bench's reason; a world whose record is not
    found is skipped."""
    tallies = {str(root.path): Tally() for root in roots}
    by_family: dict[int, Tally] = {}
    families: dict[int, Family[Any]] = dict(FAMILIES)
    if worlds is not None:
        families[SIMMMULATOR] = Simmmulator(worlds)
    held = lines(roots)
    read_lines = 0
    for done, ((f, environment, seed), group) in enumerate(
        groupby(held, key=lambda line: line.world), start=1
    ):
        at = [(place, roots[place.root]) for place in group]
        per = by_family.setdefault(f, Tally())
        family = families.get(f)
        truth: Truth | None = None
        skipped = refused = None
        if family is None and f == SIMMMULATOR:
            skipped = "family 15's worlds are files: --worlds names their directory"
        elif family is None:
            refused = f"this script draws no world of family {f}"
        else:
            try:
                truth = family.truth(family.world(environment, seed))
            except FileNotFoundError:
                skipped = f"no world record in {worlds}"
            except (RuntimeError, ValueError) as error:
                refused = f"the bench refused the world: {error}"
        for place, root in at:
            where = str(root.path), environment, seed, place.k
            if refused is not None:
                tally = Tally(lines=1, beyond=[Gap(*where, refused)])
            elif truth is None:
                tally = Tally(lines=1, skipped=Counter({str(skipped): 1}))
            else:
                with (root.path / "scores.jsonl").open("rb") as scores:
                    scores.seek(place.offset)
                    line = json.loads(scores.readline())
                try:
                    tally = check(root, line, truth)
                except (RuntimeError, ValueError) as error:
                    tally = Tally(lines=1, beyond=[Gap(*where, f"the bench refused it: {error}")])
            tallies[str(root.path)].add(tally)
            per.add(tally)
        read_lines += len(at)
        if done % PROGRESS == 0:
            print(f"  {done} worlds, {read_lines} of {len(held)} lines", flush=True)
    return Recomputed(tallies, by_family)


def _summary(name: str, tally: Tally) -> str:
    regret, realised = (tally.compared[axis] for axis in AXES)
    return (
        f"{name}: {tally.lines} lines; {regret} regrets and {realised} realised regrets compared, "
        f"the largest gaps within the tie {tally.largest['regret']:.3g} and "
        f"{tally.largest['realised']:.3g}; {len(tally.beyond)} beyond it"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("roots", type=Path, nargs="+", help="a scored run's directories")
    parser.add_argument("--worlds", type=Path, help="family 15's world records, <seed>.json each")
    args = parser.parse_args()
    if jnp.zeros(()).dtype != jnp.float64:
        raise SystemExit("the scorecard runs in double precision: set JAX_ENABLE_X64=1")
    began = time.perf_counter()
    held = ", ".join(f"{name} {version}" for name, version in versions().items())
    print(f"recompute_regrets on {machine_class()}; {held}; tie {TIE:g}", flush=True)
    found = recompute([Root.at(path) for path in args.roots], args.worlds)
    total = Tally()
    for name, tally in found.roots.items():
        total.add(tally)
        print(_summary(name, tally))
        for why, count in sorted(tally.skipped.items()):
            print(f"  not recomputed, {count}: {why}")
    for f, tally in sorted(found.families.items()):
        print(f"{_summary(f'family {f}', tally)}; the best plan moved by {tally.best:.3g} a euro")
    print(_summary("all", total))
    for gap in sorted(total.beyond, key=lambda gap: -gap.size)[:SHOWN]:
        print(f"  {gap}")
    print(f"{time.perf_counter() - began:.0f} s")
    if total.beyond:
        sys.exit(1)
    if total.skipped:
        sys.exit(2)
    print("recomputed")


if __name__ == "__main__":
    main()
