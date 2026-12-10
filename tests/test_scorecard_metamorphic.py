"""Metamorphic relations of the scorer: what a change of the input that the truth does not see does
to a score. Every scorecard verdict reads a plan through one function, ``scoring._score``, and a
look through :func:`~causaldyn_bench.scorecard.scoring.paired`; each relation holds them to it.

* **Permute the channels.** A world's cells, its box, its history, its returns and an arm's plan
  and export taken in another order, the oracle solved again: every score is the same, each
  channel's returns under its own name.
* **Rescale the currency.** Every spend and every sale ``c`` times, each curve read on the
  adstock ``c`` times, the oracle solved again: regret per euro, the claimed gain's error per euro,
  the forecast's CRPS in units of mean weekly sales, its MAPE and the response's returns do not
  move; how far a plan was moved into the box moves ``c`` times.
* **Relabel the weeks.** The quarter's weeks taken in another order in a forecast and its target:
  CRPS and MAPE are means over the weeks, and a plan holds one rate in every week.
* **Duplicate a world.** A world scored twice scores the same; every world of a look held again
  under a second environment leaves the paired mean, and widens its interval as Student's ``t``
  says it must.
* **Add an unused column to an export.** An array the reader does not read, added to an archived
  export, and a field the scorer does not read, added to a record, move nothing.

The relations are exact: no draw is made, so a score may move by rounding alone, a regret, read
against an oracle solved again, by less than the scorer's own tie, ``TIE`` per euro, and the
budget's shadow price, a slope read at the plan a solver found, by ``SLOPE`` of itself. The worlds
cover every path the oracle takes but the dynamic programme, which no family reaches: priced,
branch and bound with and without kinks and on a line, the grid, a realised path, and a geo world.
"""

import dataclasses
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from scipy.stats import t as student

from causaldyn_bench.budget_regret import TIE
from causaldyn_bench.endogenous_mmm import CURVES, Curve
from causaldyn_bench.lift_calibration import STARTS
from causaldyn_bench.scorecard.drift import DRIFT
from causaldyn_bench.scorecard.family import Family, Truth
from causaldyn_bench.scorecard.geo import GEO
from causaldyn_bench.scorecard.mapping import TOLERANCE, channels, residual
from causaldyn_bench.scorecard.observe import Observation, read
from causaldyn_bench.scorecard.observe import export as archive
from causaldyn_bench.scorecard.outside import OUTSIDE
from causaldyn_bench.scorecard.robyn import ROBYN
from causaldyn_bench.scorecard.s_curves import S_CURVES
from causaldyn_bench.scorecard.scoring import (
    ArmScore,
    _score,
    built_in,
    covariates,
    paired,
    score_world,
)
from causaldyn_bench.scorecard.simmmulator import Simmmulator
from causaldyn_bench.scorecard.track_m2 import TRACK_M2
from causaldyn_bench.scorecard.truth import Cell, GeoQuarter, oracle
from causaldyn_bench.scorecard.twins import TWINS

ROUNDING = 1e-12  # a relative gap two orders of the same sums can open, and far below any slip
# a slope read at a maximum held to TIE in worth: held to about the square root of that
SLOPE = TIE**0.5
CURRENCIES = (100.0, 1e-3)  # euros to cents, and thousands of euros to millions
TOP = len(STARTS)
SIMMMULATOR = Simmmulator(Path(__file__).resolve().parent / "fixtures" / "simmmulator")
WORLDS: dict[str, tuple[Family[Any], str, int]] = {
    "track-m2-priced": (TRACK_M2, "drawn", 905),
    "drift-realised": (DRIFT, "trend", 220100),
    "s-curves-bounded": (S_CURVES, "hill-2", 280000),
    "outside-kinked": (OUTSIDE, "cliff", 320000),
    "twins-line": (TWINS, "line", 540000),
    "robyn-gridded": (ROBYN, "genre", 480000),
    "simmmulator-realised": (SIMMMULATOR, "demo", 500000),
    "geo-cells": (GEO, "policy-0", 360000),
}


@dataclasses.dataclass(frozen=True)
class Case:
    """One world's truth, the export its arms read, where the response is read on it, and the
    records scored on it."""

    truth: Truth
    observation: Observation | None
    records: dict[str, dict[str, Any]]


def _response(observed, draws=8):
    """A response of ``draws`` Tanh draws whose parameters move from draw to draw, its
    decomposition chc's own on the export's spend."""
    names, spend = observed.channels, observed.spend
    rng = np.random.default_rng(7)
    parameters = {
        name: {
            "retention": rng.uniform(0.0, 0.9, draws).tolist(),
            "scale": (float(np.mean(spend[:, c])) * rng.uniform(0.3, 3.0, draws)).tolist(),
            "coefficient": rng.uniform(100.0, 900.0, draws).tolist(),
        }
        for c, name in enumerate(names)
    }
    response = {
        "kernel": "GeometricAdstock",
        "length": observed.kernel_length,
        "normalized": True,
        "curve": "Tanh",
        "draws": draws,
        "parameters": parameters,
    }
    with jax.enable_x64(True):
        built = channels({**response, "decomposition": {}}, names)
        returns = [[np.asarray(draw[c](spend[:, c])) for draw in built] for c in range(len(names))]
    response["decomposition"] = {
        "total": {name: [float(r.sum()) for r in returns[c]] for c, name in enumerate(names)},
        "held": [0, draws - 1],
        "weekly": {
            name: [returns[c][0].tolist(), returns[c][-1].tolist()] for c, name in enumerate(names)
        },
    }
    return response


def _records(truth, observation):
    """Plans of every kind a score reads: the status quo, the best plan, one inside the box, one
    off the budget and one outside the box, each moved, one a channel on a geo world, and a failed
    fit; each claims a gain with its interval and forecasts the quarter's sales."""
    quarter = truth.quarter
    inside = 0.3 * quarter.status_quo + 0.7 * quarter.equal_split()
    outside = quarter.status_quo.copy()
    outside[0] = 3.0 * quarter.upper[0]
    plans = {
        "status quo": quarter.status_quo,
        "best": truth.best.weekly,
        "inside": inside,
        "off the budget": 1.1 * quarter.status_quo,
        "outside the box": outside,
    }
    if isinstance(quarter, GeoQuarter):
        totals = np.bincount(quarter.channel, weights=inside)
        plans["by channel"] = totals * np.linspace(0.8, 1.2, totals.size)
    draws = truth.target * (1.0 + 0.05 * np.random.default_rng(11).standard_normal((40, 13)))
    common = {
        "gain": 0.02 * quarter.budget,
        "gain_interval": [0.0, 0.05 * quarter.budget],
        "forecast": draws.tolist(),
    }
    if observation is not None:
        common["response"] = _response(observation)
    records = {name: {"error": None, "weekly": list(w), **common} for name, w in plans.items()}
    records["failed"] = {"error": "RuntimeError: no start converged", "weekly": [], **common}
    return records


@pytest.fixture(scope="module", params=list(WORLDS), ids=list(WORLDS))
def case(request):
    family, environment, seed = WORLDS[request.param]
    world = family.world(environment, seed)
    truth = family.truth(world)
    # a geo world's response is the whole market's, not read cell by cell: its export is not read
    observation = None if isinstance(truth.quarter, GeoQuarter) else family.observe(world, 0)
    return Case(truth, observation, _records(truth, observation))


def _scores(truth, records, observation):
    with jax.enable_x64(True):
        scored = {name: _score(truth, record, observation) for name, record in records.items()}
    return scored | {f"built in: {name}": s for name, s in built_in(truth).items()}


def _close(ours, theirs, *, tolerance, scale=1.0):
    if ours is None or theirs is None:
        return ours is theirs
    return abs(theirs - scale * ours) <= tolerance * abs(scale * ours)


def _gaps(ours: ArmScore, theirs: ArmScore, money: float = 1.0) -> list[str]:
    """Where ``theirs`` is not ``ours`` with every amount of money ``money`` times: the regrets
    to the tie, everything else to rounding."""
    out = []
    for key in ("failure", "bounds", "covered", "unread", "roi_coverage", "mroi_coverage"):
        if getattr(ours, key) != getattr(theirs, key):
            out.append(f"{key}: {getattr(ours, key)!r} against {getattr(theirs, key)!r}")
    for key in ("regret", "realised", "uplift"):
        a, b = getattr(ours, key), getattr(theirs, key)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > TIE):
            out.append(f"{key}: {a!r} against {b!r}")
    for key in ("crps", "mape", "roi", "mroi", "roi_covered", "mroi_covered"):
        a, b = getattr(ours, key), getattr(theirs, key)
        if not _close(a, b, tolerance=ROUNDING):
            out.append(f"{key}: {a!r} against {b!r}")
    if not _close(ours.moved, theirs.moved, tolerance=ROUNDING * 1e3, scale=money):
        out.append(f"moved: {ours.moved!r} times {money:g} against {theirs.moved!r}")
    if (ours.returns is None) != (theirs.returns is None):
        out.append("returns: read on one side alone")
    elif ours.returns is not None and theirs.returns is not None:
        for name, kinds in ours.returns.items():
            for kind, values in kinds.items():
                other = theirs.returns[name][kind]
                if not all(
                    _close(a, b, tolerance=ROUNDING) for a, b in zip(values, other, strict=True)
                ):
                    out.append(f"{name}'s {kind}: {values} against {other}")
    return out


def _covariates_gaps(ours, theirs):
    out = []
    for key in ("status quo", "equal split"):
        if abs(ours[key] - theirs[key]) > TIE:
            out.append(f"{key}: {ours[key]!r} against {theirs[key]!r}")
    if not _close(ours["return"], theirs["return"], tolerance=ROUNDING):
        out.append(f"return: {ours['return']!r} against {theirs['return']!r}")
    price = (ours["price"], theirs["price"])
    if not (np.isnan(price).all() or _close(*price, tolerance=SLOPE)):
        out.append(f"price: {price[0]!r} against {price[1]!r}")
    return out


def _resolved(truth, quarter, change_cells, **fields):
    """``truth`` on ``quarter`` with every cell changed by ``change_cells``, the oracle solved
    again on the expected path and on the realised one."""
    expected = tuple(change_cells(truth.cells))
    realised = None if truth.realised is None else tuple(change_cells(truth.realised))
    return dataclasses.replace(
        truth,
        quarter=quarter,
        cells=expected,
        best=oracle(expected, quarter),
        realised=realised,
        hindsight=None if realised is None else oracle(realised, quarter),
        **fields,
    )


# -- permute the channels


def _orders(n):
    return {"shift": np.roll(np.arange(n), 1), "reverse": np.arange(n)[::-1]}


def _permuted(case, order, relabel):
    """The case with cell ``order[i]`` as cell ``i``, and on a geo world channel ``c`` named
    ``relabel[c]``: a geo channel's plan, its returns and its cells' channels follow it."""
    truth, quarter = case.truth, case.truth.quarter
    moved = {
        "lower": quarter.lower[order],
        "upper": quarter.upper[order],
        "status_quo": quarter.status_quo[order],
        "history": quarter.history[:, order],
    }
    if isinstance(quarter, GeoQuarter):
        named = [int(relabel[c]) for c in quarter.channel]
        moved |= {"channel": tuple(named[i] for i in order), "people": quarter.people[order]}
    by_channel = np.argsort(relabel)
    returns = dataclasses.replace(
        truth.returns,
        roi=truth.returns.roi[by_channel],
        marginal=truth.returns.marginal[by_channel],
    )
    ours = _resolved(
        truth,
        dataclasses.replace(quarter, **moved),
        lambda cells: [cells[i] for i in order],
        returns=returns,
    )
    observation = case.observation
    if observation is not None:
        observation = dataclasses.replace(
            observation,
            channels=tuple(observation.channels[i] for i in order),
            spend=observation.spend[:, order],
            lower=observation.lower[order],
            upper=observation.upper[order],
            status_quo=observation.status_quo[order],
            impressions=(
                None if observation.impressions is None else observation.impressions[:, order]
            ),
        )
    records = {}
    for name, record in case.records.items():
        weekly = np.asarray(record["weekly"])
        if weekly.size == quarter.status_quo.size:
            weekly = weekly[order]
        elif weekly.size:
            weekly = weekly[by_channel]
        records[name] = record | {"weekly": list(weekly)}
    return ours, observation, records


@pytest.mark.parametrize("order_name", ["shift", "reverse"])
def test_permuting_the_channels_moves_no_score(case, order_name):
    n = case.truth.quarter.status_quo.size
    order = _orders(n)[order_name]
    channels = len(case.truth.returns.roi)
    relabel = order if channels == n else _orders(channels)[order_name]
    truth, observation, records = _permuted(case, order, np.argsort(relabel))
    ours = _scores(case.truth, case.records, case.observation)
    theirs = _scores(truth, records, observation)
    gaps = {name: found for name in ours if (found := _gaps(ours[name], theirs[name]))}
    assert gaps == {}
    assert _covariates_gaps(covariates(case.truth), covariates(truth)) == []


# -- rescale the currency


def _stretched(curve: Curve, c: float) -> Curve:
    """``curve`` read on an adstock ``c`` times: its value at ``a / c``."""
    bend = curve.bend
    return Curve(
        lambda a, scale: curve.value(np.asarray(a, dtype=float) / c, scale),
        lambda a, scale: curve.slope(np.asarray(a, dtype=float) / c, scale) / c,
        curve.concave,
        None if bend is None else (lambda scale: bend(scale) / c**2),
        tuple(c * kink for kink in curve.kinks),
    )


def _rescaled_cell(cell: Cell, c: float) -> Cell:
    """A cell in a currency ``c`` times: its carry and its effect ``c`` times. A curve of
    ``lambda a`` is read at ``lambda / c``, so its bend is held to its own law in ``lambda``;
    any other is stretched."""
    if any(cell.curve is known for known in CURVES.values()):
        curve, scale = cell.curve, cell.scale / c
    else:
        curve, scale = _stretched(cell.curve, c), cell.scale
    return Cell(c * cell.carry, cell.reach, curve, scale, c * cell.effect, cell.unit)


def _rescaled_response(response, c):
    parameters = {
        name: p
        | {"scale": [c * s for s in p["scale"]], "coefficient": [c * b for b in p["coefficient"]]}
        for name, p in response["parameters"].items()
    }
    decomposition = response["decomposition"]
    return response | {
        "parameters": parameters,
        "decomposition": decomposition
        | {
            "total": {n: [c * v for v in t] for n, t in decomposition["total"].items()},
            "weekly": {
                n: [[c * v for v in week] for week in held]
                for n, held in decomposition["weekly"].items()
            },
        },
    }


def _rescaled(case, c):
    truth, quarter = case.truth, case.truth.quarter
    ours = _resolved(
        truth,
        dataclasses.replace(
            quarter,
            budget=c * quarter.budget,
            lower=c * quarter.lower,
            upper=c * quarter.upper,
            status_quo=c * quarter.status_quo,
            history=c * quarter.history,
        ),
        lambda cells: [_rescaled_cell(cell, c) for cell in cells],
        target=c * truth.target,
        scale=c * truth.scale,
    )
    observation = case.observation
    if observation is not None:
        observation = dataclasses.replace(
            observation,
            sales=c * observation.sales,
            spend=c * observation.spend,
            budget=c * observation.budget,
            lower=c * observation.lower,
            upper=c * observation.upper,
            status_quo=c * observation.status_quo,
            lift=dataclasses.replace(
                observation.lift,
                x=c * observation.lift.x,
                delta_x=c * observation.lift.delta_x,
                delta_y=c * observation.lift.delta_y,
                sigma=c * observation.lift.sigma,
                gaps=None if observation.lift.gaps is None else c * observation.lift.gaps,
            ),
        )
    records = {}
    for name, record in case.records.items():
        records[name] = record | {
            "weekly": [c * w for w in record["weekly"]],
            "gain": c * record["gain"],
            "gain_interval": [c * g for g in record["gain_interval"]],
            "forecast": (c * np.asarray(record["forecast"])).tolist(),
        }
        if "response" in record:
            records[name]["response"] = _rescaled_response(record["response"], c)
    return ours, observation, records


@pytest.mark.parametrize("c", CURRENCIES, ids=["cents", "millions"])
def test_rescaling_the_currency_moves_no_score_per_euro(case, c):
    truth, observation, records = _rescaled(case, c)
    if observation is not None:
        with jax.enable_x64(True):
            assert residual(records["inside"]["response"], observation) <= TOLERANCE
    ours = _scores(case.truth, case.records, case.observation)
    theirs = _scores(truth, records, observation)
    gaps = {name: found for name in ours if (found := _gaps(ours[name], theirs[name], c))}
    assert gaps == {}
    assert _covariates_gaps(covariates(case.truth), covariates(truth)) == []


# -- relabel the weeks


def test_relabelling_the_quarters_weeks_moves_no_score(case):
    weeks = np.random.default_rng(5).permutation(case.truth.target.size)
    truth = dataclasses.replace(case.truth, target=case.truth.target[weeks])
    records = {
        name: record | {"forecast": np.asarray(record["forecast"])[:, weeks].tolist()}
        for name, record in case.records.items()
    }
    ours = _scores(case.truth, case.records, case.observation)
    theirs = _scores(truth, records, case.observation)
    assert {name: found for name in ours if (found := _gaps(ours[name], theirs[name]))} == {}
    assert ours["inside"].crps is not None and ours["inside"].mape is not None


# -- duplicate a world


@pytest.fixture(scope="module")
def pilots():
    return [
        score_world(TRACK_M2, "drawn", seed, TOP, {}, pilot=True)
        for seed in TRACK_M2.pilots["drawn"][:6]
    ]


def test_a_world_scored_twice_scores_the_same(pilots):
    again = score_world(TRACK_M2, "drawn", pilots[0].seed, TOP, {}, pilot=True)
    assert again == pilots[0]
    assert again.as_json() == pilots[0].as_json()


def test_a_look_whose_worlds_are_each_held_twice_keeps_its_mean_and_widens_as_t_says(pilots):
    n = len(pilots)
    copies = [dataclasses.replace(r, environment="drawn, again") for r in pilots]
    once = paired(pilots, "status quo", "equal split", n)
    twice = paired([*pilots, *copies], "status quo", "equal split", n)
    assert twice.difference.mean == pytest.approx(once.difference.mean, rel=ROUNDING, abs=0.0)
    assert (twice.lower, twice.tied, twice.higher) == (
        2 * once.lower,
        2 * once.tied,
        2 * once.higher,
    )
    # a sample of n held twice: the same squares about the same mean, over 2n - 1 and 2n
    widened = student.ppf(0.975, 2 * n - 1) / student.ppf(0.975, n - 1)
    widened *= np.sqrt((n - 1) / (2 * n - 1))
    half = once.difference.interval[1] - once.difference.mean
    again = twice.difference.interval[1] - twice.difference.mean
    assert again == pytest.approx(widened * half, rel=1e-9, abs=0.0)


# -- add an unused column to an export


def test_an_unused_column_in_an_export_or_a_record_moves_no_score(tmp_path):
    seed = TRACK_M2.pilots["drawn"][0]
    observed = TRACK_M2.observe(TRACK_M2.world("drawn", seed), TOP)
    path = archive(observed, tmp_path)
    with np.load(path) as saved:
        fields = dict(saved)
    widened = tmp_path / "widened" / path.name
    widened.parent.mkdir()
    np.savez(widened, allow_pickle=False, unused=np.arange(7.0), **fields)
    kept = read(widened)
    assert kept.digest() == observed.digest()
    plan = {
        "digest": observed.digest(),
        "version": observed.version,
        "error": None,
        "weekly": list(1.05 * observed.status_quo),
        "gain": 1.0,
    }
    fresh = score_world(TRACK_M2, "drawn", seed, TOP, {"x": plan}, pilot=True)
    assert (
        score_world(TRACK_M2, "drawn", seed, TOP, {"x": plan}, pilot=True, archived=kept) == fresh
    )
    noted = score_world(
        TRACK_M2, "drawn", seed, TOP, {"x": plan | {"unused": [1, 2, 3]}}, pilot=True
    )
    ours, theirs = fresh.arms["x"], noted.arms["x"]
    assert theirs.record == ours.record | {"unused": [1, 2, 3]}
    assert dataclasses.replace(theirs, record=ours.record) == ours
    assert dataclasses.replace(noted, arms=fresh.arms) == fresh
