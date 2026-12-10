"""Track R's arms: six ways to set a scored day's fare factors, each from a stated information set.

**The protocol.** A world's logging days run under the dithered logger, ``policies.Dithered``: the
status quo's rule plus a Gaussian draw a zone and period, the rule's factor and where the box cut
the draw kept beside the outcomes. From those days alone each arm sets a scored day: another sample
of the case study, with riders of its own. The scored day then runs once under every arm on the
same riders, so two arms' revenues differ by their factors alone.

**The arms**, each with what it reads of the logging days:

1. ``status_quo``: the surge rule, ``policies.Surge``. It reads nothing and fits nothing.
2. ``list_fare``: factor 1 everywhere, the most a price that never discounts can give up.
3. ``predictive``: in each zone and period, the accepted riders regressed on the factor over the
   logging days by least squares. It reads the factors and the outcomes, not the logger's record of
   its draws, and adjusts for nothing: the rule raised the factor where demand ran ahead of the
   fleet, so the slope it reads carries the demand with it.
4. ``naive_causal``: in each zone and period, the accepted riders regressed on the logger's draw,
   over the days the box did not cut it. The draw is independent of everything else in the cell, so
   its slope is the cell's response to the factor; the cell's line passes through its mean factor
   and mean riders. It assumes no spillover between zones or periods.
5. ``chc``: :mod:`causaldyn_bench.track_r.chc_arm`, the one arm not frozen here.
6. ``reference``: knows the riders' law, each zone's median ratio and the spread, and prices each
   zone at its static revenue peak, ``f* = m exp(sd z*)``, where ``z*`` solves the hazard equation
   ``phi(z) = sd (1 - Phi(z))`` (``scripts/track_r_peak.mac``: ``f* = 0.74789 m`` at ``sd = 0.4``).
   It ignores the fleet. Its label is ``reference``: a stated rule, not an optimum.

Arms 3 and 4 plan each cell alone on their own lines, with one multiplier for the day's guardrail
(:func:`plan_cells`). Where their lines say no factor in the box meets the guardrail, they play the
status quo, and the record says so.

**What a fitted arm expects of the scored day** (:func:`forecast`), from the logging days alone:
the requests of each zone and period, the mean over the logging days of the scored day's date, or
over all of them where none shares it; the list fare a rider who takes an offer pays at factor 1;
and the status quo's accepted share, read as the logger's. The guardrail it plans for is that share
less :data:`MARGIN`, of the requests it expects.

**Frozen.** Every arm but ``chc`` is frozen with this file before the CHC arm sees a scored day:
``results/track_r/arms_frozen.json`` records its SHA-256, and ``tests/test_track_r_arms.py`` holds
the two together. A change here after that is a dated deviation in that record.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from causaldyn_bench.track_r.panel import SHARED, Day
from causaldyn_bench.track_r.policies import BOX

MARGIN = 0.01  # the guardrail: an accepted share at most one point under the status quo's
ARMS = ("status_quo", "list_fare", "predictive", "naive_causal", "chc", "reference")
SURGE: dict[str, Any] = {"kind": "surge"}
LIST_FARE: dict[str, Any] = {"kind": "constant", "factor": 1.0}
_BRACKET = 1e12  # cents a rider: the most the guardrail's multiplier is searched to


@dataclass(frozen=True)
class Log:
    """One world's logging days, each array ``(days, 96, zones)``.

    ``accepted_list_fares`` are the list fares of the riders who took an offer, in cents;
    ``dither`` is the logger's draw, 0 on a cell the box cut, where ``clipped`` is True.
    """

    world: int
    day_files: tuple[str, ...]
    factors: np.ndarray
    accepted: np.ndarray
    requests: np.ndarray
    accepted_list_fares: np.ndarray
    dither: np.ndarray
    clipped: np.ndarray
    medians: np.ndarray
    sd: float

    @classmethod
    def from_days(cls, days: Sequence[Day]) -> Log:
        """The logger's days of one world.

        Raises:
            ValueError: on fewer than two days, days of different worlds, plants or zones, or a
                day the dithered logger did not set throughout.
        """
        if len(days) < 2:
            raise ValueError("a log needs two days or more: a cell's slope is read across days")
        first = days[0]
        for day in days:
            if day.log != "full":
                raise ValueError(
                    f"world {day.meta['world']} day {day.meta['day']}: the dithered logger did "
                    "not set every period, so the day has no instrument"
                )
            for key in ("world", *SHARED):
                if day.meta[key] != first.meta[key]:
                    raise ValueError(
                        f"day {day.meta['day']} has {key} {day.meta[key]!r}, day "
                        f"{first.meta['day']} {first.meta[key]!r}: a log is one world's plant"
                    )
            if day.zones != first.zones or day.meta["medians"] != first.meta["medians"]:
                raise ValueError(
                    f"day {day.meta['day']} has other zones than day {first.meta['day']}"
                )

        def stack(name: str) -> np.ndarray:
            return np.stack([day.arrays[name] for day in days])

        clipped = stack("clipped") > 0.5
        factors = stack("factors")
        return cls(
            world=int(first.meta["world"]),
            day_files=tuple(str(day.meta["day_file"]) for day in days),
            factors=factors,
            accepted=stack("accepted"),
            requests=stack("requests"),
            accepted_list_fares=stack("list_fares") - stack("lost_list_fares"),
            dither=np.where(clipped, 0.0, factors - stack("base")),
            clipped=clipped,
            medians=np.asarray(first.meta["medians"], dtype=np.float64),
            sd=float(first.meta["sd"]),
        )


@dataclass(frozen=True)
class Forecast:
    """What a fitted arm expects of a scored day, each array ``(96, zones)``."""

    requests: np.ndarray
    list_fare: np.ndarray  # cents a rider who takes an offer pays at factor 1
    share: float  # the status quo's accepted share, read as the logger's

    @property
    def lower(self) -> float:
        """The fewest accepted riders the guardrail allows on the requests expected."""
        return (self.share - MARGIN) * float(self.requests.sum())


def date_of(day_file: str) -> str:
    """``2018-11-12`` of ``2018-11-12_sample_5_3.csv``."""
    return day_file.split("_sample")[0]


def forecast(log: Log, day_file: str) -> Forecast:
    """The scored day ``day_file`` as the logging days foretell it.

    A cell where no logging day saw a rider take an offer reads its zone's list fare, and a zone
    with none the log's.

    Raises:
        ValueError: where no rider took an offer on any logging day.
    """
    taken, paid = log.accepted.sum(axis=0), log.accepted_list_fares.sum(axis=0)
    if taken.sum() <= 0:
        raise ValueError(f"world {log.world}: no rider took an offer on any logging day")
    overall = paid.sum() / taken.sum()
    by_zone = np.divide(
        paid.sum(axis=0),
        taken.sum(axis=0),
        out=np.full(taken.shape[1], overall),
        where=taken.sum(axis=0) > 0,
    )
    list_fare = np.divide(
        paid, taken, out=np.broadcast_to(by_zone, taken.shape).copy(), where=taken > 0
    )
    same = [i for i, name in enumerate(log.day_files) if date_of(name) == date_of(day_file)]
    requests = log.requests[same].mean(axis=0) if same else log.requests.mean(axis=0)
    return Forecast(requests, list_fare, float(log.accepted.sum() / log.requests.sum()))


@dataclass(frozen=True)
class Plan:
    """An arm's decision for one scored day: a rule of ``policies``, as ``day.py``'s ``--policy``
    reads it, or a schedule ``(96, zones)``.

    ``status`` is ``rule`` for the two arms that fit nothing, ``planned`` where an arm's plan is
    played, and otherwise why a fitted arm plays the status quo instead.
    """

    arm: str
    status: str
    schedule: np.ndarray | None = None
    rule: dict[str, Any] | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"no arm {self.arm!r}; the arms are {ARMS}")
        if (self.schedule is None) == (self.rule is None):
            raise ValueError("a plan is a rule or a schedule, not both and not neither")
        if self.schedule is not None and (
            np.any(self.schedule < BOX[0]) or np.any(self.schedule > BOX[1])
        ):
            raise ValueError(f"{self.arm}'s schedule leaves the box {BOX}")


def status_quo() -> Plan:
    return Plan("status_quo", "rule", rule=SURGE)


def list_fare() -> Plan:
    return Plan("list_fare", "rule", rule=LIST_FARE)


def peak_ratio(sd: float) -> float:
    """``f* / m``: where ``f (1 - Phi(ln(f / m) / sd))``, a zone's revenue from a rider offered a
    ride, peaks, over the zone's median ratio ``m``. ``z* = ln(f* / m) / sd`` solves
    ``phi(z) / (1 - Phi(z)) = sd``; the hazard rises in ``z``, so the root is the one peak."""

    def excess(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) / float(ndtr(-z)) - sd

    return math.exp(sd * brentq(excess, -10.0, 10.0, xtol=1e-14, rtol=1e-15))


def reference(log: Log) -> Plan:
    """Each zone at its static revenue peak under the riders' law, in every period."""
    ratio = peak_ratio(log.sd)
    factors = np.clip(log.medians * ratio, *BOX)
    return Plan(
        "reference",
        "planned",
        schedule=np.tile(factors, (log.factors.shape[1], 1)),
        detail={"peak_ratio": ratio, "medians": log.medians.tolist()},
    )


def plan_cells(
    level: np.ndarray,
    slope: np.ndarray,
    fare: np.ndarray,
    lower: float,
    held: np.ndarray | None = None,
) -> tuple[np.ndarray, float] | None:
    """Each cell's factor in the box, planned alone on its line, with one multiplier for the day.

    At factor ``f`` a cell expects ``level + slope f`` riders to take an offer, each paying ``f``
    times ``fare``. For a multiplier ``lam`` on the guardrail each cell maximises
    ``(fare f + lam)(level + slope f)``: inside the box where its slope is negative, at the better
    end of the box otherwise. A cell where ``held`` is finite stays there. The riders the cells
    expect rise with ``lam``, so the least ``lam`` whose plan expects at least ``lower`` riders is
    found by bisection.

    Returns:
        The factors and the multiplier, or None where no multiplier up to :data:`_BRACKET` meets
        the guardrail on these lines.
    """
    lo, hi = BOX
    keep = np.isfinite(held) if held is not None else np.zeros(level.shape, dtype=bool)

    def best(lam: float) -> np.ndarray:
        def worth(f: float) -> np.ndarray:
            return (fare * f + lam) * (level + slope * f)

        bowed = (slope < 0) & ~keep
        peak = np.divide(
            -(fare * level + lam * slope),
            2.0 * fare * slope,
            out=np.zeros(level.shape),
            where=bowed,
        )
        factors = np.where(bowed, np.clip(peak, lo, hi), np.where(worth(hi) > worth(lo), hi, lo))
        return np.where(keep, held, factors) if held is not None else factors

    def riders(lam: float) -> float:
        return float((level + slope * best(lam)).sum())

    if riders(0.0) >= lower:
        return best(0.0), 0.0
    high = 1.0
    while riders(high) < lower:
        high *= 2.0
        if high > _BRACKET:
            return None
    low = 0.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        if riders(middle) >= lower:
            high = middle
        else:
            low = middle
    return best(high), high


def _cell_lines(
    regressor: np.ndarray, log: Log, used: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per cell over the days ``used`` marks: the slope of the accepted riders on ``regressor``,
    the level of the line with that slope through the mean factor and the mean riders, that mean
    factor, and where the regressor moved at all."""
    weight = used.astype(np.float64)
    days = weight.sum(axis=0)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.divide(
            (weight * values).sum(axis=0), days, out=np.zeros(days.shape), where=days > 0
        )

    centred = regressor - mean(regressor)
    spread = (weight * centred * centred).sum(axis=0)
    moved = spread > 0.0
    slope = np.divide(
        (weight * centred * (log.accepted - mean(log.accepted))).sum(axis=0),
        spread,
        out=np.zeros(spread.shape),
        where=moved,
    )
    factor = mean(log.factors)
    return mean(log.accepted) - slope * factor, slope, factor, moved


def _cellwise(arm: str, log: Log, day_file: str, regressor: np.ndarray, used: np.ndarray) -> Plan:
    expected = forecast(log, day_file)
    level, slope, factor, moved = _cell_lines(regressor, log, used)
    logged = log.requests.mean(axis=0)
    scale = np.divide(expected.requests, logged, out=np.zeros(logged.shape), where=logged > 0)
    planned = plan_cells(
        scale * level,
        scale * slope,
        expected.list_fare,
        expected.lower,
        held=np.where(moved, np.nan, factor),
    )
    detail = {
        "cells_unidentified": int((~moved).sum()),
        "cells_rising": int(((slope >= 0) & moved).sum()),
        "share": expected.share,
        "lower": expected.lower,
    }
    if planned is None:
        return Plan(arm, "infeasible", rule=SURGE, detail=detail)
    factors, multiplier = planned
    return Plan(arm, "planned", schedule=factors, detail=detail | {"multiplier": multiplier})


def predictive(log: Log, day_file: str) -> Plan:
    """Least squares of the riders on the factor in each cell; the logger's draws unread."""
    return _cellwise("predictive", log, day_file, log.factors, np.ones(log.factors.shape, bool))


def naive_causal(log: Log, day_file: str) -> Plan:
    """The riders on the logger's draw in each cell, over the days the box did not cut it."""
    return _cellwise("naive_causal", log, day_file, log.dither, ~log.clipped)
