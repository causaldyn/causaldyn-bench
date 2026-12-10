"""The scorecard's oracle: the best plan in the box at the budget, for any number of cells, each
with an effect that may move over the quarter.

A *cell* is one thing a plan spends on: one of Track M v2's channels, a channel in one geo, or a
channel bought nationally (:func:`geo_cells`). Its spend is one weekly level held over the
quarter's 13 weeks, and its adstock over the quarter and the kernel's tail after it,
``H = 13 + L - 1`` weeks, is affine in that level: the history's carryover plus the level times the
reach of one unit a week. Its worth is what it returns over those weeks,

    worth(w) = sum_t effect_t * curve(carry_t + w * reach_t),

with ``effect`` a path over the ``H`` weeks: the channel's constant coefficient where the effect
holds still, as on Track M v2, and a law's expected path where it drifts. A plan's worth is the
sum of its cells'.

The best plan in the box at the budget:

* where every cell is concave, a concave curve with an effect never negative, and none is a line,
  exact for any number of cells: at a price ``mu`` per euro each cell spends where its slope over
  the quarter meets ``13 mu``, or sits at an end of its box, and ``mu`` is found by bisection where
  the plan spends the budget. A line's slope does not fall, so its spend jumps from one end of its
  box to the other at its slope's price, and no price spends the budget: a cell of bend 0 goes to
  the bound;
* otherwise, where every cell's curve states its bend (:attr:`Curve.bend
  <causaldyn_bench.endogenous_mmm.Curve.bend>`), as every curve of
  :data:`~causaldyn_bench.endogenous_mmm.CURVES` does, and the kinks its slope drops at, exact for
  any number of cells to a gap of :data:`GAP` per euro of the budget, a tenth of a tie: Falk and
  Soland's branch and bound (:func:`_bounded`);
* otherwise, for up to three cells, every split on a grid of 401 points a side of every cell's box
  but the last's, the last spending the rest, refined by SLSQP from the grid's best points, each
  some points from the others: Track M v2's searched plan;
* for more cells, a max-plus dynamic programme over 2 000 steps of the budget above the cells'
  floors, the cells taken in turn, refined by SLSQP from its best plan.

Written apart from :mod:`chc.allocation`, whose plans it scores, and apart from
:func:`causaldyn_bench.mmm_decision.oracle`, which it reproduces: on every committed Track M v2
world a test holds its worth and the status quo's regret to the budgets run's ``TIE``.
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from chc.geo_world import GeoMediaWorld
from chc.response import Hill, MichaelisMenten, Saturation, Tanh
from numpy.typing import ArrayLike
from scipy.optimize import brentq, minimize

from causaldyn_bench.endogenous_mmm import (
    CURVES,
    LN3,
    YEAR,
    Curve,
    MediaMixWorld,
    Series,
    Vector,
)
from causaldyn_bench.mmm_decision import BOX, GRID, PLANNED, STARTS, Plan, Quarter

STEPS = 2_000  # the dynamic programme's steps of the budget above the cells' floors
APART = 4  # a grid point this many points or fewer from a start, along every axis, is no start
GAP = 1e-10  # the bound's certified gap per euro of the budget, a tenth of budget_regret's tie
SAMPLES = 128  # the pieces a cell's interval is read in, for its envelope
NODES = 100_000  # the boxes the bound may split before it gives up
ROUNDING = 64.0 * float(np.finfo(float).eps)  # a sampled worth's rounding, of the largest one
KKT = 1e-6  # how far, of the price, a kinked cell's slopes may miss it at a best plan


@dataclass(frozen=True, eq=False)
class Cell:
    """One cell over the quarter and the kernel's tail: its adstock ``carry + weekly * reach``, its
    curve at its ``scale`` (his ``lambda``), and the effect each of those weeks carries. ``unit``,
    where given, ``(weeks, 13)``, is the adstock in each of those weeks of a unit spent in each week
    of the quarter alone, its rows summing to ``reach``: what a schedule, a spend each week, is
    scored on (:mod:`.schedule`)."""

    carry: Series
    reach: Series
    curve: Curve
    scale: float
    effect: Series
    unit: Series | None = None

    def __post_init__(self) -> None:
        shapes = {np.shape(self.carry), np.shape(self.reach), np.shape(self.effect)}
        if len(shapes) != 1 or len(next(iter(shapes))) != 1:
            raise ValueError(f"carry, reach and effect are paths over the same weeks, not {shapes}")
        weeks = (*np.shape(self.carry), PLANNED)
        if self.unit is not None and np.shape(self.unit) != weeks:
            raise ValueError(f"a unit's reach week by week is {weeks}, not {np.shape(self.unit)}")

    @property
    def concave(self) -> bool:
        """Whether the worth is concave in the weekly spend: a concave curve of an affine adstock,
        weighted by an effect that is never negative."""
        return self.curve.concave and bool(np.all(self.effect >= 0.0))

    @property
    def bend(self) -> float | None:
        """The worth's greatest concavity in the weekly spend, the largest ``-worth''``: its curve's
        bend times ``sum effect reach^2``, where the curve states its bend and the effect is never
        negative; None otherwise."""
        if self.curve.bend is None or not np.all(self.effect >= 0.0):
            return None
        return float(np.sum(self.effect * self.reach**2)) * self.curve.bend(self.scale)

    def kinks(self, low: float, high: float) -> Series:
        """The weekly spends inside ``(low, high)``, rising, where some week's adstock meets a kink
        of the curve: the worth's slope drops there, and between them the bend bounds it."""
        rising = self.reach > 0.0
        kinks = np.asarray(self.curve.kinks, dtype=float)[:, None]
        at = ((kinks - self.carry[rising]) / self.reach[rising]).ravel()
        return np.unique(at[(at > low) & (at < high)])

    def worths(self, weekly: ArrayLike) -> Series:
        """The worth at every entry of ``weekly``, whatever its shape."""
        adstock = self.carry + np.asarray(weekly, dtype=float)[..., None] * self.reach
        return np.sum(self.effect * self.curve.value(adstock, self.scale), axis=-1)

    def worth(self, weekly: float) -> float:
        return float(self.worths(weekly))

    def returns(self, weekly: float) -> Series:
        """What the cell returns in each of its weeks at the weekly spend ``weekly``."""
        return self.effect * self.curve.value(self.carry + weekly * self.reach, self.scale)

    def slope(self, weekly: float) -> float:
        adstock = self.carry + weekly * self.reach
        return float(np.sum(self.effect * self.reach * self.curve.slope(adstock, self.scale)))


def cells(
    world: MediaMixWorld,
    quarter: Quarter,
    effect: ArrayLike | None = None,
    curves: Sequence[Curve] | None = None,
    buys: ArrayLike | None = None,
) -> tuple[Cell, ...]:
    """Each of ``world``'s channels as a cell over the quarter after ``quarter.history``: the
    history's carryover and the reach of a unit a week through the channel's kernel, the world's
    own (:meth:`MediaMixWorld.kernel`), nothing spent after the quarter; on the world's curves, or
    on ``curves``, one a channel, each at the channel's ``saturation``, his ``lambda``; and the
    channel's constant effect, or ``effect``, a path a channel over the quarter and the kernel's
    tail, ``(channels, 13 + L - 1)``. Where the world prices its impressions (:mod:`.cpm`),
    ``buys``, ``(weeks, channels)`` from the history's first week through the quarter's last or
    beyond, is what a euro buys of the curve's input in each week: the history's carryover is read
    at the history's and the quarter's reach at the quarter's."""
    horizon = PLANNED + world.kernel_length - 1
    channels = len(world.channels)
    paths = (
        np.repeat(np.asarray(world.effect, dtype=float)[:, None], horizon, axis=1)
        if effect is None
        else np.asarray(effect, dtype=float)
    )
    if paths.shape != (channels, horizon):
        raise ValueError(f"an effect path is {(channels, horizon)}, not {paths.shape}")
    bought = None if buys is None else np.asarray(buys, dtype=float)
    weeks = quarter.history.shape[0] + PLANNED
    if bought is not None and (
        bought.ndim != 2 or bought.shape[0] < weeks or bought.shape[1] != channels
    ):
        raise ValueError(
            f"what a euro buys runs over {weeks} weeks or more of {channels}, not {bought.shape}"
        )
    curves = curves or world.curves()
    out = []
    for c, lam in enumerate(world.saturation):
        column = None if bought is None else bought[:, c]
        carry, reach, unit = _adstocks(quarter.history[:, c], world.kernel(c), column)
        out.append(Cell(carry, reach, curves[c], lam, paths[c], unit))
    return tuple(out)


def _adstocks(
    history: Series, kernel: Series, buys: Series | None = None
) -> tuple[Series, Series, Series]:
    """A cell's adstock over the quarter and the kernel's tail as ``carry + weekly * reach``: the
    carryover of ``history``, its weekly spend before the quarter, through ``kernel``, its weights
    from lag 0, and the reach of one unit a week over the quarter, nothing spent after it; each
    week's spend times ``buys`` in that week, where it is given. Beside them the reach of a unit in
    each quarter week alone, ``(weeks, 13)``, the cell's ``unit``."""
    length = kernel.size
    weeks = history.size
    # the week each of the horizon's weeks reads at each lag of the kernel, numbered from 0
    source = weeks + np.arange(PLANNED + length - 1)[:, None] - np.arange(length)[None, :]
    before = source < weeks
    during = (source >= weeks) & (source < weeks + PLANNED)
    single = np.zeros((source.shape[0], PLANNED))
    rows, lags = np.nonzero(during)
    single[rows, source[rows, lags] - weeks] = kernel[lags]
    if buys is not None:
        history = history * buys[:weeks]
        single = single * buys[weeks : weeks + PLANNED]
    spent = np.where(before, history[np.minimum(source, weeks - 1)], 0.0)
    if buys is None:
        return spent @ kernel, during @ kernel, single
    unit = np.where(during, buys[np.minimum(source, weeks + PLANNED - 1)], 0.0)
    return spent @ kernel, unit @ kernel, single


def geo_curve(saturation: Saturation, people: float) -> tuple[Curve, float]:
    """chc's curve of the spend per head, in a geo of ``people``, as a curve of the geo's spend
    and its ``lambda``: ``Tanh(K)`` is ``tanh`` at ``2 / (K people)``, and ``Hill(K, 1)``,
    Michaelis-Menten, ``michaelis-menten`` at ``ln 3 / (K people)`` (Maxima).

    Raises:
        ValueError: another curve.
    """
    scale = float(saturation.scale)
    if isinstance(saturation, Tanh):
        return CURVES["tanh"], 2.0 / (scale * people)
    if isinstance(saturation, MichaelisMenten) or (
        isinstance(saturation, Hill) and float(saturation.slope) == 1.0
    ):
        return CURVES["michaelis-menten"], LN3 / (scale * people)
    raise ValueError(f"a geo cell reads Tanh and Hill of slope 1 alone, not {saturation!r}")


class GeoCell(NamedTuple):
    """Where one of a geo world's cells comes from: its ``channel``, its weekly ``spend`` over the
    history, the population ``people`` its curve is read at, and ``effect``, what the curve's
    ceiling returns a week over every geo it reaches."""

    channel: int
    spend: Series
    people: float
    effect: float


def geo_parts(world: GeoMediaWorld) -> tuple[GeoCell, ...]:
    """Each of ``world``'s cells: each geo's own channels, geo by geo in the channels' order, then
    each national channel.

    A geo's own channel lifts ``P_g beta_{g,c} h_c(a / P_g)`` at home and spills ``s / 2`` of that
    into each of its two neighbours, so its cell returns ``1 + s`` times its lift at home. A
    national channel's spend per head, ``share_g a / P_g = a / sum P``, is the same in every geo,
    so its geos' lifts are one cell: its spend summed over the geos, the curve read at the whole
    population, times ``sum_g P_g beta_{g,c}`` (Maxima).

    Raises:
        ValueError: the world's lifts drift, whose effect over the quarter is a forecast.
    """
    if world.mix.drift > 0.0:
        raise ValueError("a geo world whose lifts drift is not planned here")
    channels = world.mix.channels
    spill = 1.0 + world.mix.spillover
    own = [
        GeoCell(c, world.spend[g, :, c], float(people), float(people * world.effect[g, c]) * spill)
        for g, people in enumerate(world.population)
        for c, channel in enumerate(channels)
        if not channel.national
    ]
    return (
        *own,
        *(
            GeoCell(
                c,
                world.spend[:, :, c].sum(axis=0),
                float(world.population.sum()),
                float(world.population @ world.effect[:, c]),
            )
            for c, channel in enumerate(channels)
            if channel.national
        ),
    )


def geo_kernel(retention: float, length: int) -> Series:
    """The normalised geometric kernel from lag 0, chc.geo_world's carryover."""
    weights = retention ** np.arange(length)
    return weights / weights.sum()


def geo_spend(world: GeoMediaWorld) -> Series:
    """``(weeks, cells)``: each cell's weekly spend over the history (:func:`geo_parts`)."""
    return np.column_stack([part.spend for part in geo_parts(world)])


@dataclass(frozen=True)
class GeoQuarter(Quarter):
    """A geo world's quarter over its cells (:func:`geo_parts`), each naming its ``channel`` and
    the share of the market's population it reaches, ``people``: its geo's for a geo's own channel,
    the whole market's, 1, for a national channel's one cell."""

    channel: tuple[int, ...]
    people: Vector

    def equal_split(self) -> Series:
        """Each channel an equal share of the budget, a per-geo channel's split across the geos by
        population, moved into the box: a channel, not a cell, is a part, so a national channel's
        one cell gets as much as a per-geo channel's geos together."""
        channels = len(set(self.channel))
        return self.project(self.budget / PLANNED / channels * self.people)

    def allot(self, weekly: Sequence[float] | Series) -> Series:
        """A plan as the cells spend it: one weekly spend a cell as it is, and one a channel
        allotted, a per-geo channel's across the geos as the status quo splits it and a national
        channel's to its one cell, which the world allots to the geos by population
        (:func:`allotted`).

        Raises:
            ValueError: a plan neither a cell's nor a channel's.
        """
        weekly = np.asarray(weekly, dtype=float)
        if weekly.shape == self.status_quo.shape:
            return weekly
        channel = np.asarray(self.channel)
        channels = len(set(self.channel))
        if weekly.shape != (channels,):
            raise ValueError(
                f"a plan spends on the {self.status_quo.size} cells or the {channels} channels, "
                f"not {weekly.shape}"
            )
        totals = np.bincount(channel, weights=self.status_quo, minlength=channels)
        return weekly[channel] * self.status_quo / totals[channel]


def geo_quarter(world: GeoMediaWorld, box: tuple[float, float] = BOX) -> GeoQuarter:
    """The quarter after ``world``'s history over its cells (:func:`geo_spend`): its budget and
    status quo last year's mean weekly spend, each cell's box ``box`` times its mean, and each
    cell's channel and share of the population."""
    parts = geo_parts(world)
    spend = geo_spend(world)
    mean = spend[-YEAR:].mean(axis=0)
    return GeoQuarter(
        budget=PLANNED * float(mean.sum()),
        lower=box[0] * mean,
        upper=box[1] * mean,
        status_quo=mean,
        history=spend,
        channel=tuple(part.channel for part in parts),
        people=np.array([part.people for part in parts]) / float(world.population.sum()),
    )


def allotted(world: GeoMediaWorld, weekly: ArrayLike) -> Series:
    """``(geos, channels)``: a weekly spend on each cell (:func:`geo_parts`) as each geo spends
    it, a national channel's allotted to the geos by population."""
    national = [c for c, channel in enumerate(world.mix.channels) if channel.national]
    local = [c for c in range(len(world.mix.channels)) if c not in national]
    weekly = np.asarray(weekly, dtype=float)
    geos = world.mix.geos
    if weekly.shape != (geos * len(local) + len(national),):
        raise ValueError(f"{geos} geos' cells are not {weekly.shape}")
    out = np.empty((geos, len(world.mix.channels)))
    out[:, local] = weekly[: geos * len(local)].reshape(geos, len(local))
    out[:, national] = world.shares[:, None] * weekly[geos * len(local) :]
    return out


def geo_cells(world: GeoMediaWorld, quarter: Quarter) -> tuple[Cell, ...]:
    """Each of ``world``'s cells (:func:`geo_parts`) over the quarter after ``quarter.history``,
    its spend a cell, through the mix's kernel."""
    parts = geo_parts(world)
    if len(parts) != quarter.history.shape[1]:
        raise ValueError(f"{len(parts)} cells against a history of {quarter.history.shape[1]}")
    mix = world.mix
    horizon = PLANNED + mix.length - 1
    out = []
    for i, part in enumerate(parts):
        channel = mix.channels[part.channel]
        carry, reach, unit = _adstocks(
            quarter.history[:, i], geo_kernel(channel.retention, mix.length)
        )
        curve, lam = geo_curve(channel.curve, part.people)
        out.append(Cell(carry, reach, curve, lam, np.full(horizon, part.effect), unit))
    return tuple(out)


def worth(cells: Sequence[Cell], weekly: ArrayLike) -> float:
    """What a plan's weekly spends return over the quarter and the tail, carryover in and out."""
    return sum(cell.worth(float(w)) for cell, w in zip(cells, np.asarray(weekly), strict=True))


def oracle(cells: Sequence[Cell], quarter: Quarter) -> Plan:
    """The best plan in ``quarter``'s box at its budget on ``cells``: exact where every cell is
    concave, searched otherwise. Its price is the budget's: what one more euro of it returns, nan
    where a searched plan holds every cell at an end of its box (:func:`shadow_price`).

    Raises:
        RuntimeError: a searched plan is not a KKT point of the kinks it sits on."""
    if len(cells) != quarter.lower.size:
        raise ValueError(f"{len(cells)} cells against a box of {quarter.lower.size}")
    rate = quarter.budget / PLANNED
    if not quarter.lower.sum() <= rate <= quarter.upper.sum():
        raise ValueError(f"no plan in the box spends {rate:.6g} a week")
    if all(cell.concave and cell.bend != 0.0 for cell in cells):
        return _priced(cells, quarter)
    if all(cell.bend is not None for cell in cells):
        plan = _bounded(cells, quarter)
    elif len(cells) <= 3:
        plan = _gridded(cells, quarter)
    else:
        plan = _programmed(cells, quarter)
    # a refinement on the way may stop on a kink short of a best plan; the plan returned may not
    return Plan(plan.weekly, plan.worth, shadow_price(cells, quarter, plan.weekly))


def _priced(cells: Sequence[Cell], quarter: Quarter) -> Plan:
    """Concave cells: each spends where its slope meets the price, the price bisected to the
    budget."""

    def weekly_at(price: float) -> Series:
        target = PLANNED * price
        spends = []
        for cell, low, high in zip(cells, quarter.lower, quarter.upper, strict=True):
            if cell.slope(low) <= target:
                spends.append(low)
            elif cell.slope(high) >= target:
                spends.append(high)
            else:
                spends.append(brentq(lambda w, c=cell: c.slope(w) - target, low, high, xtol=1e-12))
        return np.array(spends, dtype=float)

    def excess(price: float) -> float:
        return PLANNED * float(weekly_at(price).sum()) - quarter.budget

    ceiling = max(cell.slope(low) for cell, low in zip(cells, quarter.lower, strict=True))
    ceiling /= PLANNED
    if excess(0.0) <= 0.0:
        price = 0.0
    elif excess(ceiling) >= 0.0:
        price = ceiling
    else:
        price = brentq(excess, 0.0, ceiling, xtol=1e-14, rtol=4 * np.finfo(float).eps)
    weekly = weekly_at(price)
    return Plan(weekly, worth(cells, weekly), price)


@dataclass(frozen=True, eq=False)
class _Envelope:
    """A cell's worth over an interval, from above: concave and piecewise linear through the points
    ``(x, y)``, ``x`` rising."""

    x: Series
    y: Series

    def at(self, weekly: float) -> float:
        return float(np.interp(weekly, self.x, self.y))


def _envelope(cell: Cell, low: float, high: float) -> _Envelope:
    """The upper concave hull of the cell's worth at :data:`SAMPLES` + 1 points evenly spread over
    ``[low, high]`` and at its kinks there (:meth:`Cell.kinks`), lifted by what the worth can rise
    above a chord between two neighbours, ``bend h^2 / 8`` for the widest spacing ``h``, and by the
    points' rounding: above the worth everywhere on the interval."""
    bend = cell.bend
    if bend is None:
        raise ValueError("a cell bounded from above states its bend")
    x = np.union1d(np.linspace(low, high, SAMPLES + 1), cell.kinks(low, high))
    y = cell.worths(x)
    step = float(np.max(np.diff(x), initial=0.0))
    lift = bend * step**2 / 8.0 + ROUNDING * float(np.max(np.abs(y)))
    if step <= 0.0:
        return _Envelope(x[:1], y[:1] + lift)
    hull: list[int] = []
    for i in range(x.size):
        while len(hull) >= 2:
            o, a = hull[-2], hull[-1]
            if (x[a] - x[o]) * (y[i] - y[o]) < (y[a] - y[o]) * (x[i] - x[o]):
                break  # the last point lies above the chord past it, so it stays on the hull
            hull.pop()
        hull.append(i)
    return _Envelope(x[hull], y[hull] + lift)


def _relaxed(envelopes: Sequence[_Envelope], rate: float) -> tuple[float, Series]:
    """The best of the envelopes' sum where the weekly spends, each in its envelope's interval, sum
    to ``rate``, and those spends: every cell from its interval's start, the rest of the rate spent
    on the steepest pieces first, which is exact on concave pieces."""
    weekly = np.array([float(e.x[0]) for e in envelopes])
    bound = float(sum(float(e.y[0]) for e in envelopes))
    owner = np.concatenate([np.full(e.x.size - 1, c) for c, e in enumerate(envelopes)])
    length = np.concatenate([np.diff(e.x) for e in envelopes])
    slope = np.concatenate([np.diff(e.y) for e in envelopes]) / length
    rest = rate - float(weekly.sum())
    for k in np.argsort(-slope, kind="stable"):
        if rest <= 0.0:
            break
        taken = min(float(length[k]), rest)
        weekly[owner[k]] += taken
        bound += float(slope[k]) * taken
        rest -= taken
    return bound, weekly


def _bounded(cells: Sequence[Cell], quarter: Quarter) -> Plan:
    """Cells whose curves state their bend: Falk and Soland's branch and bound for separable
    programmes (Management Science 15(9), 1969).

    On a box of intervals, one a cell, each cell's worth lies below its envelope
    (:func:`_envelope`), so the best of the envelopes' sum at the budget, exact on concave pieces
    (:func:`_relaxed`), bounds every plan in the box. Its spends are a plan, which SLSQP refines
    where it beats the best so far. The box of the highest bound is split in two at its plan's
    spend of the cell whose envelope lies furthest above its worth there, or at the interval's
    middle where that spend lies within a tenth of an end, and a box no better than the best plan
    by :data:`GAP` per euro of the budget is dropped. Once no box is left, no plan in the box at
    the budget returns more than the best plan by that gap.

    Raises:
        RuntimeError: :data:`NODES` boxes were split without closing the gap.
    """
    rate = quarter.budget / PLANNED
    tolerance = GAP * quarter.budget
    held: dict[tuple[int, float, float], _Envelope] = {}

    def relaxed(lows: Series, highs: Series) -> tuple[float, Series, list[_Envelope]]:
        envelopes = []
        for c, (low, high) in enumerate(zip(lows.tolist(), highs.tolist(), strict=True)):
            if (c, low, high) not in held:
                held[(c, low, high)] = _envelope(cells[c], low, high)
            envelopes.append(held[(c, low, high)])
        bound, weekly = _relaxed(envelopes, rate)
        return bound, weekly, envelopes

    bound, weekly, envelopes = relaxed(quarter.lower, quarter.upper)
    best = _refined(cells, quarter, [weekly])
    order = itertools.count()
    boxes = [(-bound, next(order), quarter.lower, quarter.upper, weekly, envelopes)]
    for _ in range(NODES):
        if not boxes or -boxes[0][0] <= best.worth + tolerance:
            return best
        _, _, lows, highs, weekly, envelopes = heapq.heappop(boxes)
        above = [
            e.at(w) - cell.worth(w) if high > low else -math.inf
            for e, cell, w, low, high in zip(
                envelopes, cells, weekly.tolist(), lows, highs, strict=True
            )
        ]
        c = int(np.argmax(above))
        low, high = float(lows[c]), float(highs[c])
        inside = low + 0.1 * (high - low) < weekly[c] < high - 0.1 * (high - low)
        split = float(weekly[c]) if inside else (low + high) / 2.0
        for side in (0, 1):
            child_lows, child_highs = lows.copy(), highs.copy()
            (child_highs if side == 0 else child_lows)[c] = split
            if child_lows.sum() > rate or child_highs.sum() < rate:
                continue
            child = relaxed(child_lows, child_highs)
            if worth(cells, child[1]) > best.worth + tolerance:
                best = max(best, _refined(cells, quarter, [child[1]]), key=lambda plan: plan.worth)
            if child[0] > best.worth + tolerance:
                heapq.heappush(boxes, (-child[0], next(order), child_lows, child_highs, *child[1:]))
    raise RuntimeError(f"{NODES} boxes split and the bound still above the best plan by {GAP:g}")


def _refined(cells: Sequence[Cell], quarter: Quarter, starts: Sequence[Series]) -> Plan:
    """The best plan SLSQP reaches from ``starts``, each moved into the box at the budget.

    SLSQP is run on each weekly spend over the weekly rate and on the worth per euro of the budget,
    so its iterates, its tolerances and its quasi-Newton model's first steps are of order one in
    any currency: on raw spends of 1e8 a euro it stopped by its starts.
    """
    rate = quarter.budget / PLANNED
    bounds = list(zip(quarter.lower / rate, quarter.upper / rate, strict=True))

    def slopes(weekly: Series) -> Series:
        return np.array([cell.slope(float(w)) for cell, w in zip(cells, weekly, strict=True)])

    weekly, best = quarter.status_quo, -math.inf
    for start in starts:
        solution = minimize(
            lambda u: -worth(cells, rate * u) / quarter.budget,
            np.asarray(start, dtype=float) / rate,
            jac=lambda u: -slopes(rate * u) / PLANNED,
            method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "eq", "fun": lambda u: float(np.sum(u)) - 1.0}],
            options={"ftol": 1e-15, "maxiter": 1000},
        )
        for candidate in (quarter.project(rate * solution.x), quarter.project(start)):
            value = worth(cells, candidate)
            if value > best:
                weekly, best = candidate, value
    return Plan(weekly, best, _kkt(cells, quarter, weekly)[0])


def shadow_price(cells: Sequence[Cell], quarter: Quarter, weekly: Series) -> float:
    """The budget's shadow price at a best plan ``weekly``, a euro a week over the quarter: the
    KKT multiplier of the budget (:func:`_kkt`).

    Raises:
        RuntimeError: the price lies outside a kinked cell's slopes, or their intervals do not
            meet, by more than :data:`KKT` of the price: ``weekly`` is not a best plan.
    """
    price, floor, ceiling = _kkt(cells, quarter, weekly)
    slack = KKT * abs(price)
    if not (math.isnan(price) or floor - slack <= price <= ceiling + slack):
        raise RuntimeError(
            f"the price {price:.6g} lies outside the kinked cells' slopes [{floor:.6g}, "
            f"{ceiling:.6g}]: the plan is not a best plan"
        )
    return price


def _kkt(cells: Sequence[Cell], quarter: Quarter, weekly: Series) -> tuple[float, float, float]:
    """The price at ``weekly`` and the interval the kinked cells inside their box hold it to.

    A cell strictly inside its box whose worth is differentiable at its spend has its slope there
    at the price, and the price is the mean of those slopes over :data:`PLANNED`. A cell inside its
    box whose spend sits on a kink of its worth (:meth:`Cell.kinks`) has a slope from the left and
    a lower one from the right, and only their interval holds the price: the interval returned is
    the intersection of those, from the highest right slope to the lowest left one. Where no cell
    is smooth and inside, the price is the middle of that intersection; where no cell is inside at
    all, it is nan.
    """
    smooth, sides = [], []
    for cell, w, low, high in zip(
        cells, weekly.tolist(), quarter.lower, quarter.upper, strict=True
    ):
        if not low * (1 + 1e-9) < w < high * (1 - 1e-9):
            continue
        near = 1e-9 * w
        if np.any(np.abs(cell.kinks(low, high) - w) <= near):
            # read on either side of every kink within ``near``
            sides.append((cell.slope(w + 2 * near) / PLANNED, cell.slope(w - 2 * near) / PLANNED))
        else:
            smooth.append(cell.slope(w) / PLANNED)
    floor = max((right for right, _ in sides), default=-math.inf)
    ceiling = min((left for _, left in sides), default=math.inf)
    if smooth:
        return float(np.mean(smooth)), floor, ceiling
    if sides:
        return (floor + ceiling) / 2.0, floor, ceiling
    return math.nan, floor, ceiling


def _gridded(cells: Sequence[Cell], quarter: Quarter) -> Plan:
    """Up to three cells: every split on a grid of every box but the last's, the last cell spending
    the rest, refined from the grid's best points."""
    rate = quarter.budget / PLANNED
    low, high = quarter.lower, quarter.upper
    free = len(cells) - 1
    axes = [np.linspace(low[c], high[c], GRID) for c in range(free)]
    values = np.zeros((GRID,) * free)
    last = np.full(values.shape, rate)
    for c, axis in enumerate(axes):
        along = [1] * free
        along[c] = GRID
        values = values + cells[c].worths(axis).reshape(along)
        last = last - axis.reshape(along)
    inside = (last >= low[-1]) & (last <= high[-1])
    values = np.where(inside, values + cells[-1].worths(np.clip(last, low[-1], high[-1])), -np.inf)
    chosen: list[tuple[int, ...]] = []
    for flat in np.argsort(values, axis=None)[::-1]:
        index = tuple(int(i) for i in np.unravel_index(flat, values.shape))
        if not np.isfinite(values[index]) or len(chosen) == STARTS:
            break
        if all(
            max(abs(i - j) for i, j in zip(index, other, strict=True)) > APART for other in chosen
        ):
            chosen.append(index)
    starts = [
        np.array([*(axes[c][i] for c, i in enumerate(index)), last[index]]) for index in chosen
    ]
    return _refined(cells, quarter, starts)


def _programmed(cells: Sequence[Cell], quarter: Quarter) -> Plan:
    """More cells: the best split of the budget above the floors in :data:`STEPS` steps, refined
    from that split."""
    return _refined(cells, quarter, [_split(cells, quarter, STEPS)])


def _split(cells: Sequence[Cell], quarter: Quarter, steps: int) -> Series:
    """The best plan whose cells each spend their floor and a whole number of the ``steps`` equal
    steps of the budget above the floors: each cell taken in turn against the best of the cells
    before it for every number of steps they spend together, then read back from the last."""
    rate = quarter.budget / PLANNED
    low, high = quarter.lower, quarter.upper
    step = (rate - float(low.sum())) / steps
    if step <= 0.0:  # the floors spend the budget: there is nothing to split
        return low.copy()
    counts = np.minimum(np.floor((high - low) / step).astype(int), steps)
    totals = np.arange(steps + 1)
    best = np.full(steps + 1, -np.inf)
    best[: counts[0] + 1] = cells[0].worths(low[0] + step * np.arange(counts[0] + 1))
    choices = []
    for c in range(1, len(cells)):
        own = np.arange(counts[c] + 1)
        before = totals[:, None] - own[None, :]
        values = cells[c].worths(low[c] + step * own)
        candidates = np.where(before >= 0, best[np.maximum(before, 0)] + values, -np.inf)
        choice = np.argmax(candidates, axis=1)
        best = candidates[totals, choice]
        choices.append(choice)
    if not np.isfinite(best[steps]):
        raise RuntimeError("the boxes' steps cannot spend the budget")
    taken = np.zeros(len(cells), dtype=int)
    remaining = steps
    for c in range(len(cells) - 1, 0, -1):
        taken[c] = choices[c - 1][remaining]
        remaining -= taken[c]
    taken[0] = remaining
    return low + step * taken
