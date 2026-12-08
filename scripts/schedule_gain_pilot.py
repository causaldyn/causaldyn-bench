"""MD4: what a schedule can gain over a rate on the scorecard's worlds, read at the truth.

No model is fitted. On the pilot worlds of family 4's three S-curve environments and of family 0's
``drawn`` environment, the concave control, each world's true channels are planned twice:

1. **The best rate**, one weekly spend a channel held over the quarter: the scorecard's oracle
   (:func:`causaldyn_bench.scorecard.truth.oracle`), exact on concave cells and Falk and Soland's
   branch and bound to a certified gap on S-shaped ones. A flat schedule of it is scored by
   :func:`causaldyn_bench.scorecard.schedule.worth` and must be worth exactly the plan.
2. **The best schedule**, a spend in each week, bracketed by ``chc.allocation.allocate(...,
   schedule=True)`` on the same channels: its schedule is feasible, so its worth, read again by the
   bench's own scorer, is a floor on the best schedule's; its ``bound``, the concave envelopes'
   schedule's worth plus its Frank-Wolfe gap, no schedule exceeds. A rate is a schedule, so the
   floor is never below the best rate.

The gain is the best schedule's worth over the best rate's, per euro of the quarter's budget, the
unit of the scorecard's margin delta = 0.05. On family 0 the bench's own schedule oracle
(:func:`causaldyn_bench.scorecard.schedule.oracle`, exact on concave cells) gives it exactly, and
must lie in the bracket.

**Retention.** Each world is read again with every channel's retention set to each of
:data:`RETENTIONS`, its history's spend and the rest of its truth unchanged, and with a kernel one
week long, where nothing carries over. There each week's spend returns in its own week alone, so a
schedule is a separable plan over the week-by-channel cells, and chc's schedule is searched by
branch and bound and certified.

**Calibration.** On that one-week kernel the bench's Falk-Soland oracle, run on the
week-by-channel cells, must agree with chc's certified schedule within the two certified gaps. It
does so over :data:`SHORT` weeks, not 13: its branch and bound does not break the symmetry of
weeks that are alike, so it bounds every order of one schedule apart, and its boxes grow
steeply with each week added: on one weibull-2 pilot world it closes at 4 weeks and passes its
100 000 boxes at 5, and on one hill-2 world at 13. chc's search reads the weeks of a channel in
falling order. Where the bench's oracle gives up, the world is counted and left out of the check.

**M3's flighting arm** (mixdyn's ``plan_flighting``, M3's side root ``xd-f0``, family 0 ``drawn``
at k = 4, 60 worlds), read post hoc with ``--m3``: how often it said "flighted" on a concave world,
and the true gain its records' schedule score holds.

    JAX_ENABLE_X64=1 uv run python -u scripts/schedule_gain_pilot.py --out results \\
        --m3 <research>/discoveries/scratch-archive/2026-11-16/m3run/scored/xd-f0/scores.jsonl
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import chc
import jax
import numpy as np
from chc.allocation import Allocation, allocate
from chc.response import Channel, GeometricAdstock, Hill, Logistic, Saturation, Tanh, Weibull
from scipy.optimize import brentq

from causaldyn_bench.budget_regret import TIE
from causaldyn_bench.endogenous_mmm import LN2, LN3, MediaMixWorld
from causaldyn_bench.mmm_decision import PLANNED, Plan, Quarter
from causaldyn_bench.scorecard import schedule, truth
from causaldyn_bench.scorecard.s_curves import S_CURVES
from causaldyn_bench.scorecard.track_m2 import TRACK_M2

WORLDS = 40  # pilot worlds an environment; family 0's drawn environment holds 40
DELTA = 0.05  # the scorecard's margin, per euro of the budget: kill K1's line
RETENTIONS = (0.2, 0.45, 0.7)  # every channel's retention in a world's variants: the drawn range
FLAT = 1e-13  # a flat schedule's worth against its plan's, relative: rounding alone
SHORT = 4  # the calibration's weeks: past them the bench's oracle gave up on a world tried
AGREE = 1e-9  # chc's worth of its schedule against the bench's reading of it, relative
FAMILIES = {"drawn": TRACK_M2, **dict.fromkeys(S_CURVES.pilots, S_CURVES)}
ENVIRONMENTS = ("hill-2", "weibull-2", "logistic-4", "drawn")
S_SHAPED = ENVIRONMENTS[:3]


def library(curve: str, lam: float) -> Saturation:
    """chc's curve that the bench's ``curve`` is at ``lam``, half its ceiling at ``ln 3 / lam``; the
    logistic's midpoint solved for here, apart from the bench's closed form."""
    half = LN3 / lam
    if curve == "logistic-4":
        scale = brentq(lambda k: float(Logistic(k, 4.0)(half)) - 0.5, 0.5 * half, 2.0 * half)
        return Logistic(scale, 4.0)
    return {
        "tanh": lambda: Tanh(2.0 / lam),
        "hill-2": lambda: Hill(half, 2.0),
        "weibull-2": lambda: Weibull(half / math.sqrt(LN2), 2.0),
    }[curve]()


def channels(history: MediaMixWorld) -> tuple[Channel, ...]:
    """The world's true channels as chc reads them: the normalised geometric kernel at the world's
    length through its curve, times its constant effect."""
    return tuple(
        Channel(
            GeometricAdstock(alpha, length=history.kernel_length, normalized=True),
            library(history.curve, lam),
            beta,
        )
        for alpha, lam, beta in zip(
            history.retention, history.saturation, history.effect, strict=True
        )
    )


def calibration(history: MediaMixWorld, quarter: Quarter) -> dict[str, Any]:
    """A one-week-kernel world over :data:`SHORT` weeks at the quarter's weekly rate: chc's
    certified schedule against the bench's Falk-Soland oracle on the week-by-channel cells, each
    gain per euro of the short budget over the best rate held flat.

    Raises:
        ValueError: a world whose kernel is longer than one week.
    """
    if history.kernel_length != 1:
        raise ValueError("the calibration reads a kernel one week long, nothing carried over")
    cells = truth.cells(history, quarter)
    budget = SHORT * quarter.budget / PLANNED
    split = tuple(
        truth.Cell(np.zeros(1), np.ones(1), cell.curve, cell.scale, cell.effect[:1])
        for _ in range(SHORT)
        for cell in cells
    )
    # the bench's oracle spends budget / PLANNED in its one "week": here the short budget
    tiled = Quarter(
        budget=PLANNED * budget,
        lower=np.tile(quarter.lower, SHORT),
        upper=np.tile(quarter.upper, SHORT),
        status_quo=np.tile(quarter.status_quo, SHORT),
        history=np.zeros((0, SHORT * len(cells))),
    )
    try:
        separable: Plan | None = truth.oracle(split, tiled)
    except RuntimeError:  # its branch and bound split NODES boxes without closing the gap
        separable = None
    plan = allocate(
        channels(history), budget, SHORT, lower=quarter.lower, upper=quarter.upper, schedule=True
    )
    assert plan.schedule is not None
    worth = truth.worth(split, plan.schedule.ravel())
    assert abs(worth - plan.worth) <= AGREE * abs(worth), (worth, plan.worth)
    rate = SHORT / PLANNED * truth.oracle(cells, quarter).worth
    return {
        "chc": (worth - rate) / budget,
        "chc_bound": (plan.bound - rate) / budget,
        "chc_stopped": plan.stopped,
        "oracle": None if separable is None else (separable.worth - rate) / budget,
        "oracle_gap": truth.GAP * tiled.budget / budget,
    }


def bracket(history: MediaMixWorld, quarter: Quarter) -> dict[str, Any]:
    """One world, or a variant of it: the best rate, chc's schedule and bound, each gain per euro.

    Raises:
        AssertionError: a flat schedule not worth its plan, chc's schedule outside the box or off
            the budget, or chc's worth of it not the bench's.
    """
    cells = truth.cells(history, quarter)
    rate = truth.oracle(cells, quarter)
    flat = schedule.worth(cells, np.tile(rate.weekly, (PLANNED, 1)))
    assert abs(flat - rate.worth) <= FLAT * abs(rate.worth), (flat, rate.worth)
    plan: Allocation = allocate(
        channels(history),
        quarter.budget,
        PLANNED,
        lower=quarter.lower,
        upper=quarter.upper,
        history=quarter.history,
        schedule=True,
    )
    grid = plan.schedule
    assert grid is not None
    scale = 1e-9 * quarter.budget
    assert np.all(grid >= quarter.lower - scale) and np.all(grid <= quarter.upper + scale)
    assert abs(float(grid.sum()) - quarter.budget) <= scale
    worth = schedule.worth(cells, grid)
    assert abs(worth - plan.worth) <= AGREE * abs(worth), (worth, plan.worth)
    row: dict[str, Any] = {
        "kernel": history.kernel_length,
        "retention": list(history.retention),
        "budget": quarter.budget,
        "rate": rate.worth,
        "schedule": worth,
        "bound": plan.bound,
        "ascent": (worth - rate.worth) / quarter.budget,
        "floor": (max(worth, rate.worth) - rate.worth) / quarter.budget,
        "upper": (plan.bound - rate.worth) / quarter.budget,
        "stopped": plan.stopped,
        "limit": plan.limit,
        "relative_gap": plan.relative_gap,
        "flat": (flat - rate.worth) / abs(rate.worth),
    }
    if all(cell.concave and cell.bend != 0.0 for cell in cells):
        best = schedule.oracle(cells, quarter)
        row["exact"] = (best.worth - rate.worth) / quarter.budget
    if history.kernel_length == 1:
        row["calibration"] = calibration(history, quarter)
    return row


def world_rows(environment: str, seed: int) -> list[dict[str, Any]]:
    """The world itself, its retention variants and its one-week-kernel variant."""
    family = FAMILIES[environment]
    world = family.world(environment, seed)
    quarter = family.truth(world).quarter
    history = world.history
    variants = [("world", history)]
    variants += [
        (f"retention {r:g}", dataclasses.replace(history, retention=(r,) * len(history.channels)))
        for r in RETENTIONS
    ]
    variants.append(("kernel 1", dataclasses.replace(history, kernel_length=1)))
    out = []
    for name, variant in variants:
        row = bracket(variant, quarter)
        out.append({"environment": environment, "seed": seed, "variant": name, **row})
    return out


def spread(values: list[float]) -> dict[str, float]:
    """Mean with a normal 95% interval over the worlds, and the quantiles a reader of the spread
    needs."""
    x = np.asarray(values, dtype=float)
    half = 1.96 * float(x.std(ddof=1)) / math.sqrt(x.size) if x.size > 1 else math.nan
    q = np.quantile(x, [0.0, 0.1, 0.5, 0.9, 1.0])
    return {
        "mean": float(x.mean()),
        "low": float(x.mean()) - half,
        "high": float(x.mean()) + half,
        "min": float(q[0]),
        "q10": float(q[1]),
        "median": float(q[2]),
        "q90": float(q[3]),
        "max": float(q[4]),
        "above_delta": int(np.sum(x > DELTA)),
        "worlds": int(x.size),
    }


def m3_reading(path: Path) -> dict[str, Any]:
    """M3's ``decisions`` records on family 0: how many said "flighted", and the true gain each
    record's schedule score holds, the bench's exact best schedule over its best plan a euro."""
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    flighting = [r["arms"]["flighting"]["record"] for r in records]
    edges = [f["schedule score"]["edge"] for f in flighting]
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "family": sorted({r["family"] for r in records}),
        "environment": sorted({r["environment"] for r in records}),
        "rungs": sorted({r["k"] for r in records}),
        "records": len(records),
        "failures": sum(r["arms"]["flighting"]["failure"] is not None for r in records),
        "flighted": sum(bool(f["flags"]["flighted"]) for f in flighting),
        "true_gain": spread(edges),
    }


def verdict(summary: dict[str, dict[str, Any]]) -> str:
    """Kill K1 on the S-curve environments' mean gains over their worlds."""
    floors = {e: summary[e]["world"]["floor"]["mean"] for e in S_SHAPED}
    bounds = {e: summary[e]["world"]["upper"]["mean"] for e in S_SHAPED}
    if any(v >= DELTA for v in floors.values()):
        return "GO: the floor reaches delta on " + ", ".join(
            e for e, v in floors.items() if v >= DELTA
        )
    if all(v < DELTA for v in bounds.values()):
        return "NO-GO (K1): floor and bound below delta on all three S-curve environments"
    return "HOLD (K1): floor below delta everywhere, bound above it on " + ", ".join(
        e for e, v in bounds.items() if v >= DELTA
    )


VARIANTS = ("kernel 1", *(f"retention {r:g}" for r in RETENTIONS), "world")


def summarise(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for environment in ENVIRONMENTS:
        out[environment] = {}
        for variant in VARIANTS:
            mine = [r for r in rows if r["environment"] == environment and r["variant"] == variant]
            if not mine:
                continue
            read: dict[str, Any] = {
                key: spread([r[key] for r in mine]) for key in ("floor", "upper")
            }
            read["ascent_below_rate"] = sum(r["ascent"] < 0.0 for r in mine)
            read["closed"] = sum(r["stopped"] == "closed" for r in mine)
            if "exact" in mine[0]:
                read["exact"] = spread([r["exact"] for r in mine])
                read["exact_outside"] = sum(
                    not (r["floor"] - TIE <= r["exact"] <= r["upper"] + TIE) for r in mine
                )
            if "calibration" in mine[0]:
                checks = [r["calibration"] for r in mine if r["calibration"]["oracle"] is not None]
                read["calibration"] = {
                    "oracle_gave_up": len(mine) - len(checks),
                    "chc": spread([c["chc"] for c in checks]),
                    "oracle": spread([c["oracle"] for c in checks]),
                    "oracle_less_chc": spread([c["oracle"] - c["chc"] for c in checks]),
                    "closed": sum(c["chc_stopped"] == "closed" for c in checks),
                    "disagree": sum(
                        abs(c["oracle"] - c["chc"])
                        > (c["chc_bound"] - c["chc"]) + c["oracle_gap"] + TIE
                        for c in checks
                    ),
                    "above_bound": sum(
                        c["oracle"] > c["chc_bound"] + c["oracle_gap"] + TIE for c in checks
                    ),
                }
            out[environment][variant] = read
    return out


def _cell(s: dict[str, float]) -> str:
    return f"{s['mean']:.4f} [{s['low']:.4f}, {s['high']:.4f}]"


def report(record: dict[str, Any]) -> str:
    summary, m3 = record["summary"], record.get("m3")
    lines = [
        "# MD4: what a schedule can gain over a rate, at the truth",
        "",
        "Written by `scripts/schedule_gain_pilot.py` (its docstring has the method). No model is "
        f"fitted. {record['worlds']} pilot worlds an environment; chc {record['chc']}, float64. "
        "Gain is the best schedule's worth over the best rate's, per euro of the quarter's budget; "
        f"delta = {DELTA}. Floor: chc's best local ascent at the truth, scored by the bench "
        "(a feasible schedule). Bound: chc's envelopes' schedule plus its Frank-Wolfe gap.",
        "",
        "## Gain per euro on each world, mean [95%] over the worlds",
        "",
        "| environment | floor | bound | floor median [q10, q90] | bound median [q10, q90] "
        "| worlds floor > delta | worlds bound > delta |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in ENVIRONMENTS:
        w = summary[e]["world"]
        f, u = w["floor"], w["upper"]
        lines.append(
            f"| {e} | {_cell(f)} | {_cell(u)} | {f['median']:.4f} [{f['q10']:.4f}, {f['q90']:.4f}]"
            f" | {u['median']:.4f} [{u['q10']:.4f}, {u['q90']:.4f}] | {f['above_delta']} of "
            f"{f['worlds']} | {u['above_delta']} of {u['worlds']} |"
        )
    lines += [
        "",
        "## As retention rises: mean floor / mean bound, per euro",
        "",
        "Every channel's retention set to one value, the world's spend history and the rest of "
        "its truth unchanged; `kernel 1` carries nothing over (retention 0, a kernel one week "
        "long), where chc's schedule is certified. `world` is the world's own drawn retentions, "
        "uniform on [0.2, 0.7] a channel.",
        "",
        "| environment | " + " | ".join(VARIANTS) + " |",
        "|---|" + "---|" * len(VARIANTS),
    ]
    for e in ENVIRONMENTS:
        cells = [
            f"{summary[e][v]['floor']['mean']:.4f} / {summary[e][v]['upper']['mean']:.4f}"
            for v in VARIANTS
        ]
        lines.append(f"| {e} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Oracle checks",
        "",
        "- **Flat schedule.** On every world and variant the best rate held flat, scored as a "
        f"schedule, is worth its plan to {FLAT:g} relative (asserted); largest "
        f"difference {record['flat_max']:.2g}.",
        "- **chc's schedule read by the bench.** Inside the box, on the budget, and worth what chc "
        f"says to {AGREE:g} relative, on every world and variant (asserted).",
    ]
    for e in ENVIRONMENTS:
        k1 = summary[e]["kernel 1"]
        c = k1["calibration"]
        lines.append(
            f"- **Kernel 1, {e}.** Over 13 weeks chc closed its gap on {k1['closed']} of "
            f"{k1['floor']['worlds']} worlds. Over {SHORT} weeks the bench's oracle gave up on "
            f"{c['oracle_gave_up']}; on the rest chc closed on {c['closed']}, and gains "
            f"{_cell(c['chc'])}; the bench's Falk-Soland oracle on the {SHORT * 3} "
            f"week-by-channel cells gains {_cell(c['oracle'])}; worlds where they differ by more "
            f"than the two certified gaps and a tie: {c['disagree']}; where the oracle is above "
            f"chc's bound: {c['above_bound']}; oracle less chc from "
            f"{c['oracle_less_chc']['min']:.2g} to {c['oracle_less_chc']['max']:.2g} a euro."
        )
    for v in VARIANTS:
        d = summary["drawn"][v]
        if "exact" in d:
            lines.append(
                f"- **Family 0, {v}.** The bench's exact best schedule gains {_cell(d['exact'])}; "
                f"worlds where it falls outside chc's [floor, bound]: {d['exact_outside']}."
            )
    below = {e: summary[e]["world"]["ascent_below_rate"] for e in ENVIRONMENTS}
    lines.append(
        "- **chc's ascent below the bench's best rate** (the floor is then the rate's): "
        + ", ".join(f"{e} {n}" for e, n in below.items())
        + "."
    )
    if m3 is not None:
        g = m3["true_gain"]
        lines += [
            "",
            "## M3's flighting arm on family 0 (post hoc)",
            "",
            f"`{m3['file']}` of M3's side root `xd-f0` (SHA-256 `{m3['sha256']}`): "
            f"{m3['records']} records, family {m3['family']}, {m3['environment']}, k = "
            f'{m3["rungs"]}, {m3["failures"]} failed. The planner said "flighted" on '
            f"**{m3['flighted']} of {m3['records']}**. The true gain its records' schedule score "
            f"holds, the bench's exact best schedule over the best plan: {_cell(g)} a euro, "
            f"largest {g['max']:.4f}.",
        ]
    lines += [
        "",
        "## Kill K1",
        "",
        f"**{record['verdict']}** (delta = {DELTA} a euro, means over the worlds).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, default=WORLDS)
    parser.add_argument("--m3", type=Path, default=None)
    parser.add_argument(
        "--rows", type=Path, default=None, help="a JSON-lines file of worlds read, resumed from"
    )
    args = parser.parse_args()
    if not jax.config.read("jax_enable_x64"):
        raise SystemExit("run with JAX_ENABLE_X64=1: the oracles' gaps are below float32's")
    rows = []
    if args.rows is not None and args.rows.exists():
        rows = [json.loads(line) for line in args.rows.read_text().splitlines() if line]
    done = {(r["environment"], r["seed"]) for r in rows}
    for environment in ENVIRONMENTS:
        seeds = list(FAMILIES[environment].pilots[environment])
        if len(seeds) < args.worlds:
            raise SystemExit(f"{environment} has {len(seeds)} pilot worlds, not {args.worlds}")
        for seed in seeds[: args.worlds]:
            if (environment, seed) in done:
                continue
            read = world_rows(environment, seed)
            rows.extend(read)
            if args.rows is not None:
                with args.rows.open("a") as file:
                    file.writelines(json.dumps(r) + "\n" for r in read)
            print(environment, seed, flush=True)
    wanted = {e: list(FAMILIES[e].pilots[e])[: args.worlds] for e in ENVIRONMENTS}
    rows = [r for r in rows if r["seed"] in wanted[r["environment"]]]
    summary = summarise(rows)
    record: dict[str, Any] = {
        "worlds": args.worlds,
        "delta": DELTA,
        "chc": chc.__version__,
        "flat_max": max(abs(r["flat"]) for r in rows),
        "summary": summary,
        "verdict": verdict(summary),
        "rows": rows,
    }
    if args.m3 is not None:
        record["m3"] = m3_reading(args.m3)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "schedule_gain_pilot.md").write_text(report(record))
    (args.out / "schedule_gain_pilot.json").write_text(json.dumps(record, indent=1) + "\n")
    print(record["verdict"])


if __name__ == "__main__":
    main()
