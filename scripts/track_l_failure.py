"""Track L: the regret each of the four limits of ``prescribe`` accounts for, one lifted at a time.

:mod:`causaldyn_bench.dcbo_track` names four things the facade cannot state about DCBO's problems
(its docstring, items 1-4). This script lifts each alone, through chc's public API, on the same ten
logs, and leaves every other argument of the arm (:func:`causaldyn_bench.dcbo_track.
chc_prescription`) as it is. Each lifted arm is scored as the track scores the arm, against the
best response per step to its own history, refined past the reference's grid; the score is exact.

1. *Minimise.* DCGO (Eq. (1)) takes the argmin of ``Y_t`` step by step, given the steps before it:
   a lexicographic order over ``Y_0, Y_1, Y_2``, since ``Y_t`` reads no later action. The arm's one
   far set point minimises ``sum_t Y_t`` instead. Lifted: a set point per step
   (``Target(value=schedule)``), each ``STEP_RATIO`` times further below the lowest logged ``Y``
   than the next step's, the last at the arm's own ``SETPOINT_SPAN``, so the weight of ``Y_t`` in
   the cost falls by ``STEP_RATIO`` a step. ``STEP_RATIO`` is fixed by float64, not fitted: at
   ``100`` the first step's set point is ``1e7`` log-ranges down, and a move of ``0.01`` in the last
   step's ``Y`` still moves the cost by more than ``1e-14`` of itself.
2. *Which variables.* DCBO's exploration set at each step, read from its run on the same log, so
   the choice is the reference's and the levels are the fit's. ``prescribe`` holds a lever only for
   the whole plan, so step ``t``'s levels come from a plan that holds each lever outside DCBO's set
   at its logged mean at ``t`` (``Lever(name, v, v)``); a step DCBO plays ``do(X, Z)`` keeps the
   arm's plan. The lifted arm plays ``do`` on DCBO's set alone, and a lever outside it follows its
   own structural equation.
3. *Experiments.* The reference spends ``number_of_trials`` explorative interventions a step on the
   true SCM, ``number_of_trials * T`` in a run. The fit gets as many interventional rows:
   ``number_of_trials`` more series of ``T`` steps, each step under ``do(X, Z)`` at levels drawn
   uniformly from the box, with the noise-free outcome the reference's queries read, beside the
   log's ten series. The set point stays the log's.
4. *The model class.* The SCM's own equations as ``known`` physics, so the fitted residual is left
   only the log's noise. On ``nonstat``, ``Y_2`` reads ``Z_1``, which a transition whose only state
   is the target cannot hold: a constraint on ``Z_{t-1}`` (``Constraint("Zlag", *DOMAIN["Z"])``,
   which ``do(Z)`` inside its box never breaks) adds it as a state, as ``prescribe`` adds every
   constrained column, and ``known`` reads the step's equation off the clock. The constraint prices
   the plan and does not move it (``hold_constraints`` stays off).

Regret removed is the committed arm's total regret less the lifted arm's, seed by seed; its 95%
interval is the percentile interval of :func:`causaldyn_bench.dcbo_track.paired_intervals`, the
one resample of seeds the report's "CHC minus DCBO" is read under. The arm itself is refitted
first and must reproduce ``results/track_l.json`` exactly, or nothing is written.

    JAX_ENABLE_X64=1 uv run python -u scripts/track_l_failure.py --out results
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import chc
import jax.numpy as jnp
import numpy as np
from chc import CausalGraph, Constraint, Lever, Panel, Target, prescribe
from chc.decision import Prescription
from chc.dynamics import Dynamics

from causaldyn_bench.dcbo_scm import (
    DOMAIN,
    HORIZON,
    ORIGIN,
    SCMS,
    Array,
    Decision,
    DynamicSCM,
    ExplorationSet,
    sample_log,
    score,
)
from causaldyn_bench.dcbo_track import (
    CHC,
    NEAR_SPAN,
    REFERENCE,
    SEEDS,
    SETPOINT_SPAN,
    Interval,
    _panel,
    load_reference,
    paired_intervals,
)

COMMITTED = Path(__file__).resolve().parents[1] / "results" / "track_l.json"
PAIR: ExplorationSet = ("X", "Z")
LIMITS = ("objective", "variables", "experiments", "model class")
STEP_RATIO = 100.0
LAG = "Zlag"  # Z_{t-1}, the state nonstat's last slice reads


def _stat(t: Any, x: Any, u: Any) -> Any:
    return jnp.stack([jnp.cos(u[1]) - jnp.exp(-u[1] / 20.0)])


def _ind(t: Any, x: Any, u: Any) -> Any:
    return jnp.stack(
        [
            -2.0 * jnp.exp(-((u[0] - 1.0) ** 2) - (u[1] - 1.0) ** 2)
            - jnp.exp(-((u[0] + 1.0) ** 2) - u[1] ** 2)
        ]
    )


def _nonstat(t: Any, x: Any, u: Any) -> Any:
    y, lag, z = x[0], x[1], u[1]
    first = jnp.sqrt(jnp.abs(36.0 - (z - 1.0) ** 2)) + 1.0 - y
    change = z * jnp.cos(jnp.pi * z) - 2.0 * y
    after = jnp.abs(z) - 2.0 * y - lag
    return jnp.stack([jnp.where(t < 0.5, first, jnp.where(t < 1.5, change, after)), z - lag])


def _rate(scm: DynamicSCM) -> Dynamics:
    """The SCM's one-step map as the rate whose Euler step is it: ``Y_t - Y_{t-1}`` under
    ``do(X_t, Z_t)``, noise-free. On ``nonstat`` the state is ``(Y, Z_{t-1})``."""
    rates: dict[str, Dynamics] = {"stat": _stat, "ind": _ind, "nonstat": _nonstat}
    return rates[scm.name]


def _log_panel(log: dict[str, Array], seed: int, *, lag: bool) -> Panel:
    """:func:`causaldyn_bench.dcbo_track._panel`, with ``Z_{t-1}`` beside ``Y_{t-1}`` on a lag."""
    if not lag:
        return _panel(log, seed)
    n, horizon = log["Y"].shape
    unit, period = np.divmod(np.arange(n * (horizon + 1)), horizon + 1)
    step = np.minimum(period, horizon - 1)
    lagged = {
        name: np.concatenate([np.zeros((n, 1)), log[name]], axis=1)[unit, period]
        for name in ("Y", "Z")
    }
    return Panel.from_frame(
        {
            "unit": unit,
            "period": period,
            "Y": lagged["Y"],
            "X": log["X"][unit, step],
            "Z": log["Z"][unit, step],
            LAG: lagged["Z"],
        },
        unit="unit",
        time="period",
        seed=seed,
    )


def experiments(scm: DynamicSCM, seed: int, series: int) -> dict[str, Array]:
    """``series`` interventional runs of ``T`` steps: ``do(X, Z)`` at every step, levels uniform in
    the box, the noise-free outcome. A stream of its own, so the log's draws are untouched."""
    rng = np.random.default_rng([seed, 1])
    levels = {name: rng.uniform(*DOMAIN[name], size=(series, HORIZON)) for name in PAIR}
    prev, ys = ORIGIN, []
    for t in range(HORIZON):
        prev = scm.step(t, prev, do_x=levels["X"][:, t], do_z=levels["Z"][:, t])
        ys.append(prev.y)
    return {**levels, "Y": np.stack(ys, axis=1)}


def arm(
    scm: DynamicSCM,
    seed: int,
    *,
    log: dict[str, Array] | None = None,
    levers: Sequence[Lever] | None = None,
    value: Any = None,
    known: bool = False,
) -> Prescription:
    """:func:`causaldyn_bench.dcbo_track.chc_prescription` with one of its arguments replaced.

    ``log`` is what the fit reads (the seed's log when None); the set point is read off the seed's
    log whatever it reads. ``known`` plans on the SCM's equations (:func:`_rate`).
    """
    own = sample_log(scm, seed)
    lo, hi = float(np.min(own["Y"])), float(np.max(own["Y"]))
    lag = known and scm.name == "nonstat"
    edges = (*scm.edges, ("Z", LAG), (LAG, "Y")) if lag else scm.edges
    return prescribe(
        _log_panel(own if log is None else log, seed, lag=lag),
        levers=[Lever(name, *DOMAIN[name]) for name in PAIR] if levers is None else levers,
        target=Target("Y", value=lo - SETPOINT_SPAN * (hi - lo) if value is None else value),
        horizon=HORIZON,
        adjustment=CausalGraph.from_edges(edges),
        constraints=[Constraint(LAG, *DOMAIN["Z"])] if lag else (),
        known=_rate(scm) if known else None,
        x0=jnp.zeros(2 if lag else 1),
        integrator="euler",
        seed=seed,
        nuisance_knots=None,
    )


def _levels(prescription: Prescription) -> Array:
    return np.asarray(prescription.schedule.magnitudes, dtype=np.float64)


def _pair(levels: Array) -> tuple[Decision, ...]:
    return tuple(Decision(PAIR, (float(x), float(z))) for x, z in levels)


@dataclass(frozen=True)
class Lifted:
    """One limit lifted on one log: what the arm played, its regret, and its fits."""

    decisions: list[dict[str, Any]]
    regret: list[float]
    fits: int
    seconds: float
    solver: list[str]


def _lifted(
    scm: DynamicSCM, decisions: Sequence[Decision], fitted: Sequence[Prescription], started: float
) -> Lifted:
    return Lifted(
        decisions=[{"variables": list(d.variables), "levels": list(d.levels)} for d in decisions],
        regret=list(score(scm, decisions).regret),
        fits=len(fitted),
        seconds=time.perf_counter() - started,
        solver=[str(p.plan.solver_status) for p in fitted if p.plan is not None],
    )


def lift(
    limit: str,
    scm: DynamicSCM,
    seed: int,
    *,
    baseline: Array,
    sets: Sequence[ExplorationSet],
    trials: int,
) -> Lifted:
    """The arm on ``scm``'s log at ``seed`` with ``limit`` lifted and nothing else changed."""
    started = time.perf_counter()
    log = sample_log(scm, seed)
    lo, hi = float(np.min(log["Y"])), float(np.max(log["Y"]))
    if limit == "objective":
        spans = SETPOINT_SPAN * STEP_RATIO ** np.arange(HORIZON - 1, -1, -1, dtype=np.float64)
        fitted = [arm(scm, seed, value=lo - spans * (hi - lo))]
        return _lifted(scm, _pair(_levels(fitted[0])), fitted, started)
    if limit == "variables":
        fitted, decisions = [], []
        for t, chosen in enumerate(sets):
            levels = baseline[t]
            if chosen != PAIR:
                held = [
                    Lever(name, *DOMAIN[name])
                    if name in chosen
                    else Lever(
                        name, float(np.mean(log[name][:, t])), float(np.mean(log[name][:, t]))
                    )
                    for name in PAIR
                ]
                fitted.append(arm(scm, seed, levers=held))
                levels = _levels(fitted[-1])[t]
            decisions.append(
                Decision(chosen, tuple(float(levels[PAIR.index(name)]) for name in chosen))
            )
        return _lifted(scm, decisions, fitted, started)
    if limit == "experiments":
        extra = experiments(scm, seed, trials)
        merged = {name: np.concatenate([log[name], extra[name]]) for name in log}
        fitted = [arm(scm, seed, log=merged)]
        return _lifted(scm, _pair(_levels(fitted[0])), fitted, started)
    if limit == "model class":
        fitted = [arm(scm, seed, known=True)]
        return _lifted(scm, _pair(_levels(fitted[0])), fitted, started)
    if limit == "near":
        fitted = [arm(scm, seed, value=lo - NEAR_SPAN * (hi - lo))]
        return _lifted(scm, _pair(_levels(fitted[0])), fitted, started)
    raise ValueError(f"no limit {limit!r}")


@dataclass(frozen=True)
class Cell:
    """One limit on one SCM over the seeds."""

    removed: Interval  # the committed arm's total regret less the lifted arm's
    against_dcbo: Interval  # the lifted arm's total regret less DCBO's
    total: float  # the lifted arm's mean total regret
    lower: int  # seeds at which the lifted arm's total regret is below DCBO's
    higher: int
    share: float | None  # removed over the committed CHC minus DCBO, where that excludes zero


def summarise(
    lifted: Sequence[Lifted], chc_total: Array, dcbo_total: Array, gap: Interval, n_boot: int
) -> Cell:
    total = np.array([sum(run.regret) for run in lifted])
    intervals = paired_intervals(
        {"removed": chc_total - total, "against": total - dcbo_total}, n_boot=n_boot
    )
    removed = intervals["removed"]
    return Cell(
        removed=removed,
        against_dcbo=intervals["against"],
        total=float(total.mean()),
        lower=int((total < dcbo_total).sum()),
        higher=int((total > dcbo_total).sum()),
        share=removed.mean / gap.mean if gap.lo > 0.0 else None,
    )


def _markdown(record: dict[str, Any]) -> str:
    names = [scm.name for scm in SCMS]
    cells = record["cells"]
    n = len(record["seeds"])

    def row(label: str, values: Sequence[str]) -> str:
        return f"| {label} | " + " | ".join(values) + " |"

    def interval(raw: dict[str, float]) -> str:
        return Interval(**raw).cell()

    header = [row("limit lifted", names), "|---|" + "---|" * len(names)]
    labels = {
        "objective": "objective: DCGO's per-step argmin, a set point per step",
        "variables": "variables: DCBO's exploration set per step",
        "experiments": f"experiments: {record['experiment_rows']} interventional rows",
        "model class": "model class: the SCM's equations as `known`",
    }
    gap = record["committed"]
    lines = [
        "# Track L -- the regret each limit of `prescribe` accounts for",
        "",
        "Written by `scripts/track_l_failure.py` (its docstring has the method). The four things "
        "`prescribe` cannot state about DCBO's problems (`causaldyn_bench.dcbo_track`, items 1-4), "
        "each lifted alone through chc's public API on the ten logs of `track_l.md`, every other "
        "argument of the arm unchanged; the refitted arm reproduces the committed schedule on "
        f"{record['reproduced']} of {len(names) * n} logs. Regret is scored as the track scores "
        "it, against the exact best response per step to the arm's own history. Seeds "
        f"{min(record['seeds'])}..{max(record['seeds'])} ({n}); 95% percentile intervals from "
        f"{record['boot']} paired bootstrap resamples of seeds, the resample `track_l.md` reads "
        f"CHC minus DCBO under. CHC {record['chc_version']}, fitted at "
        f"{'float64' if record['x64'] else 'float32'}.",
        "",
        "## Regret removed by lifting one limit, mean [95%]",
        "",
        "The committed arm's total regret less the lifted arm's, seed by seed: positive is regret "
        "the limit costs.",
        "",
        *header,
        *(
            row(labels[limit], [interval(cells[limit][s]["removed"]) for s in names])
            for limit in LIMITS
        ),
        row(
            "for scale: committed CHC minus DCBO",
            [interval(gap[s]["difference"]) for s in names],
        ),
        "",
        "## Share of the committed CHC minus DCBO",
        "",
        "Mean regret removed over the mean committed difference, where that difference's interval "
        "excludes zero; `-` where it does not. Each limit is lifted with the other three in place, "
        "so the shares do not add to the whole, and one above 100% is a lifted arm below DCBO.",
        "",
        *header,
        *(
            row(
                labels[limit],
                [
                    "-" if cells[limit][s]["share"] is None else f"{cells[limit][s]['share']:.0%}"
                    for s in names
                ],
            )
            for limit in LIMITS
        ),
        "",
        "## The lifted arm against DCBO on the same logs",
        "",
        "The lifted arm's total regret less DCBO's, mean [95%]; then the seeds at which the lifted "
        "arm's is lower / higher.",
        "",
        *header,
        *(
            row(
                labels[limit],
                [
                    f"{interval(cells[limit][s]['against_dcbo'])}; "
                    f"{cells[limit][s]['lower']} / {cells[limit][s]['higher']}"
                    for s in names
                ],
            )
            for limit in LIMITS
        ),
        row(
            "none (the committed arm)",
            [
                f"{interval(gap[s]['difference'])}; {gap[s]['lower']} / {gap[s]['higher']}"
                for s in names
            ],
        ),
        "",
        "## The set point the facade forces",
        "",
        f"Not a limit lifted: the arm with its one set point {NEAR_SPAN:g} log-range below the "
        f"lowest logged `Y` in place of {SETPOINT_SPAN:g}, the row `track_l.md` prints as a mean, "
        "here as regret removed, mean [95%].",
        "",
        row("set point", names),
        "|---|" + "---|" * len(names),
        row(
            f"{NEAR_SPAN:g} log-range down",
            [interval(record["near"][s]["removed"]) for s in names],
        ),
        "",
        "## How each limit is lifted",
        "",
        *(f"- **{limit}**: {record['how'][limit]}" for limit in LIMITS),
        "",
        "Wall-clock per fit is recorded in `track_l_failure.json` and quoted nowhere: it was not "
        "measured on a clean machine.",
    ]
    return "\n".join(lines) + "\n"


HOW = {
    "objective": (
        '`Target("Y", value=schedule)`, step t\'s set point '
        f"`{SETPOINT_SPAN:g} * {STEP_RATIO:g}^(T-1-t)` log-ranges below the lowest logged `Y`, so "
        "the cost weighs `Y_0` before `Y_1` before `Y_2`, DCGO's order."
    ),
    "variables": (
        "DCBO's exploration set at each step, from its run on the same log; step t's levels from "
        "`prescribe` with each lever outside the set held as `Lever(name, v, v)` at its logged "
        "mean at t, and the step played as `do` on DCBO's set alone. A step DCBO plays "
        "`do(X, Z)` keeps the arm's plan."
    ),
    "experiments": (
        "the reference's `number_of_trials` series more in the panel, `do(X, Z)` at every step "
        "at levels uniform in the box, noise-free outcomes as the reference's queries read: as "
        "many interventional rows as DCBO queried."
    ),
    "model class": (
        "`known=` the SCM's one-step map as an Euler rate, the fitted residual left the log's "
        "noise; on `nonstat` a `Constraint` on `Z_{t-1}` adds it as a state, and the rate reads "
        "the step off the clock."
    ),
}


def _committed(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--boot", type=int, default=10_000, help="paired bootstrap resamples")
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--committed", type=Path, default=COMMITTED)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    reference = load_reference(args.reference)
    trials = int(json.loads(args.reference.read_text())["settings"]["number_of_trials"])
    committed = _committed(args.committed)
    x64 = bool(jnp.zeros(()).dtype == jnp.float64)
    record: dict[str, Any] = {
        "seeds": args.seeds,
        "boot": args.boot,
        "x64": x64,
        "chc_version": chc.__version__,
        "setpoint_span": SETPOINT_SPAN,
        "near_span": NEAR_SPAN,
        "step_ratio": STEP_RATIO,
        "experiment_rows": trials * HORIZON,
        "how": HOW,
        "wall_clock": "runs[*][*].seconds; recorded, not quoted: not measured on a clean machine",
        "reproduced": 0,
        "committed": {},
        "cells": {limit: {} for limit in LIMITS},
        "near": {},
        "runs": {limit: {} for limit in (*LIMITS, "near")},
    }
    for scm in SCMS:
        scored = committed["scms"][scm.name]
        by_seed = {run["seed"]: run for run in scored["runs"][CHC]}
        dcbo_by_seed = {run["seed"]: run for run in scored["runs"]["DCBO"]}
        baselines = {}
        for seed in args.seeds:
            levels = _levels(arm(scm, seed))
            logged = np.array([d["levels"] for d in by_seed[seed]["decisions"]])
            if not np.array_equal(levels, logged):
                raise ValueError(
                    f"{scm.name} seed {seed}: the refitted arm plays {levels.tolist()}, the "
                    f"committed one {logged.tolist()}; rerun `just track-l` first"
                )
            baselines[seed] = levels
            record["reproduced"] += 1
        chc_total = np.array([sum(by_seed[s]["regret"]) for s in args.seeds])
        dcbo_total = np.array([sum(dcbo_by_seed[s]["regret"]) for s in args.seeds])
        gap = paired_intervals({"difference": chc_total - dcbo_total}, n_boot=args.boot)[
            "difference"
        ]
        record["committed"][scm.name] = {
            "chc": chc_total.tolist(),
            "dcbo": dcbo_total.tolist(),
            "difference": asdict(gap),
            "lower": int((chc_total < dcbo_total).sum()),
            "higher": int((chc_total > dcbo_total).sum()),
        }
        for limit in (*LIMITS, "near"):
            runs = [
                lift(
                    limit,
                    scm,
                    seed,
                    baseline=baselines[seed],
                    sets=[d.variables for d in reference.runs[scm.name][seed]["DCBO"].decisions],
                    trials=trials,
                )
                for seed in args.seeds
            ]
            cell = summarise(runs, chc_total, dcbo_total, gap, args.boot)
            (record["near"] if limit == "near" else record["cells"][limit])[scm.name] = asdict(cell)
            record["runs"][limit][scm.name] = [
                {"seed": seed, **asdict(run)} for seed, run in zip(args.seeds, runs, strict=True)
            ]
            print(scm.name, limit, cell.removed.cell(), flush=True)

    text = _markdown(record)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "track_l_failure.md").write_text(text)
    (args.out / "track_l_failure.json").write_text(json.dumps(record, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
