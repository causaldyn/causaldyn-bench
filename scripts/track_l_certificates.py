"""Track L: what ``prescribe``'s certificate said on each of the 30 logs, read against the SCM.

The CHC arm of :mod:`causaldyn_bench.dcbo_track` keeps only the schedule. This script fits the same
prescriptions again and records, per log, what the library said about them:

1. **At the arm's own settings** (no ``tolerance``, so no tube): the identification status, the
   certificate status, the certified horizon, ``lever_range_step``, the estimability, every
   warning the ``chc`` loggers emit at ``WARNING`` or above, and ``Prescription.explain()``. The
   schedule and its regret are checked against the committed ``results/track_l.json``.
2. **With a tube** (``tolerance`` one log-range of ``Y``): the tube's radius at each step against
   the SCM's own outcome along the plan. The structural equations are the oracle: they are DCBO's,
   not CHC's. Under ``do(X, Z)`` at every step ``Y_t`` is affine in its own ``N(0, 1)`` noise on all
   three SCMs, so the noise-free path is the plant's mean path; the share of simulated plant paths
   inside the tube is read beside it. The radius does not depend on ``tolerance``, so a step whose
   noise-free outcome is outside its radius is certified, and wrong, at every tolerance at or above
   the largest radius up to it, unless ``lever_range_step`` ends the certificate before it.
3. **Against the four facade properties** of :mod:`causaldyn_bench.dcbo_track` (its docstring,
   items 1-4). Regret at a step splits exactly into the part the exploration set costs -- the best
   response over ``do(X, Z)`` less the best over every set, given the arm's own past (property 2)
   -- and the rest, the levels chosen within ``do(X, Z)``. The rest is properties 1, 3 and 4
   together; ``facade floor`` is the regret of a plan that knows the SCM and still minimises
   ``sum_t Y_t`` over ``do(X, Z)`` at every step, the limit of the arm's far set point (property
   1 and 2 with a perfect model). What the arm loses beyond it is what a log-only fit
   (property 3) in one control-affine, time-invariant class (property 4) costs; the two are not
   separated here.

The decision rule is plan 39's TC1: a certified step whose true outcome lies outside the tube is a
defect; otherwise the losses are a scope limit, and the report says which.

    JAX_ENABLE_X64=1 uv run python -u scripts/track_l_certificates.py --out results
"""

from __future__ import annotations

import argparse
import json
import logging
import warnings
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np
from chc.decision import Prescription

from causaldyn_bench.dcbo_scm import (
    _REFINE_POINTS,
    _REFINE_ROUNDS,
    DOMAIN,
    EXPLORATION_SETS,
    GRID,
    HORIZON,
    ORIGIN,
    SCMS,
    Array,
    Decision,
    DynamicSCM,
    Slice,
    best_response,
    sample_log,
    score,
)
from causaldyn_bench.dcbo_track import (
    CHC,
    REFERENCE,
    SEEDS,
    chc_prescription,
    load_reference,
)

COMMITTED = Path(__file__).resolve().parents[1] / "results" / "track_l.json"
TUBE_SPAN = 1.0  # the tube's tolerance, in log-ranges of Y
DRAWS = 4000  # simulated plant paths per log for the tube's coverage
PAIR = ("X", "Z")


@dataclass(frozen=True)
class LogRecord:
    """One log: the certificate at the arm's settings, the tube against the SCM, the split."""

    scm: str
    seed: int
    # the arm's schedule, its regret, and the committed run's
    levels: list[list[float]]
    regret: float
    committed_regret: float
    committed_levels_match: bool
    dcbo_regret: float
    loss: float  # CHC's total regret less DCBO's on the same log
    # what prescribe said at the arm's settings
    identification: str
    adjustment_status: str
    certificate_status: str
    certified_horizon: int | None
    trustworthy_steps: int
    lever_range_step: int | None
    estimability: str | None
    regret_status: str | None
    warnings: list[dict[str, Any]]
    explain: str
    # the tube, asked for at TUBE_SPAN log-ranges
    tolerance: float
    tube_same_plan: bool
    tube_certificate_status: str
    tube_certified_horizon: int | None
    tube_lever_range_step: int | None
    tube_warnings: list[dict[str, Any]]
    radius: list[float]  # steps 0..T-1, the tube at the state each action leads to
    predicted: list[float]
    true: list[float]  # the SCM's noise-free Y_t along the plan: the plant's mean path
    outside: list[bool]  # |true - predicted| > radius
    coverage: list[float]  # share of simulated plant paths inside the radius
    certifiable_from: list[float | None]  # least tolerance certifying the step; None, none does
    certified_outside: int  # steps certified at `tolerance` whose true outcome is outside
    certifiable_outside: int  # steps certifiable at some tolerance whose true outcome is outside
    # the regret against the four facade properties
    restriction: float  # property 2: best over do(X, Z) less the best over every set, own path
    within_pair: float  # the rest of the regret: properties 1, 3, 4
    facade_floor: float  # perfect model, sum_t Y_t, do(X, Z): properties 1 and 2 alone
    corner: bool  # every planned level on a bound of its box


class _Captured(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.records: list[dict[str, Any]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(
            {
                "logger": record.name,
                "level": record.levelname,
                "event": getattr(record, "chc_event", None),
                "message": record.getMessage(),
            }
        )


@contextmanager
def _warnings_of_chc() -> Generator[list[dict[str, Any]]]:
    """Every ``chc`` log record at ``WARNING`` or above, and every Python warning, in one list."""
    handler = _Captured()
    logger = logging.getLogger("chc")
    logger.addHandler(handler)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        yield handler.records
    logger.removeHandler(handler)
    handler.records.extend(
        {
            "logger": "warnings",
            "level": w.category.__name__,
            "event": None,
            "message": str(w.message),
        }
        for w in caught
    )


def _levels(prescription: Prescription) -> Array:
    return np.asarray(prescription.schedule.magnitudes, dtype=np.float64)


def _decisions(levels: Array) -> tuple[Decision, ...]:
    return tuple(Decision(PAIR, (float(x), float(z))) for x, z in levels)


def _best_pair(scm: DynamicSCM, t: int, prev: Slice) -> float:
    """The lowest noise-free ``Y_t`` over ``do(X, Z)`` alone, refined as the port's oracle is."""
    axes = [np.linspace(*DOMAIN[name], GRID) for name in PAIR]
    spacing = np.array([axis[1] - axis[0] for axis in axes])
    levels, value = _pair_minimum(scm, t, prev, axes)
    for _ in range(_REFINE_ROUNDS):
        axes = [
            np.linspace(max(DOMAIN[n][0], c - s), min(DOMAIN[n][1], c + s), _REFINE_POINTS)
            for n, c, s in zip(PAIR, levels, spacing, strict=True)
        ]
        levels, value = _pair_minimum(scm, t, prev, axes)
        spacing = spacing / 10.0
    return value


def _pair_minimum(scm: DynamicSCM, t: int, prev: Slice, axes: list[Array]) -> tuple[Array, float]:
    x, z = (mesh.ravel() for mesh in np.meshgrid(*axes, indexing="ij"))
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        y = scm.step(t, prev, do_x=x, do_z=z).y
    y = np.where(np.isfinite(y), y, np.inf)
    index = int(np.argmin(y))
    return np.array([x[index], z[index]]), float(y[index])


def restriction(scm: DynamicSCM, levels: Array) -> float:
    """Property 2's share of the regret along the plan's own path: per step, the best response over
    ``do(X, Z)`` less the best over every exploration set, both given the plan's past."""
    prev, total = ORIGIN, 0.0
    for t, decision in enumerate(_decisions(levels)):
        total += _best_pair(scm, t, prev) - best_response(scm, t, prev).value
        prev = scm.step(
            t, prev, do_x=np.asarray(decision.levels[0]), do_z=np.asarray(decision.levels[1])
        )
    return total


def _rollout_sum(scm: DynamicSCM, levels: Array) -> Array:
    """``sum_t Y_t`` on the noise-free SCM for a batch of ``(batch, T, 2)`` schedules."""
    prev, total = ORIGIN, np.zeros(levels.shape[0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for t in range(levels.shape[1]):
            prev = scm.step(t, prev, do_x=levels[:, t, 0], do_z=levels[:, t, 1])
            total = total + prev.y
    return np.where(np.isfinite(total), total, np.inf)


def facade_plan(scm: DynamicSCM, sweeps: int = 4) -> Array:
    """The schedule minimising ``sum_t Y_t`` over ``do(X, Z)`` at every step on the true SCM.

    Coordinate search over the steps, each step's pair on the port's grid then refined, until a
    sweep moves nothing. Exact on these three SCMs, whose ``sum_t Y_t`` under ``do(X, Z)`` is a sum
    of one term per step: ``sum_t (T - t) g(Z_t)`` on ``stat``, the same in ``(X_t, Z_t)`` on
    ``ind``, and ``Y_0 + |Z_2| - Z_1`` on ``nonstat``. A level ``sum_t Y_t`` does not read (``X``
    on ``stat`` and ``nonstat``) ties, and goes to its grid's first point, as the port's oracle
    breaks ties.
    """
    plan = np.zeros((HORIZON, 2))
    for _ in range(sweeps):
        before = plan.copy()
        for t in range(HORIZON):
            axes = [np.linspace(*DOMAIN[name], GRID) for name in PAIR]
            spacing = np.array([axis[1] - axis[0] for axis in axes])
            for round_ in range(_REFINE_ROUNDS + 1):
                if round_:
                    axes = [
                        np.linspace(
                            max(DOMAIN[n][0], c - s), min(DOMAIN[n][1], c + s), _REFINE_POINTS
                        )
                        for n, c, s in zip(PAIR, plan[t], spacing, strict=True)
                    ]
                    spacing = spacing / 10.0
                x, z = (mesh.ravel() for mesh in np.meshgrid(*axes, indexing="ij"))
                batch = np.repeat(plan[None], x.size, axis=0)
                batch[:, t, 0], batch[:, t, 1] = x, z
                plan[t] = batch[int(np.argmin(_rollout_sum(scm, batch))), t]
        if np.array_equal(plan, before):
            return plan
    raise ValueError(f"the coordinate search on {scm.name} still moved after {sweeps} sweeps")


def plant_paths(scm: DynamicSCM, levels: Array, draws: int, seed: int) -> Array:
    """``(draws, T)`` plant paths of ``Y`` under the plan; ``do(X, Z)`` leaves ``Y``'s noise."""
    noise = np.random.default_rng(seed).standard_normal((HORIZON, draws))
    zero = np.zeros(draws)
    prev, paths = Slice(zero, zero, zero), []
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in range(HORIZON):
            prev = scm.step(
                t,
                prev,
                Slice(zero, zero, noise[t]),
                do_x=np.full(draws, levels[t, 0]),
                do_z=np.full(draws, levels[t, 1]),
            )
            paths.append(prev.y)
    return np.stack(paths, axis=1)


def _committed(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    raw = json.loads(path.read_text())
    return {
        name: {run["seed"]: run for run in record["runs"][CHC]}
        for name, record in raw["scms"].items()
    }


def record_log(
    scm: DynamicSCM,
    seed: int,
    committed: dict[str, Any],
    dcbo_regret: float,
    floor: float,
) -> LogRecord:
    with _warnings_of_chc() as said:
        prescription = chc_prescription(scm, seed)
    certificate = prescription.certificate
    levels = _levels(prescription)
    scored = score(scm, _decisions(levels))

    log = sample_log(scm, seed)
    tolerance = TUBE_SPAN * float(np.ptp(log["Y"]))
    with _warnings_of_chc() as tube_said:
        tubed = chc_prescription(scm, seed, tolerance=tolerance)
    plan = tubed.plan
    if plan is None or plan.uncertainty_tube is None:
        raise ValueError(f"{scm.name} seed {seed}: no tube was evaluated at tolerance {tolerance}")
    tube_levels = _levels(tubed)
    radius = np.asarray(plan.uncertainty_tube, dtype=np.float64)[1:]
    predicted = np.asarray(plan.trajectory, dtype=np.float64)[1:, 0]
    true = np.asarray(score(scm, _decisions(tube_levels)).outcomes)
    gap = np.abs(true - predicted)
    outside = gap > radius
    paths = plant_paths(scm, tube_levels, DRAWS, seed)
    coverage = (np.abs(paths - predicted) <= radius).mean(axis=0)
    end = (
        HORIZON
        if tubed.certificate.lever_range_step is None
        else tubed.certificate.lever_range_step
    )
    reach = np.maximum.accumulate(radius)
    certifiable_from = [float(reach[k]) if k < end else None for k in range(HORIZON)]
    certified = tubed.certificate.certified_horizon or 0
    restricted = restriction(scm, levels)

    lo = np.array([DOMAIN[name][0] for name in PAIR])
    hi = np.array([DOMAIN[name][1] for name in PAIR])
    return LogRecord(
        scm=scm.name,
        seed=seed,
        levels=levels.tolist(),
        regret=scored.total_regret,
        committed_regret=float(sum(committed["regret"])),
        committed_levels_match=bool(
            np.array_equal(levels, np.array([d["levels"] for d in committed["decisions"]]))
        ),
        dcbo_regret=dcbo_regret,
        loss=scored.total_regret - dcbo_regret,
        identification=certificate.identification,
        adjustment_status=certificate.adjustment.status,
        certificate_status=certificate.certificate_status,
        certified_horizon=certificate.certified_horizon,
        trustworthy_steps=certificate.trustworthy_steps,
        lever_range_step=certificate.lever_range_step,
        estimability=certificate.estimability,
        regret_status=certificate.regret_status,
        warnings=said,
        explain=prescription.explain(),
        tolerance=tolerance,
        tube_same_plan=bool(np.array_equal(levels, tube_levels)),
        tube_certificate_status=tubed.certificate.certificate_status,
        tube_certified_horizon=tubed.certificate.certified_horizon,
        tube_lever_range_step=tubed.certificate.lever_range_step,
        tube_warnings=tube_said,
        radius=radius.tolist(),
        predicted=predicted.tolist(),
        true=true.tolist(),
        outside=outside.tolist(),
        coverage=coverage.tolist(),
        certifiable_from=certifiable_from,
        certified_outside=int(outside[:certified].sum()),
        certifiable_outside=int(outside[:end].sum()),
        restriction=restricted,
        within_pair=scored.total_regret - restricted,
        facade_floor=floor,
        corner=bool(np.all(np.isclose(levels, lo) | np.isclose(levels, hi))),
    )


def _events(said: Sequence[dict[str, Any]]) -> str:
    counts: dict[str, int] = {}
    for item in said:
        key = f"{item['event'] or item['level']}"
        counts[key] = counts.get(key, 0) + 1
    return ", ".join(f"{k} x{v}" if v > 1 else k for k, v in counts.items()) or "none"


def _ranked(text: str) -> str:
    return "; ".join(" ".join(line.split()) for line in text.splitlines()[1:])


def _steps(values: Sequence[float | None], digits: int = 2) -> str:
    return ", ".join("-" if v is None else f"{v:.{digits}f}" for v in values)


def _scope(records: list[LogRecord]) -> list[str]:
    losses = [r for r in records if r.loss > 0.0]
    n = len(records)
    beyond = sum(r.regret - r.facade_floor for r in losses) / sum(r.regret for r in losses)
    identified = sum(r.identification != "not_identified" for r in records)
    evaluated = sum(r.certificate_status != "not_evaluated" for r in records)
    tubed = [r for r in records if (r.tube_certified_horizon or 0) > 0]
    tubed_losses = sum(r.loss > 0.0 for r in tubed)
    steps = sum(r.tube_certified_horizon or 0 for r in tubed)
    floor = min(min(r.coverage[: r.tube_certified_horizon]) for r in tubed) if tubed else None
    misses = [
        f"{r.scm} seed {r.seed} step {k} (coverage {r.coverage[k]:.3f}, `lever_range_step` "
        f"{r.tube_lever_range_step})"
        for r in records
        for k, out in enumerate(r.outside)
        if out
    ]
    refused = sum(r.regret_status == "refused" for r in records)
    corners = sum(r.corner for r in losses)
    return [
        "## Scope statement",
        "",
        "At the arm's settings `prescribe` is asked for no tolerance, so its certificate evaluates "
        f"no tube: {n - evaluated} of {n} logs read `not_evaluated` and `trustworthy_steps` 0. It "
        f"identifies the effect from the SCM's within-slice graph on {identified} of {n} logs "
        "and refuses none. A schedule with no certified step is the library's statement that "
        "nothing bounds its predicted path, not a claim that the plan is good.",
        "",
        f"Asked for a tube at {TUBE_SPAN:g} log-range, it certifies {steps} steps on "
        f"{len(tubed)} logs, {tubed_losses} of them losses, and every certified step holds the "
        "SCM's true outcome"
        + ("" if floor is None else f" (simulated plant paths inside: at least {floor:.3f})")
        + ". "
        + (
            f"The true outcome leaves the tube at {len(misses)} step(s), each at or past "
            f"`lever_range_step`, where the certificate ends: {'; '.join(misses)}. "
            if misses
            else ""
        )
        + "The tube bounds the error of the predicted path, not the regret against DCBO's "
        "per-step optimum, which no certificate field bounds here (`regret_status` `refused` on "
        f"{refused} of {n}). A certified plan can lose.",
        "",
        f"Of the losing logs' regret, {beyond:.0%} lies beyond what a plan that knew the SCM "
        "would lose under the facade's objective and its every-lever-every-step schedule: the "
        "cost of a log-only fit (property 3) in one control-affine, time-invariant class "
        f"(property 4), whose plan is a vertex of the levers' box on {corners} of {len(losses)} "
        "losing logs.",
        "",
    ]


def _defect(records: list[LogRecord]) -> list[str]:
    return [
        "## Defect",
        "",
        *(
            f"- {r.scm} seed {r.seed}: steps "
            f"{[k for k, out in enumerate(r.outside) if out and r.certifiable_from[k] is not None]}"
            " are certifiable and their true outcome lies outside the tube."
            for r in records
            if r.certifiable_outside
        ),
        "",
    ]


def _markdown(records: list[LogRecord], floors: dict[str, dict[str, Any]], *, x64: bool) -> str:
    losses = [r for r in records if r.loss > 0.0]
    refused = sum(r.identification == "not_identified" for r in records)
    warned = sum(bool(r.warnings) for r in records)
    certified = sum(r.trustworthy_steps > 0 for r in records)
    certified_outside = sum(r.certified_outside for r in records)
    certifiable_outside = sum(r.certifiable_outside for r in records)
    steps_outside = sum(sum(r.outside) for r in records)
    reproduced = sum(
        r.committed_levels_match and abs(r.regret - r.committed_regret) <= 1e-12 for r in records
    )
    statuses = sorted({r.certificate_status for r in records})
    tube_statuses: dict[str, int] = {}
    for r in records:
        tube_statuses[r.tube_certificate_status] = (
            tube_statuses.get(r.tube_certificate_status, 0) + 1
        )
    defect = certified_outside + certifiable_outside > 0
    by_scm = ", ".join(
        f"{s.name} {sum(r.loss > 0.0 for r in records if r.scm == s.name)}" for s in SCMS
    )

    def row(*cells: object) -> str:
        return "| " + " | ".join(str(c) for c in cells) + " |"

    lines = [
        "# Track L -- what `prescribe`'s certificate said on each log",
        "",
        "Written by `scripts/track_l_certificates.py` (its docstring has the method). The 30 logs "
        "of `track_l.md`, the CHC arm at its own settings: no `tolerance`, so no tube. Then the "
        f"same fit with `tolerance` = {TUBE_SPAN:g} log-range of `Y`, its tube read against the "
        "SCM's structural equations, which are DCBO's, not CHC's. CHC fitted at "
        f"{'float64' if x64 else 'float32'}.",
        "",
        "## Summary",
        "",
        f"- Reproduction: {reproduced} of {len(records)} logs give the committed schedule and "
        "regret of `track_l.json` exactly.",
        f"- Losses to DCBO: {len(losses)} of {len(records)} logs ({by_scm}).",
        f"- At the arm's settings: refused (not identified) {refused}; warned {warned}; "
        f"any step certified {certified}. Certificate status: {', '.join(statuses)}.",
        f"- With the tube: {', '.join(f'{k} {v}' for k, v in sorted(tube_statuses.items()))}. "
        f"Steps whose noise-free outcome lies outside the tube: {steps_outside} of "
        f"{HORIZON * len(records)}; of them certified at {TUBE_SPAN:g} log-range "
        f"{certified_outside}, certifiable at any tolerance {certifiable_outside}.",
        f"- Outcome by plan 39's TC1 rule: **{'defect' if defect else 'scope limit'}**.",
        "",
        "## The certificate at the arm's settings",
        "",
        row(
            "scm",
            "seed",
            "regret (committed)",
            "CHC - DCBO",
            "identification",
            "certificate",
            "certified horizon",
            "trustworthy steps",
            "lever_range_step",
            "estimability",
            "regret_status",
            "warnings",
            "explain()",
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(
            row(
                r.scm,
                r.seed,
                f"{r.regret:.4f} ({r.committed_regret:.4f})",
                f"{r.loss:+.4f}",
                r.identification,
                r.certificate_status,
                "-" if r.certified_horizon is None else r.certified_horizon,
                r.trustworthy_steps,
                "-" if r.lever_range_step is None else r.lever_range_step,
                r.estimability,
                r.regret_status,
                _events(r.warnings),
                _ranked(r.explain),
            )
            for r in records
        ),
        "",
        f"## The tube at `tolerance` = {TUBE_SPAN:g} log-range, against the SCM",
        "",
        "Steps t = 0, 1, 2. `radius` is the tube at the state step t leads to; `|true - pred|` the "
        "noise-free outcome's distance from the predicted path; `coverage` the share of "
        f"{DRAWS} simulated plant paths inside the radius (the tube claims 0.95); `certifiable "
        "from` the least tolerance that certifies the step, `-` where `lever_range_step` ends the "
        "certificate first.",
        "",
        row(
            "scm",
            "seed",
            "tolerance",
            "same plan",
            "certificate",
            "certified horizon",
            "radius",
            "|true - pred|",
            "outside",
            "coverage",
            "certifiable from",
            "warnings",
        ),
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *(
            row(
                r.scm,
                r.seed,
                f"{r.tolerance:.3f}",
                "yes" if r.tube_same_plan else "no",
                r.tube_certificate_status,
                "-" if r.tube_certified_horizon is None else r.tube_certified_horizon,
                _steps(r.radius),
                _steps([abs(a - b) for a, b in zip(r.true, r.predicted, strict=True)]),
                sum(r.outside),
                _steps(r.coverage, 3),
                _steps(r.certifiable_from),
                _events(r.tube_warnings),
            )
            for r in records
        ),
        "",
        "## The regret against the four facade properties",
        "",
        "`restriction` is property 2 (every lever at every step) along the arm's own path; "
        "`within do(X, Z)` the rest of its regret, properties 1, 3 and 4 together. `facade floor` "
        "is the regret of a plan that knows the SCM and minimises `sum_t Y_t` over `do(X, Z)`: "
        "properties 1 and 2 alone. `beyond floor` is the regret less the floor: what the log-only "
        "fit (3) in one control-affine, time-invariant class (4) costs. Property 3 is active on "
        "every log by design: the arm reads the log and runs no experiment. `corner`: every "
        "planned level on a bound of its box.",
        "",
        row("facade plan", "levels (X, Z) at t = 0, 1, 2", "regret", "of it, restriction (2)"),
        "|---|---|---|---|",
        *(
            row(
                name,
                "; ".join(f"({x:.4g}, {z:.4g})" for x, z in floor["levels"]),
                f"{floor['regret']:.4f}",
                f"{floor['restriction']:.4f}",
            )
            for name, floor in floors.items()
        ),
        "",
        row(
            "scm",
            "seed",
            "regret",
            "restriction (2)",
            "within do(X, Z) (1, 3, 4)",
            "facade floor (1, 2)",
            "beyond floor (3, 4)",
            "corner",
        ),
        "|---|---|---|---|---|---|---|---|",
        *(
            row(
                r.scm,
                r.seed,
                f"{r.regret:.4f}",
                f"{r.restriction:.4f}",
                f"{r.within_pair:.4f}",
                f"{r.facade_floor:.4f}",
                f"{r.regret - r.facade_floor:.4f}",
                "yes" if r.corner else "no",
            )
            for r in records
        ),
        "",
        "## Warnings at the arm's settings, verbatim",
        "",
        *(
            f"- {r.scm} seed {r.seed}, `{w['event']}`: {w['message']}"
            for r in records
            for w in r.warnings
        ),
        *(["- none"] if warned == 0 else []),
        "",
        *(_defect(records) if defect else _scope(records)),
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    parser.add_argument("--committed", type=Path, default=COMMITTED)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    reference = load_reference(args.reference)
    committed = _committed(args.committed)
    x64 = bool(jnp.zeros(()).dtype == jnp.float64)
    records: list[LogRecord] = []
    floors: dict[str, dict[str, Any]] = {}
    for scm in SCMS:
        plan = facade_plan(scm)
        floor = score(scm, _decisions(plan)).total_regret
        floors[scm.name] = {
            "levels": plan.tolist(),
            "regret": floor,
            "restriction": restriction(scm, plan),
        }
        for seed in args.seeds:
            dcbo = score(scm, reference.runs[scm.name][seed]["DCBO"].decisions).total_regret
            records.append(record_log(scm, seed, committed[scm.name][seed], dcbo, floor))
            last = records[-1]
            print(
                scm.name,
                seed,
                last.certificate_status,
                last.tube_certificate_status,
                sum(last.outside),
                flush=True,
            )

    args.out.mkdir(parents=True, exist_ok=True)
    text = _markdown(records, floors, x64=x64)
    (args.out / "track_l_certificates.md").write_text(text)
    record = {
        "seeds": args.seeds,
        "x64": x64,
        "tube_span": TUBE_SPAN,
        "draws": DRAWS,
        "exploration_sets": [list(s) for s in EXPLORATION_SETS],
        "facade_plans": floors,
        "logs": [asdict(r) for r in records],
    }
    (args.out / "track_l_certificates.json").write_text(json.dumps(record, indent=1) + "\n")
    print(text)


if __name__ == "__main__":
    main()
