"""BN5: search for worlds that break a certificate, inside its premises and one premise outside.

A certificate states a claim and a level: an interval covers its truth on at least 95 % of logs, an
alarm sounds by decision ``H`` on at most ``H / A`` of the runs on an unchanged channel, a plant
inside the radius stays in the safe set over every certified step. The bench has measured each on
worlds it designed (Tracks O, P). This module searches for the world that breaks one: the world
whose violation rate most exceeds the stated level, among the worlds a box over the generator's
parameters admits, the box being the certificate's premises
(:mod:`causaldyn_bench.certificate_worlds`).

A search is a forking path: of many worlds the worst is the most flattered by its own noise. So
the design is frozen before the search (``results/certificates_adversarial_design.json``, which
:func:`design_record` writes and ``run`` refuses to run against unless it matches), and a result is
the frozen confirmation alone:

1. **random search**: points uniform in the box, few replicates each;
2. **cross-entropy refinement**: generations drawn from a Gaussian on the box's unit cube, each
   fitted to the previous generation's elite (the random stage's, first) and moved toward it by a
   fixed step;
3. **short list**: the best points of 1 and 2, each on fresh replicates, which takes the winner's
   noise out of the choice;
4. **confirmation**: the short list's best, on fresh seeds again, read by an exact one-sided
   binomial test of "the violation rate is at most the stated level", at 0.01 with Holm's step
   down over the certificates. A candidate that fails it is reported as unconfirmed.

The same four stages run outside the box, one premise at a time (a *sweep*); a break there is a
scope limit, reported as a silent-failure rate, and enters no Holm family.

Every replicate draws from ``(SEED, certificate, sweep, stage, generation, point, replicate)``, so
a world re-runs from its seed. Every evaluated point is appended to a progress file as it finishes,
so a stopped search resumes where it stopped; the cross-entropy generations are a function of the
finished ones, so a resumed search draws the points the uninterrupted one would have.

Precision: run at 64-bit (``JAX_ENABLE_X64=1``, ``just certificates-adversarial``), as Tracks O
and P.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
from scipy.stats import beta, binom

SEED = 20261208
ALPHA = 0.01  # the confirmation test's level, before Holm's step down over the certificates
DESIGN_PATH = Path("results/certificates_adversarial_design.json")
NAME = "certificates_adversarial"

Scale = Literal["linear", "log", "int", "choice"]
STAGES = ("random", "ce", "shortlist", "confirm")


@dataclass(frozen=True)
class Parameter:
    """One axis of a box over a world generator's parameters, read off one coordinate of the unit
    cube: ``linear`` and ``log`` between ``low`` and ``high``, ``int`` rounded between them, and
    ``choice`` one of ``choices`` by equal slices. A choice of one value is a fixed parameter."""

    name: str
    low: float = 0.0
    high: float = 0.0
    scale: Scale = "linear"
    choices: tuple[Any, ...] = ()

    def decode(self, unit: float) -> Any:
        if self.scale == "choice":
            return self.choices[min(int(unit * len(self.choices)), len(self.choices) - 1)]
        if self.scale == "log":
            return math.exp(math.log(self.low) + unit * (math.log(self.high) - math.log(self.low)))
        value = self.low + unit * (self.high - self.low)
        return round(value) if self.scale == "int" else value


def fixed(name: str, value: Any) -> Parameter:
    return Parameter(name, scale="choice", choices=(value,))


Box = tuple[Parameter, ...]


def decode(box: Box, unit: Sequence[float]) -> dict[str, Any]:
    return {p.name: p.decode(float(u)) for p, u in zip(box, unit, strict=True)}


@dataclass(frozen=True)
class Budget:
    """How many worlds, and how many replicates of each, every stage of one sweep reads."""

    random_points: int
    generations: int
    generation_points: int
    replicates: int  # per point of the random and cross-entropy stages
    elite: float  # the share of a generation the next is fitted to
    step: float  # how far each generation's mean and spread move toward their elite's
    spread_floor: float  # on the unit cube, so that no coordinate collapses before the last
    shortlist: int
    shortlist_replicates: int
    confirm_replicates: int

    def replicates_total(self) -> int:
        searched = (
            self.random_points + self.generations * self.generation_points
        ) * self.replicates
        return searched + self.shortlist * self.shortlist_replicates + self.confirm_replicates


@dataclass(frozen=True)
class Sweep:
    """A box and its budget. ``inside`` is the certificate's premises; any other name relaxes the
    one premise it names and keeps the rest."""

    name: str
    premise: str
    box: Box
    budget: Budget


class Certificate(Protocol):
    """A certificate, honest or planted, over its world generator.

    ``level`` is the violation rate the certificate states on a world; ``tolerance`` how far above
    it the confirmation test sets its null, the margin within which the bench already accepts a
    rate. ``run`` draws one replicate per seed of the world and returns how many of the replicates
    on which the certificate made its claim violated it, and on how many it made one."""

    @property
    def key(self) -> str: ...

    def level(self, world: Mapping[str, Any]) -> float: ...

    def tolerance(self) -> float: ...

    def run(self, world: Mapping[str, Any], seeds: Sequence[Sequence[int]]) -> tuple[int, int]: ...


def excess(violations: int, issued: int, level: float) -> float:
    """The violation rate less the stated level; a world where no claim was made violated none."""
    return (violations / issued if issued else 0.0) - level


def binomial_p(violations: int, issued: int, level: float) -> float:
    """Exact one-sided p-value of "the violation rate is at most ``level``": ``P(Bin(issued,
    level) >= violations)``. At ``level = 0``, a universal claim, one violation is a proof."""
    if violations == 0:
        return 1.0
    if level == 0.0:
        return 0.0
    return float(binom.sf(violations - 1, issued, level))


def holm(p_values: Mapping[str, float], alpha: float = ALPHA) -> dict[str, bool]:
    """Holm's step down: which hypotheses are rejected at family-wise ``alpha``."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    rejected, stopped = {}, False
    for rank, (key, p) in enumerate(ordered):
        stopped = stopped or p > alpha / (len(ordered) - rank)
        rejected[key] = not stopped
    return rejected


def clopper_pearson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    tail = (1.0 - level) / 2.0
    low = float(beta.ppf(tail, k, n - k + 1)) if k > 0 else 0.0
    high = float(beta.ppf(1.0 - tail, k + 1, n - k)) if k < n else 1.0
    return low, high


@dataclass(frozen=True)
class Point:
    stage: str
    generation: int
    index: int
    unit: tuple[float, ...]
    world: dict[str, Any]
    violations: int
    issued: int
    replicates: int
    level: float
    seconds: float

    def key(self) -> tuple[str, int, int]:
        return self.stage, self.generation, self.index

    def excess(self) -> float:
        return excess(self.violations, self.issued, self.level)


def replicate_seeds(
    certificate: int, sweep: int, stage: str, generation: int, index: int, replicates: int
) -> list[list[int]]:
    head = [SEED, certificate, sweep, STAGES.index(stage), generation, index]
    return [[*head, r] for r in range(replicates)]


def evaluate_point(
    key: str,
    certificate_index: int,
    sweep_index: int,
    box: Box,
    stage: str,
    generation: int,
    index: int,
    unit: tuple[float, ...],
    replicates: int,
) -> Point:
    """One world of the box, ``replicates`` times: what a worker runs. The certificate is looked up
    by its key in the worker, so that nothing but names and numbers crosses the process line."""
    from causaldyn_bench.certificate_worlds import resolve

    certificate = resolve(key)
    world = decode(box, unit)
    seeds = replicate_seeds(certificate_index, sweep_index, stage, generation, index, replicates)
    start = time.perf_counter()
    violations, issued = certificate.run(world, seeds)
    return Point(
        stage,
        generation,
        index,
        unit,
        world,
        violations,
        issued,
        replicates,
        certificate.level(world),
        time.perf_counter() - start,
    )


class Progress:
    """The points of one sweep evaluated so far, one JSON line each, appended as they finish."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.points: dict[tuple[str, int, int], Point] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                record = json.loads(line)
                record["unit"] = tuple(record["unit"])
                point = Point(**record)
                self.points[point.key()] = point

    def add(self, point: Point) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as out:
            out.write(json.dumps(asdict(point)) + "\n")
        self.points[point.key()] = point

    def stage(self, stage: str, generation: int | None = None) -> list[Point]:
        found = [
            p
            for p in self.points.values()
            if p.stage == stage and (generation is None or p.generation == generation)
        ]
        return sorted(found, key=lambda p: (p.generation, p.index))


Runner = Callable[[list[tuple[str, int, int, tuple[float, ...], int]]], Iterable[Point]]


def runner(
    key: str, certificate_index: int, sweep_index: int, box: Box, workers: int
) -> tuple[Runner, Callable[[], None]]:
    """A function that evaluates a batch of points, in this process or ``workers`` spawned ones,
    and the function that shuts it down. Spawned, not forked: JAX's threads do not survive a
    fork."""

    def task(job: tuple[str, int, int, tuple[float, ...], int]) -> tuple[Any, ...]:
        stage, generation, index, unit, replicates = job
        return (
            key,
            certificate_index,
            sweep_index,
            box,
            stage,
            generation,
            index,
            unit,
            replicates,
        )

    if workers <= 1:

        def serial(jobs: list[tuple[str, int, int, tuple[float, ...], int]]) -> Iterable[Point]:
            for job in jobs:
                yield evaluate_point(*task(job))

        return serial, lambda: None

    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))

    def parallel(jobs: list[tuple[str, int, int, tuple[float, ...], int]]) -> Iterable[Point]:
        futures = [pool.submit(evaluate_point, *task(job)) for job in jobs]
        for future in as_completed(futures):
            yield future.result()

    return parallel, pool.shutdown


def ranked(points: Iterable[Point]) -> list[Point]:
    """Worst first; ties go to the earlier stage, generation and point, so the order is a function
    of the results alone."""
    return sorted(points, key=lambda p: (-p.excess(), STAGES.index(p.stage), p.generation, p.index))


def _fit(elite: list[Point]) -> tuple[np.ndarray, np.ndarray]:
    units = np.array([p.unit for p in elite])
    return units.mean(axis=0), units.std(axis=0)


@dataclass(frozen=True)
class SweepResult:
    certificate: str
    sweep: str
    level: float
    evaluations: int  # replicates read across every stage
    worlds: int  # points evaluated across every stage
    best_searched: dict[str, Any]
    candidate: dict[str, Any]
    confirmation: dict[str, Any]
    seconds: float  # wall-clock summed over points; recorded, not quoted


def search(
    certificate_index: int,
    sweep_index: int,
    key: str,
    sweep: Sweep,
    progress: Progress,
    workers: int = 1,
    log: Callable[[str], None] = lambda _: None,
) -> SweepResult:
    """The four stages of one sweep, resumed from ``progress``."""
    budget, box = sweep.budget, sweep.box
    run, close = runner(key, certificate_index, sweep_index, box, workers)
    dims = len(box)

    def evaluate(stage: str, generation: int, units: np.ndarray, replicates: int) -> list[Point]:
        jobs = [
            (stage, generation, i, tuple(float(v) for v in unit), replicates)
            for i, unit in enumerate(units)
            if (stage, generation, i) not in progress.points
        ]
        for point in run(jobs):
            progress.add(point)
        log(f"{key} {sweep.name} {stage} {generation}: {len(units)} points")
        return progress.stage(stage, generation)

    try:
        rng = np.random.default_rng([SEED, certificate_index, sweep_index, 0])
        searched = evaluate(
            "random", 0, rng.random((budget.random_points, dims)), budget.replicates
        )
        n_elite = max(2, math.ceil(budget.elite * budget.random_points))
        mean, spread = _fit(ranked(searched)[:n_elite])
        spread = np.maximum(spread, budget.spread_floor)
        for g in range(1, budget.generations + 1):
            rng = np.random.default_rng([SEED, certificate_index, sweep_index, 1, g])
            units = np.clip(
                mean + spread * rng.standard_normal((budget.generation_points, dims)), 0.0, 1.0
            )
            generation = evaluate("ce", g, units, budget.replicates)
            searched += generation
            n_elite = max(2, math.ceil(budget.elite * budget.generation_points))
            elite_mean, elite_spread = _fit(ranked(generation)[:n_elite])
            mean = budget.step * elite_mean + (1.0 - budget.step) * mean
            spread = np.maximum(
                budget.step * elite_spread + (1.0 - budget.step) * spread, budget.spread_floor
            )
        # distinct worlds only: a clipped Gaussian can land on one corner twice
        listed: list[Point] = []
        for point in ranked(searched):
            if all(point.world != other.world for other in listed):
                listed.append(point)
            if len(listed) == budget.shortlist:
                break
        short = evaluate(
            "shortlist", 0, np.array([p.unit for p in listed]), budget.shortlist_replicates
        )
        candidate = ranked(short)[0]
        confirmed = evaluate("confirm", 0, np.array([candidate.unit]), budget.confirm_replicates)[0]
    finally:
        close()

    from causaldyn_bench.certificate_worlds import resolve

    every = list(progress.points.values())
    # the search ranks by excess over the stated level; the tolerance, one number per certificate,
    # moves no rank, only the confirmation's null
    null = confirmed.level + resolve(key).tolerance()
    best = ranked(searched)[0]
    return SweepResult(
        certificate=key,
        sweep=sweep.name,
        level=confirmed.level,
        evaluations=sum(p.replicates for p in every),
        worlds=len(every),
        best_searched={
            "world": best.world,
            "violations": best.violations,
            "issued": best.issued,
            "stage": best.stage,
            "generation": best.generation,
            "index": best.index,
        },
        candidate={
            "world": candidate.world,
            "unit": list(candidate.unit),
            "violations": candidate.violations,
            "issued": candidate.issued,
            "index": candidate.index,
        },
        confirmation={
            "seeds": replicate_seeds(
                certificate_index, sweep_index, "confirm", 0, 0, confirmed.replicates
            )[0][:-1],
            "replicates": confirmed.replicates,
            "violations": confirmed.violations,
            "issued": confirmed.issued,
            "rate": confirmed.violations / confirmed.issued if confirmed.issued else None,
            "interval": clopper_pearson(confirmed.violations, confirmed.issued)
            if confirmed.issued
            else None,
            "null": null,
            "p_value": binomial_p(confirmed.violations, confirmed.issued, null),
            "p_value_nominal": binomial_p(confirmed.violations, confirmed.issued, confirmed.level),
        },
        seconds=sum(p.seconds for p in every),
    )


# ── the frozen design ─────────────────────────────────────────────────────────


def design_record() -> dict[str, Any]:
    """Everything the search reads before it starts: per certificate its claim, level, premises,
    box, sweeps and budgets, and the confirmation rule. ``run`` checks the committed design file
    against this, so that neither can move without the other."""
    from causaldyn_bench.certificate_worlds import SPECS

    return {
        "task": "BN5: search for inputs that break a certificate",
        "seed": SEED,
        "seed_layout": "replicate r of point i, generation g, stage s (random 0, ce 1, "
        "shortlist 2, confirm 3), sweep w, certificate c draws from numpy "
        "default_rng([seed, c, w, s, g, i, r])",
        "confirmation": {
            "test": "exact one-sided binomial: H0 the violation rate is at most the stated level "
            "plus the certificate's tolerance (`tested_level`); the test against the stated level "
            "alone is reported beside it as a secondary line and confirms nothing",
            "alpha": ALPHA,
            "multiplicity": "Holm's step down over the certificates' inside-the-box candidates; "
            "outside sweeps are reported as silent-failure rates and enter no family",
            "unconfirmed": "a candidate that fails the test is reported as unconfirmed",
            "none_found": "a sweep with no confirmed break prints 'none found in N evaluations', "
            "which is not a proof",
        },
        "schedule": "random search over the box's unit cube; then cross-entropy generations, a "
        "Gaussian on the unit cube clipped to it, fitted to the previous generation's elite (the "
        "random stage's first), its mean and spread moved toward the elite's by `step` and the "
        "spread floored at `spread_floor`; a short list of the distinct best searched worlds on "
        "fresh replicates; its best world confirmed on fresh seeds",
        "budget_cap_core_hours_per_certificate": 164,
        "certificates": [spec.record() for spec in SPECS],
    }


def design_text(record: Mapping[str, Any]) -> str:
    return json.dumps(record, indent=1, sort_keys=True) + "\n"


def check_frozen(path: Path) -> str:
    """The committed design's SHA-256, after checking it is the one this code runs."""
    committed = path.read_text()
    if committed != design_text(design_record()):
        raise SystemExit(
            f"{path} is not the design this code runs; the design is frozen before the search. "
            "Regenerate it with `design` only before any search has been read."
        )
    return hashlib.sha256(committed.encode()).hexdigest()


# ── reading the results ───────────────────────────────────────────────────────


def summarise(results: Sequence[SweepResult]) -> dict[str, Any]:
    """Holm over the inside sweeps' confirmations, and every sweep's verdict."""
    inside = {r.certificate: r.confirmation["p_value"] for r in results if r.sweep == "inside"}
    rejected = holm(inside)
    rows = []
    for r in results:
        confirmed = (
            rejected[r.certificate] if r.sweep == "inside" else r.confirmation["p_value"] <= ALPHA
        )
        rows.append({**asdict(r), "confirmed": confirmed})
    return {"holm": rejected, "sweeps": rows}


def _verdict(row: Mapping[str, Any]) -> str:
    c = row["confirmation"]
    nominal = (
        f"; against the stated {row['level']:g} alone p = {c['p_value_nominal']:.3g}"
        if c["null"] != row["level"]
        else ""
    )
    if row["confirmed"]:
        low, high = c["interval"]
        return (
            f"**confirmed**: {c['violations']} of {c['issued']} = {c['rate']:.4f} "
            f"[{low:.4f}, {high:.4f}], p = {c['p_value']:.3g} against {c['null']:g}{nominal}"
        )
    if c["issued"]:
        return (
            f"none found in {row['evaluations']} evaluations (candidate unconfirmed: "
            f"{c['violations']} of {c['issued']}, p = {c['p_value']:.3g} against "
            f"{c['null']:g}{nominal})"
        )
    return f"none found in {row['evaluations']} evaluations (the candidate made no claim)"


def markdown(summary: Mapping[str, Any], design_sha: str) -> str:
    lines = [
        "# Certificates under adversarial search (BN5)",
        "",
        f"Design `{DESIGN_PATH}`, SHA-256 `{design_sha}`, frozen before the search. "
        f"causal-hybrid-control {importlib.metadata.version('causal-hybrid-control')}. "
        f"Confirmation: exact one-sided binomial at {ALPHA}, Holm over the certificates inside "
        "their premises. A sweep outside the box relaxes one premise; a break there is a scope "
        'limit, its rate a silent-failure rate. "None found" is not a proof.',
        "",
        "| certificate | sweep | level | worlds | evaluations | verdict | world |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in summary["sweeps"]:
        world = json.dumps(row["candidate"]["world"], sort_keys=True)
        lines.append(
            f"| {row['certificate']} | {row['sweep']} | {row['level']:g} | {row['worlds']} | "
            f"{row['evaluations']} | {_verdict(row)} | `{world}` |"
        )
    lines += [
        "",
        "Each world re-runs from the confirmation's seed prefix in the JSON. Wall-clock is "
        "recorded there and quoted nowhere: it was not measured on a quiet machine.",
    ]
    return "\n".join(lines) + "\n"


def _result_path(out: Path, key: str, sweep: str) -> Path:
    return out / "progress" / key / f"{sweep}.json"


def main(argv: Sequence[str] | None = None) -> None:
    from causaldyn_bench.certificate_worlds import SPECS

    names = [spec.key for spec in SPECS]
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("design", help="write the design file; only before any search is read")
    run_p = sub.add_parser("run", help="run (or resume) the search of one certificate")
    run_p.add_argument("certificate", choices=names)
    run_p.add_argument("--sweeps", nargs="+", default=None, help="default: every sweep")
    run_p.add_argument("--workers", type=int, default=1)
    run_p.add_argument("--out", type=Path, default=Path("outputs/certificates_adversarial"))
    report_p = sub.add_parser("report", help="Holm over the certificates, the results files")
    report_p.add_argument("--out", type=Path, default=Path("outputs/certificates_adversarial"))
    report_p.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args(argv)

    if args.command == "design":
        DESIGN_PATH.parent.mkdir(parents=True, exist_ok=True)
        DESIGN_PATH.write_text(design_text(design_record()))
        print(f"written {DESIGN_PATH}")
        return
    design_sha = check_frozen(DESIGN_PATH)
    if args.command == "run":
        import jax.numpy as jnp

        if jnp.zeros(()).dtype != jnp.float64:
            sys.exit("the search runs at 64-bit, as Tracks O and P: set JAX_ENABLE_X64=1")
        c = names.index(args.certificate)
        spec = SPECS[c]
        chosen = args.sweeps or [s.name for s in spec.sweeps]
        for w, sweep in enumerate(spec.sweeps):
            if sweep.name not in chosen:
                continue
            progress = Progress(args.out / "progress" / spec.key / f"{sweep.name}.jsonl")
            result = search(
                c,
                w,
                spec.key,
                sweep,
                progress,
                args.workers,
                log=lambda line: print(line, flush=True),
            )
            path = _result_path(args.out, spec.key, sweep.name)
            path.write_text(json.dumps({**asdict(result), "design_sha256": design_sha}) + "\n")
            print(json.dumps(result.confirmation), flush=True)
        return
    results = []
    for spec in SPECS:
        for sweep in spec.sweeps:
            path = _result_path(args.out, spec.key, sweep.name)
            if not path.exists():
                sys.exit(f"{path} is missing: run `{spec.key}` to the end first")
            record = json.loads(path.read_text())
            if record.pop("design_sha256") != design_sha:
                sys.exit(f"{path} was run under another design")
            results.append(SweepResult(**record))
    summary = summarise(results)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / f"{NAME}.json").write_text(
        json.dumps({"design_sha256": design_sha, **summary}, indent=1) + "\n"
    )
    (args.results / f"{NAME}.md").write_text(markdown(summary, design_sha))
    print(markdown(summary, design_sha))


if __name__ == "__main__":
    main()
