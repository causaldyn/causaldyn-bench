"""Run all tracks and render a per-track leaderboard (each track sorted on its own axis), each
track headed by the pre-registration its numbers were read under, or by the statement that there
was none, and by the label of the oracle it is scored against (:mod:`causaldyn_bench.oracles`).

The committed snapshot is the frozen board: every seeded track run at each seed of
``results/leaderboard_seeds.json``, one process per seed, then read as that file fixes it -- the
mean over seeds, a percentile interval from paired bootstrap resamples of seeds, and each arm's
paired difference from the track's baseline. Track L keeps its own seeds; a track with one
deterministic instance, and Track E, whose latencies are timed only on a quiet machine, print as a
single instance. ::

    python -m causaldyn_bench.leaderboard seed S    # one seed into results/leaderboard_runs/
    python -m causaldyn_bench.leaderboard once      # Track L and the single instances
    python -m causaldyn_bench.leaderboard render    # results/leaderboard.{md,json}

Where a row's oracle was replaced after its seeds ran, ``rescore S`` (or ``rescore once``) scores
the rows of :data:`RESCORED` again under the new oracle in that seed's file and keeps the rows they
replace beside them, which the board prints as the previous oracle's values for one release. ::

    python -m causaldyn_bench.leaderboard rescore S
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from chc.causal import ConfoundedLinearSystem
from chc.research.benchmark import PricingTask

from causaldyn_bench.adaptive_cv import AdaptiveCVTask, track_adaptive_cv
from causaldyn_bench.allocation import allocation_regrets, allocation_rows, track_allocation
from causaldyn_bench.dcbo_track import leaderboard_notes as dcbo_notes
from causaldyn_bench.dcbo_track import paired_intervals, track_dcbo, track_dcbo_by_seed
from causaldyn_bench.delay_identification import track_delay_identification
from causaldyn_bench.dynamic_effect import track_dynamic_effect
from causaldyn_bench.fold_design import track_fold_design
from causaldyn_bench.interference import (
    ZoneIncentiveGame,
    multistart_allocation,
    track_interference,
)
from causaldyn_bench.marketplace import TRACK as MARKETPLACE_TRACK
from causaldyn_bench.marketplace import leaderboard_note as marketplace_note
from causaldyn_bench.marketplace import track_marketplace
from causaldyn_bench.oracles import check_regret, oracle_line, oracle_of
from causaldyn_bench.pricing_oracle import expected_cost, optimal_cost, rule_policy
from causaldyn_bench.scorecard.preregistration import Stamp, digest
from causaldyn_bench.sensitivity import track_sensitivity
from causaldyn_bench.shooting import track_planner
from causaldyn_bench.structure import track_structure
from causaldyn_bench.tracks import (
    TrackResult,
    fit_dynamics_models,
    pricing_rows,
    track_a_onestep,
    track_b_rollout,
    track_c_effect,
    track_d_control,
    track_e_systems,
)

Backend = Literal["pandas", "polars"]

EXPLORATORY = "not pre-registered (exploratory)"
SINGLE = "single instance, no interval"
DESIGN = "results/leaderboard_seeds.json"
PREVIOUS = "results/leaderboard_seed0.json"
RUNS = "results/leaderboard_runs"
FOLD_DRAWS = 120  # Track N's draws per seed; seed s reads draws 120 s to 120 s + 119
# A float32 regret is the difference of two values rounded apart: the frozen run read the expected
# planner 1.9e-6 below Track H's exact oracle (two float32 ulps of the market's completions, the
# planner on the oracle's plan) and equilibrium-CHC 4.8e-7 below its own longer ascent (one ulp:
# the ascent picks its best plan by a jitted value, the track scores it eagerly).
FLOAT32_ROUNDING = 1e-5
# The rows scored again when their oracle was replaced, by track and the prefix of the method names
# replaced ("" for every arm): D pricing's optimum, D-interference's and D-adaptive-cv's exact
# optima, and Track M's best schedule, which turned its lift into a regret.
RESCORED: dict[str, str] = {
    "D-control": "pricing/",
    "D-interference": "",
    "M-allocation": "",
    "D-adaptive-cv": "",
}


@dataclass(frozen=True)
class Preregistration:
    """The file that fixed a track's design, sample and reading before its first scored seed was
    drawn, by its path from the repository's root; the commit that froze it; and the signed tag
    whose message is the file's line as ``sha256sum`` prints it, where one was pushed."""

    path: str
    commit: str
    tag: str | None = None

    def stamp(self) -> Stamp:
        """The file's stamp as it stands now, so a page written after the file changed shows the
        new hash.

        Raises:
            FileNotFoundError: the file is not at its path.
        """
        return Stamp(self.path, digest(self.path))


# The seed file, frozen in its own commit and signed in a tag pushed before the first frozen seed
# ran. Every track read from the frozen runs is read under it; Track E's latencies are the previous
# snapshot's, read under nothing, so E stays exploratory.
FROZEN = Preregistration(DESIGN, "d316eab", "leaderboard-seeds-v1")
PREREGISTRATIONS: dict[str, Preregistration] = {
    track: FROZEN
    for track in (
        "A-onestep",
        "B-rollout",
        "C-effect",
        "D-control",
        "D-planner",
        "D-adaptive-cv",
        "D-interference",
        "H-marketplace",
        "I-sensitivity",
        "F-structure",
        "F-payoff",
        "G-effect",
        "G-payoff",
        "K-delay",
        "K-payoff",
        "N-fold-direct",
        "N-fold-spillover",
        "M-allocation",
        "L-dcbo-stat",
        "L-dcbo-ind",
        "L-dcbo-nonstat",
    )
}


def preregistration(track: str) -> dict[str, str | None] | None:
    """The pre-registration ``track``'s numbers were read under, as the JSON snapshot holds it, at
    the file's SHA-256 now; None for a track that was not pre-registered."""
    entry = PREREGISTRATIONS.get(track)
    if entry is None:
        return None
    return {**entry.stamp().as_json(), "commit": entry.commit, "tag": entry.tag}


def preregistration_line(track: str) -> str:
    """The line the markdown snapshot prints under ``track``'s heading: the scored reports' stamp
    line, the commit and the tag, or :data:`EXPLORATORY`."""
    entry = PREREGISTRATIONS.get(track)
    if entry is None:
        return EXPLORATORY
    tag = f"signed tag {entry.tag}" if entry.tag else "no signed tag"
    return f"{entry.stamp().line}, frozen in {entry.commit}, {tag}"


Seeded = Callable[[dict[str, Any], int], list[TrackResult]]

# Every track that draws from a seed, each called on the dynamics models fitted at that seed, in
# the board's order, by the name of the track or tracks it scores.
SEEDED: tuple[tuple[str, Seeded], ...] = (
    ("A", lambda models, seed: track_a_onestep(models)),
    ("B", lambda models, seed: track_b_rollout(models, seed=seed)),
    ("C", lambda models, seed: track_c_effect(seed)),
    ("D", lambda models, seed: track_d_control(seed)),
    ("D-planner", lambda models, seed: track_planner(models, seed=seed)),
    ("D-interference", lambda models, seed: track_interference(seed=seed)),
    ("H", lambda models, seed: track_marketplace(seed)),
    ("I", lambda models, seed: track_sensitivity(seed)),
    ("F", lambda models, seed: track_structure(seed)),
    ("G", lambda models, seed: track_dynamic_effect(seed)),
    ("K", lambda models, seed: track_delay_identification(seed)),
    ("N", lambda models, seed: track_fold_design(seeds=FOLD_DRAWS, start=FOLD_DRAWS * seed)),
    ("M", lambda models, seed: track_allocation(seed)),
)


def _seeded(models: dict[str, Any], seed: int) -> list[TrackResult]:
    """Every track of :data:`SEEDED` at ``seed``, on dynamics models fitted at ``seed``."""
    return [r for _, run in SEEDED for r in run(models, seed)]


def run_seed(seed: int, steps: int = 1500) -> list[TrackResult]:
    """Every seeded track at ``seed``: the frozen board's unit of work."""
    return _seeded(fit_dynamics_models(seed, steps), seed)


def run_once() -> list[tuple[int | None, TrackResult]]:
    """The rows the seed loop leaves out, each with the seed it was drawn at: Track L at each of
    its own seeds, and the adaptive-CV task, which draws nothing, as one instance (``None``)."""
    return [*((None, r) for r in track_adaptive_cv()), *track_dcbo_by_seed()]


def run_all(seed: int = 0, steps: int = 1500) -> list[TrackResult]:
    """Run every track once at ``seed``; dynamics models (A/B/E) are fit once and shared."""
    models = fit_dynamics_models(seed, steps)
    return [
        *_seeded(models, seed),
        *track_adaptive_cv(),
        *track_dcbo(),
        *track_e_systems(models),
    ]


def _rows(results: list[TrackResult]) -> list[dict[str, Any]]:
    """One flat record per result: the tidy shape both frame backends take, and the JSON snapshot
    with its track's pre-registration beside it (:func:`_snapshot`)."""
    return [
        {
            "track": r.track,
            "method": r.method,
            "metric": r.metric,
            "value": r.value,
            "lower_is_better": r.lower_is_better,
        }
        for r in results
    ]


def _snapshot(results: list[TrackResult]) -> list[dict[str, Any]]:
    """The JSON snapshot's records: :func:`_rows`, each with its track's :func:`preregistration`
    and the class of the oracle its row is scored against
    (:func:`~causaldyn_bench.oracles.oracle_of`)."""
    fields = {track: preregistration(track) for track in dict.fromkeys(r.track for r in results)}
    return [
        {
            **row,
            "preregistration": fields[row["track"]],
            "oracle": oracle_of(row["track"], row["method"]),
        }
        for row in _rows(results)
    ]


def _by_track(results: list[TrackResult]) -> list[tuple[str, list[TrackResult]]]:
    """Tracks in first-appearance order, each sorted on the direction its own metric is read in.

    Plain Python rather than a group-by, because the renderers below are the only consumers and a
    frame here would have to commit to one of the two libraries this module supports: polars'
    ``unique`` does not preserve order, so the two would not even agree on how tracks are laid out.
    """
    grouped: dict[str, list[TrackResult]] = {}
    for r in results:
        grouped.setdefault(r.track, []).append(r)
    return [
        (track, sorted(rows, key=lambda r: r.value, reverse=not rows[0].lower_is_better))
        for track, rows in grouped.items()
    ]


def to_frame(results: list[TrackResult], backend: Backend = "pandas") -> Any:
    """Tidy frame of results (one row per method/track), built with ``backend``.

    The import is lazy and by name because both libraries construct the same way from records:
    rendering a leaderboard needs neither installed, and asking for polars does not impose it on
    callers who only wanted markdown.
    """
    if backend not in ("pandas", "polars"):
        msg = f"backend must be 'pandas' or 'polars', got {backend!r}"
        raise ValueError(msg)
    try:
        frames = importlib.import_module(backend)
    except ImportError as exc:
        msg = f"to_frame(backend={backend!r}) needs the {backend} package installed"
        raise ImportError(msg) from exc
    return frames.DataFrame(_rows(results))


def format_leaderboard(results: list[TrackResult]) -> str:
    """Human-readable leaderboard, grouped by track and sorted on each track's own metric."""
    lines: list[str] = []
    for track, rows in _by_track(results):
        direction = "lower" if rows[0].lower_is_better else "higher"
        lines.append(f"\n[{track}]  (metric: {rows[0].metric}, {direction} is better)")
        for i, r in enumerate(rows):
            mark = "  <-- best" if i == 0 else ""
            lines.append(f"  {r.method:<28}{r.value:>12.4f}{mark}")
    return "\n".join(lines)


def _heading(track: str, metric: str, lower_is_better: bool) -> list[str]:
    """A track's section head: its heading, its pre-registration and its oracle's label."""
    direction = "lower" if lower_is_better else "higher"
    return [
        f"## {track}  (metric: {metric}, {direction} is better)",
        "",
        preregistration_line(track),
        "",
        oracle_line(track),
        "",
    ]


def to_markdown(results: list[TrackResult], notes: dict[str, str] | None = None) -> str:
    """Render the leaderboard as grouped markdown tables (a committable results snapshot), each
    headed by its track's :func:`preregistration_line` and its
    :func:`~causaldyn_bench.oracles.oracle_line`, and followed by its track's paragraph in
    ``notes``, if it has one.

    Raises:
        ValueError: a track has no oracle label, or a regret is negative against an oracle that is
            not a reference (:func:`~causaldyn_bench.oracles.check_regret`).
    """
    notes = notes or {}
    for r in results:
        check_regret(r.track, r.method, r.metric, r.value)
    lines = ["# causaldyn-bench leaderboard", ""]
    for track, rows in _by_track(results):
        lines += _heading(track, rows[0].metric, rows[0].lower_is_better)
        lines += ["| rank | method | value |", "|---|---|---|"]
        for i, r in enumerate(rows):
            best = " **(best)**" if i == 0 else ""
            lines.append(f"| {i + 1} | {r.method}{best} | {r.value:.4f} |")
        lines.append("")
        if track in notes:
            lines += [notes[track], ""]
    return "\n".join(lines) + "\n"


def track_notes(out_dir: str = "results", seeds: Sequence[int] = (0,)) -> dict[str, str]:
    """The paragraphs the snapshot prints under a track's table, read off the track's own
    committed runs: Track H's places its markets, ``seeds``, among the runs' markets, and Track
    L's name the precision CHC's row was fitted at beside its report's."""
    notes = dcbo_notes(Path(out_dir))
    note = marketplace_note(Path(out_dir), seeds)
    return notes if note is None else {MARKETPLACE_TRACK: note, **notes}


def save_results(results: list[TrackResult], out_dir: str = "results") -> Path:
    """Write leaderboard.md and leaderboard.json to ``out_dir`` (the committable snapshot)."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "leaderboard.md").write_text(to_markdown(results, track_notes(out_dir)))
    (out / "leaderboard.json").write_text(json.dumps(_snapshot(results), indent=2) + "\n")
    return out


# ── The frozen board ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Design:
    """The frozen seed file: the seeds every seeded track runs at, the seeds Track L brings of its
    own, the tracks printed as one instance, each track's paired baseline, and the reader.

    A track with several baselines compares each arm with the baseline of its task, the part of a
    method's name before ``/``.
    """

    path: str
    seeds: tuple[int, ...]
    seen: tuple[int, ...]
    own_seeds: dict[str, tuple[int, ...]]
    single_instance: tuple[str, ...]
    baselines: dict[str, tuple[str, ...]]
    resamples: int
    level: float
    rng_seed: int

    @classmethod
    def load(cls, path: str = DESIGN) -> Design:
        """Read the seed file at ``path``.

        Raises:
            ValueError: a frozen seed was seen before the freeze, or repeats.
        """
        raw = json.loads(Path(path).read_text())
        reader = raw["reader"]
        design = cls(
            path=path,
            seeds=tuple(raw["seeds"]),
            seen=tuple(raw["seen"]),
            own_seeds={track: tuple(seeds) for track, seeds in raw["own_seeds"].items()},
            single_instance=tuple(raw["single_instance"]),
            baselines={track: tuple(names) for track, names in raw["baselines"].items()},
            resamples=reader["resamples"],
            level=reader["level"],
            rng_seed=reader["rng_seed"],
        )
        if len(set(design.seeds)) != len(design.seeds) or set(design.seeds) & set(design.seen):
            msg = f"{path}: the frozen seeds repeat or include a seen one, {design.seen}"
            raise ValueError(msg)
        return design

    def comparator(self, track: str, method: str) -> str:
        """The baseline ``method`` is differenced against on ``track``.

        Raises:
            ValueError: the track has no baseline, or none for ``method``'s task.
        """
        names = self.baselines.get(track)
        if not names:
            msg = f"{self.path} names no baseline for {track}"
            raise ValueError(msg)
        if len(names) == 1:
            return names[0]
        task = method.split("/", 1)[0]
        for name in names:
            if name.split("/", 1)[0] == task:
                return name
        msg = f"{self.path} names no baseline for {track}'s task {task!r}"
        raise ValueError(msg)

    def expected_seeds(self, track: str) -> tuple[int | None, ...]:
        """The seeds ``track``'s every arm must have been run at."""
        if track in self.single_instance:
            return (None,)
        return self.own_seeds.get(track, self.seeds)


@dataclass(frozen=True)
class Estimate:
    """A mean with its interval, or a single instance's value with none."""

    mean: float
    lo: float | None = None
    hi: float | None = None

    def cell(self) -> str:
        if self.lo is None or self.hi is None:
            return f"{self.mean:.4f}"
        return f"{self.mean:.4f} [{self.lo:.4f}, {self.hi:.4f}]"


@dataclass(frozen=True)
class Scored:
    """One arm of one track read as the seed file fixes it."""

    track: str
    method: str
    metric: str
    lower_is_better: bool
    seeds: tuple[int | None, ...]
    values: tuple[float, ...]
    score: Estimate
    baseline: str
    difference: Estimate  # this arm less the baseline, seed by seed
    in_sample: Estimate | None
    seed0: float | None  # the previous snapshot's value, beside for one release
    superseded: Estimate | None = None  # the same arm under the oracle :data:`RESCORED` replaced


def _record(seed: int | None, r: TrackResult) -> dict[str, Any]:
    return {"seed": seed, **asdict(r)}


def _versions() -> dict[str, Any]:
    return {
        "chc": importlib.metadata.version("causal-hybrid-control"),
        "x64": bool(jnp.zeros(()).dtype == jnp.float64),
    }


def check_baselines(design: Design, records: Sequence[dict[str, Any]]) -> None:
    """Refuse a run whose rows miss a baseline the seed file names, before the next seed costs
    anything.

    Raises:
        ValueError: a track has no baseline in the seed file, or its baseline arm did not run.
    """
    methods: dict[str, set[str]] = {}
    for r in records:
        methods.setdefault(r["track"], set()).add(r["method"])
    for track, names in methods.items():
        for method in names:
            baseline = design.comparator(track, method)
            if baseline not in names:
                msg = f"{track}: baseline {baseline!r} did not run (the trees extra?)"
                raise ValueError(msg)


def write_seed(seed: int, design: Design, runs: Path = Path(RUNS), steps: int = 1500) -> Path:
    """Run :func:`run_seed` and write its rows, versions and wall-clock to ``runs``. The
    wall-clock is recorded, not quoted: no run here is on a quiet machine."""
    start = time.perf_counter()
    records = [_record(seed, r) for r in run_seed(seed, steps)]
    seconds = time.perf_counter() - start
    check_baselines(design, records)
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / f"seed-{seed}.json"
    payload = {"seed": seed, "seconds": seconds, **_versions(), "rows": records}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


def write_once(design: Design, runs: Path = Path(RUNS)) -> Path:
    """Run :func:`run_once` and write its rows to ``runs``."""
    start = time.perf_counter()
    records = [_record(seed, r) for seed, r in run_once()]
    seconds = time.perf_counter() - start
    check_baselines(design, records)
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / "once.json"
    payload = {"seconds": seconds, **_versions(), "rows": records}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


def oracle_rows(seed: int | None) -> tuple[list[TrackResult], dict[str, Any]]:
    """The rows of :data:`RESCORED` at ``seed`` (``None``: the once-run's), scored under their
    oracles now, and what each oracle's check read: the exact optimum and the bench's multi-start
    on D-interference, the programme's optimum, dual bound and linear relaxation on
    D-adaptive-cv, the best schedules' certified gaps on Track M."""
    if seed is None:
        task = AdaptiveCVTask()
        plan = task.exact_plan()
        relaxed, early = task.relaxed_bound()
        check = {"optimum": plan.cost, "bound": plan.bound, "relaxed": relaxed, "early": early}
        return track_adaptive_cv(), {"D-adaptive-cv": check}
    game = ZoneIncentiveGame(seed=seed)
    found, _ = multistart_allocation(game)
    regrets = allocation_regrets(seed)
    rows = [*pricing_rows(seed), *track_interference(seed=seed), *allocation_rows(regrets)]
    checks = {
        "D-interference": {"exact": game.oracle_allocation().value, "multistart": found},
        "M-allocation": {"gaps": {method: gap for method, (_, gap) in regrets.items()}},
    }
    return rows, checks


def _replaced(row: dict[str, Any]) -> bool:
    prefix = RESCORED.get(row["track"])
    return prefix is not None and row["method"].startswith(prefix)


def rescore(seed: int | None, design: Design, runs: Path = Path(RUNS)) -> Path:
    """Score the rows of :data:`RESCORED` again in the run at ``seed`` (``None``: the once-run),
    keeping the rows they replace under ``superseded`` and the oracles' checks under ``rescored``.

    Raises:
        ValueError: the run was rescored before, or ran on another library version or precision,
            or a new row's baseline did not run.
    """
    path = runs / ("once.json" if seed is None else f"seed-{seed}.json")
    payload = json.loads(path.read_text())
    here = _versions()
    if "superseded" in payload or (payload["chc"], payload["x64"]) != (here["chc"], here["x64"]):
        msg = f"{path}: rescored already, or run on another (chc, x64) than this process's"
        raise ValueError(msg)
    start = time.perf_counter()
    rows, checks = oracle_rows(seed)
    new = [_record(seed, r) for r in rows]
    seconds = time.perf_counter() - start
    kept = [row for row in payload["rows"] if not _replaced(row)]
    check_baselines(design, kept + new)
    payload["superseded"] = [row for row in payload["rows"] if _replaced(row)]
    payload["rows"] = kept + new
    payload["rescored"] = {"seconds": seconds, "tracks": sorted(RESCORED), "checks": checks}
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def load_records(
    design: Design, runs: Path = Path(RUNS), previous: Path = Path(PREVIOUS)
) -> list[dict[str, Any]]:
    """Every row the frozen board reads: each frozen seed's run, the once-run, and the previous
    snapshot's rows of the single-instance tracks no run produced (Track E, not re-timed). A
    rescored run's replaced rows come with them, marked ``superseded``.

    Raises:
        FileNotFoundError: a frozen seed or the once-run has no file in ``runs``.
        ValueError: the runs disagree on the library's version or precision.
    """
    paths = [runs / f"seed-{seed}.json" for seed in design.seeds] + [runs / "once.json"]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        msg = f"no run at {', '.join(missing)}"
        raise FileNotFoundError(msg)
    payloads = [json.loads(path.read_text()) for path in paths]
    versions = {(p["chc"], p["x64"]) for p in payloads}
    here = _versions()
    if versions != {(here["chc"], here["x64"])}:
        msg = f"the runs' (chc, x64) {sorted(versions)} are not this process's: the notes name it"
        raise ValueError(msg)
    records = [row for p in payloads for row in p["rows"]]
    records += [{**row, "superseded": True} for p in payloads for row in p.get("superseded", [])]
    ran = {r["track"] for r in records}
    carried = [
        {
            "seed": None,
            "track": row["track"],
            "method": row["method"],
            "metric": row["metric"],
            "value": row["value"],
            "lower_is_better": row["lower_is_better"],
            "in_sample": None,
        }
        for row in json.loads(previous.read_text())
        if row["track"] in design.single_instance and row["track"] not in ran
    ]
    return records + carried


def summarise(
    records: Sequence[dict[str, Any]],
    design: Design,
    previous: Path = Path(PREVIOUS),
    *,
    x64: bool,
) -> list[Scored]:
    """Each arm's mean over its track's seeds, its interval and its paired difference from the
    track's baseline, all under one resample of seeds per track, as ``design`` reads them.
    ``x64`` is the precision the runs scored in, as their files record it, not this process's.

    A superseded row is read beside its arm, under the same resample, and is not checked: its
    oracle is the one replaced. The seed-0 snapshot's value is printed only where its metric is
    the arm's now.

    Raises:
        ValueError: an arm was not run at exactly its track's seeds, a seed repeats, a baseline
            did not run (:func:`check_baselines`), a superseded arm has no arm now or other
            seeds, or a regret is negative, past float32's :data:`FLOAT32_ROUNDING` in a float32
            run, against an oracle that bounds the sample
            (:func:`~causaldyn_bench.oracles.check_regret`).
    """
    old = {
        (r["track"], r["method"]): (r["value"], r["metric"])
        for r in json.loads(previous.read_text())
    }
    arms: dict[tuple[str, str], list[dict[str, Any]]] = {}
    superseded: dict[tuple[str, str], list[dict[str, Any]]] = {}
    rounding = 0.0 if x64 else FLOAT32_ROUNDING
    for r in records:
        if r.get("superseded"):
            superseded.setdefault((r["track"], r["method"]), []).append(r)
            continue
        check_regret(r["track"], r["method"], r["metric"], r["value"], rounding)
        arms.setdefault((r["track"], r["method"]), []).append(r)
    orphans = sorted(set(superseded) - set(arms))
    if orphans:
        msg = f"superseded arms with no arm now: {orphans}"
        raise ValueError(msg)
    check_baselines(design, [r for rs in arms.values() for r in rs])
    out: list[Scored] = []
    tracks = dict.fromkeys(track for track, _ in arms)
    for track in tracks:
        expected = design.expected_seeds(track)
        rows = {method: rs for (t, method), rs in arms.items() if t == track}
        values: dict[str, np.ndarray] = {}
        in_sample: dict[str, np.ndarray] = {}
        before: dict[str, np.ndarray] = {}
        for method, rs in rows.items():
            by_seed = {r["seed"]: r for r in rs}
            values[method] = _at_seeds(track, method, rs, expected)
            if by_seed[expected[0]].get("in_sample") is not None:
                in_sample[method] = np.array([by_seed[seed]["in_sample"] for seed in expected])
            if (track, method) in superseded:
                before[method] = _at_seeds(track, method, superseded[track, method], expected)
        base = {method: design.comparator(track, method) for method in rows}
        series = {
            **{("score", m): v for m, v in values.items()},
            **{("difference", m): v - values[base[m]] for m, v in values.items()},
            **{("in_sample", m): v for m, v in in_sample.items()},
            **{("superseded", m): v for m, v in before.items()},
        }
        estimates = _estimates(series, design, single=expected == (None,))
        for method, rs in rows.items():
            first = rs[0]
            seed0, seed0_metric = old.get((track, method), (None, None))
            out.append(
                Scored(
                    track=track,
                    method=method,
                    metric=first["metric"],
                    lower_is_better=first["lower_is_better"],
                    seeds=expected,
                    values=tuple(float(v) for v in values[method]),
                    score=estimates["score", method],
                    baseline=base[method],
                    difference=estimates["difference", method],
                    in_sample=estimates.get(("in_sample", method)),
                    seed0=seed0 if seed0_metric == first["metric"] else None,
                    superseded=estimates.get(("superseded", method)),
                )
            )
    return out


def _at_seeds(
    track: str, method: str, rows: Sequence[dict[str, Any]], expected: tuple[int | None, ...]
) -> np.ndarray:
    """``rows``' values in the order of ``expected``.

    Raises:
        ValueError: the rows are not one at each of ``expected``.
    """
    by_seed = {r["seed"]: r for r in rows}
    if len(by_seed) != len(rows) or set(by_seed) != set(expected):
        msg = f"{track}/{method} ran at seeds {[r['seed'] for r in rows]}, not {expected}"
        raise ValueError(msg)
    return np.array([by_seed[seed]["value"] for seed in expected])


def _estimates(
    series: dict[tuple[str, str], np.ndarray], design: Design, *, single: bool
) -> dict[tuple[str, str], Estimate]:
    """Every series' mean and, past one instance, its percentile interval, all under one paired
    resample of seeds (:func:`~causaldyn_bench.dcbo_track.paired_intervals`, Track L's reader).

    Raises:
        ValueError: the seed file's reader is not the one Track L's report uses.
    """
    if single:
        return {key: Estimate(float(v[0])) for key, v in series.items()}
    if design.level != 0.95:
        msg = f"{design.path}: the reader's interval is 95%, as Track L's, not {design.level}"
        raise ValueError(msg)
    named = {f"{kind}:{method}": v for (kind, method), v in series.items()}
    intervals = paired_intervals(named, n_boot=design.resamples, seed=design.rng_seed)
    out: dict[tuple[str, str], Estimate] = {}
    for kind, method in series:
        interval = intervals[f"{kind}:{method}"]
        out[kind, method] = Estimate(interval.mean, interval.lo, interval.hi)
    return out


def _span(seeds: Sequence[int | None]) -> str:
    if tuple(seeds) == (None,):
        return SINGLE
    ints = [seed for seed in seeds if seed is not None]
    if ints == list(range(min(ints), max(ints) + 1)):
        return f"seeds {min(ints)}..{max(ints)} ({len(ints)})"
    return f"seeds {', '.join(map(str, ints))} ({len(ints)})"


def _ranked(rows: list[Scored]) -> list[Scored]:
    return sorted(rows, key=lambda r: r.score.mean, reverse=not rows[0].lower_is_better)


def _by_scored_track(scored: Sequence[Scored]) -> dict[str, list[Scored]]:
    tracks: dict[str, list[Scored]] = {}
    for r in scored:
        tracks.setdefault(r.track, []).append(r)
    return tracks


def _tagged(design: Design) -> str:
    """Where the seed file was signed, when it is :data:`FROZEN`'s."""
    if design.path != FROZEN.path:
        return ", no signed tag"
    return f", committed in {FROZEN.commit} and signed in tag `{FROZEN.tag}`"


def frozen_markdown(
    scored: Sequence[Scored], design: Design, notes: dict[str, str] | None = None
) -> str:
    """The frozen board as markdown: per track its section head (:func:`_heading`), its seeds
    and baseline, and per arm the mean with its interval, the paired difference from the
    baseline, Track A's in-sample score, and the previous snapshot's seed-0 value."""
    notes = notes or {}
    lines = [
        "# causaldyn-bench leaderboard",
        "",
        f"Frozen {_span(design.seeds)} in `{design.path}` (SHA-256 `{digest(design.path)}`"
        f"{_tagged(design)}), fixed before the first was run and leaving out what was seen "
        "before: seed "
        f"{', '.join(map(str, design.seen))}. Each arm of a seeded track reads its mean over the "
        "seeds with a "
        f"{design.level:.0%} percentile interval from {design.resamples} paired bootstrap "
        "resamples of seeds, one resample shared by every arm, difference and in-sample score "
        "of the track, and its paired difference from the track's baseline: the arm less the "
        "baseline, seed by seed. Track L brings its own seeds. "
        f'"{SINGLE}" marks a track with one deterministic instance, or Track E, whose latencies '
        "are the previous snapshot's, not re-timed: a timing needs a quiet machine. The last "
        f"column is the previous snapshot, one run at seed 0 (`{PREVIOUS}`), beside for one "
        "release; Track A's is in-sample, the score the held-out one replaced. Where a track's "
        'oracle was replaced after its seeds ran, "previous oracle" holds the same arms at the '
        "same seeds scored against the oracle it replaced, read under the same resample, for one "
        "release; the seed-0 column is left empty where the metric changed.",
        "",
    ]
    for track, rows in _by_scored_track(scored).items():
        single = rows[0].seeds == (None,)
        own = " (the track's own)" if track in design.own_seeds else ""
        baselines = ", ".join(dict.fromkeys(r.baseline for r in rows))
        lines += _heading(track, rows[0].metric, rows[0].lower_is_better)
        lines += [f"{_span(rows[0].seeds)}{own}; baseline {baselines}", ""]
        score = "value" if single else "mean [95%]"
        heads = ["rank", "method", score, "minus baseline" + ("" if single else " [95%]")]
        in_sample = any(r.in_sample is not None for r in rows)
        replaced = any(r.superseded is not None for r in rows)
        heads += [f"in-sample {score}"] * in_sample
        heads += [f"previous oracle{'' if single else ' [95%]'}"] * replaced
        heads += ["seed 0, previous snapshot"]
        lines += ["| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
        for i, r in enumerate(_ranked(rows)):
            cells = [
                str(i + 1),
                r.method + (" **(best)**" if i == 0 else ""),
                r.score.cell(),
                "baseline" if r.method == r.baseline else r.difference.cell(),
            ]
            if in_sample:
                cells.append("" if r.in_sample is None else r.in_sample.cell())
            if replaced:
                cells.append("" if r.superseded is None else r.superseded.cell())
            cells.append("" if r.seed0 is None else f"{r.seed0:.4f}")
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        if track in notes:
            lines += [notes[track], ""]
    return "\n".join(lines) + "\n"


def _estimate_json(estimate: Estimate | None) -> dict[str, float | None] | None:
    return None if estimate is None else asdict(estimate)


def frozen_snapshot(scored: Sequence[Scored]) -> list[dict[str, Any]]:
    """The frozen board's JSON records: the single run's fields, ``value`` the mean, with the
    seeds, each seed's value, the interval, the baseline and the difference from it, Track A's
    in-sample score and the previous snapshot's seed-0 value beside."""
    fields = {track: preregistration(track) for track in dict.fromkeys(r.track for r in scored)}
    return [
        {
            "track": r.track,
            "method": r.method,
            "metric": r.metric,
            "value": r.score.mean,
            "lower_is_better": r.lower_is_better,
            "preregistration": fields[r.track],
            "oracle": oracle_of(r.track, r.method),
            "seeds": list(r.seeds),
            "values": list(r.values),
            "interval": None if r.score.lo is None else [r.score.lo, r.score.hi],
            "baseline": r.baseline,
            "difference": _estimate_json(r.difference),
            "in_sample": _estimate_json(r.in_sample),
            "seed0": r.seed0,
            "previous_oracle": _estimate_json(r.superseded),
        }
        for r in scored
    ]


def rank_flips(scored: Sequence[Scored]) -> list[str]:
    """Each track whose order of arms by mean is not its order at seed 0 in the previous
    snapshot, as ``track: seed-0 order -> mean order``. The README states each (R18)."""
    flips = []
    for track, rows in _by_scored_track(scored).items():
        if any(r.seed0 is None for r in rows):
            continue
        now = [r.method for r in _ranked(rows)]
        lower = rows[0].lower_is_better
        before = [r.method for r in sorted(rows, key=lambda r: r.seed0 or 0.0, reverse=not lower)]
        if now != before:
            flips.append(f"{track}: {' > '.join(before)} -> {' > '.join(now)}")
    return flips


def oracle_notes(design: Design, runs: Path = Path(RUNS)) -> dict[str, str]:
    """The paragraphs under the tracks whose oracle :func:`rescore` replaced, read off the checks
    the rescored runs hold; none where no run was rescored."""
    paths = [runs / f"seed-{seed}.json" for seed in design.seeds] + [runs / "once.json"]
    checks: dict[str, list[dict[str, Any]]] = {}
    for path in paths:
        if path.exists():
            for track, check in (
                json.loads(path.read_text()).get("rescored", {}).get("checks", {}).items()
            ):
                checks.setdefault(track, []).append(check)
    if not checks:
        return {}
    task = PricingTask()
    system = ConfoundedLinearSystem(kappa=task.kappa)
    best = optimal_cost(task, system)
    rule = expected_cost(task, system, rule_policy(system, task.x_target, system.b_true)) - best
    notes = {
        "D-control": (
            "Pricing is scored against its optimum: the least expected cost any controller that "
            f"sees the state reaches, {best:.6f}, the LQR policy's Riccati value "
            "(`causaldyn_bench.pricing_oracle`; `scripts/pricing_lqr.mac` checks it in exact "
            "rationals). Each controller's regret is its expected cost over noise paths less "
            "that, so it cannot fall below 0 and only the log's draw moves it. `pricing/oracle` "
            "is the LQR policy; `pricing/true-effect-rule` is the controllers' one-step rule at "
            f"the true effect, the task's own oracle before, {rule:.6f} above the optimum because "
            "it ignores the control weight. The previous oracle column scores the same arms on "
            "one noise path against that rule."
        ),
    }
    if "D-interference" in checks:
        rows = checks["D-interference"]
        short = [c["exact"] - c["multistart"] for c in rows]
        reached = sum(gap <= 1e-6 for gap in short)
        notes["D-interference"] = (
            "The oracle is the exact optimum (`chc.games.exact_congestion_allocation`, "
            "`ZoneIncentiveGame.oracle_allocation`), read through the same equilibrium solve as "
            "every arm. The bench's own float64 multi-start (`multistart_allocation`, "
            f"{len(rows)} seeds) reaches it to 1e-6 at {reached}, falls short by at most "
            f"{max(short):.1e} at the others and passes it at none by more than "
            f"{max(0.0, -min(short)):.1e}. The previous oracle column is the same ascent run "
            "three times as long."
        )
    if "D-adaptive-cv" in checks:
        (cv,) = checks["D-adaptive-cv"]
        notes["D-adaptive-cv"] = (
            "The oracle is the exact optimum of the mixed-integer programme that states the "
            f"queue (`AdaptiveCVTask.exact_plan`, HiGHS): {cv['optimum']:.4f}, dual bound "
            f"{cv['bound']:.4f}. The linear relaxation, the rule that a frame drops only from a "
            f"full queue taken out, bounds the optimum at {cv['relaxed']:.4f} and drops "
            f"{cv['early']:.2f} frames early to get there, so the certified gap is "
            f"{cv['optimum'] - cv['relaxed']:.4f}: an early drop does not pay here. The previous "
            "oracle column is the same MPC run for three times the steps."
        )
    if "M-allocation" in checks:
        gaps = [gap for c in checks["M-allocation"] for gap in c["gaps"].values()]
        notes["M-allocation"] = (
            "The regret is the best schedule's summed sales at the arm's own total spend less "
            "the arm's (`causaldyn_bench.allocation.best_schedule`): the audited sales are "
            "concave in the schedule, and each best schedule's Frank-Wolfe gap certifies it, at "
            f"most {max(gaps):.1e} over {len(gaps)} schedules. The previous oracle column is the "
            "lift over doing nothing the track printed before it had one, higher better. "
            "Naive-MMM's under-investment is in that lift and not in its regret, which prices "
            "its allocation only."
        )
    return notes


def save_frozen(
    scored: Sequence[Scored],
    design: Design,
    out_dir: str = "results",
    runs: Path | None = None,
) -> Path:
    """Write the frozen board's leaderboard.md and leaderboard.json to ``out_dir``, with the notes
    of the runs in ``runs`` (``out_dir``'s ``leaderboard_runs`` by default)."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    notes = track_notes(out_dir, design.seeds)
    for track, note in oracle_notes(design, runs or out / "leaderboard_runs").items():
        notes[track] = f"{notes[track]}\n\n{note}" if track in notes else note
    (out / "leaderboard.md").write_text(frozen_markdown(scored, design, notes))
    (out / "leaderboard.json").write_text(json.dumps(frozen_snapshot(scored), indent=2) + "\n")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="The frozen-seed leaderboard.")
    parser.add_argument("--design", default=DESIGN, help="the frozen seed file")
    parser.add_argument("--runs", type=Path, default=Path(RUNS), help="one file per run")
    commands = parser.add_subparsers(dest="command", required=True)
    seed = commands.add_parser("seed", help="run every seeded track at one seed")
    seed.add_argument("seed", type=int)
    commands.add_parser("once", help="run Track L and the single instances")
    again = commands.add_parser("rescore", help="score a run's replaced-oracle rows again")
    again.add_argument("seed", help="a frozen seed, or 'once'")
    render = commands.add_parser("render", help="read the runs into leaderboard.{md,json}")
    render.add_argument("--previous", type=Path, default=Path(PREVIOUS))
    render.add_argument("--out", default="results")
    args = parser.parse_args(argv)

    design = Design.load(args.design)
    if args.command == "seed":
        print(write_seed(args.seed, design, args.runs))
    elif args.command == "once":
        print(write_once(design, args.runs))
    elif args.command == "rescore":
        print(rescore(None if args.seed == "once" else int(args.seed), design, args.runs))
    else:
        records = load_records(design, args.runs, args.previous)
        scored = summarise(records, design, args.previous, x64=_versions()["x64"])
        print(save_frozen(scored, design, args.out, args.runs))
        for flip in rank_flips(scored):
            print(f"rank flip since seed 0 -- {flip}")


if __name__ == "__main__":
    main()
