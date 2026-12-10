"""Track R's runs for a set of worlds: the logger's days, the arms' plans from them, the arms'
days on the scored days, and the score.

    uv run python -m causaldyn_bench.track_r.campaign ROOT --fleetpy CLONE --worlds 900-907 \\
        [--parallel 4] [--wrap PREFIX] [--logging-days 16] [--scored-days 16]

**The design.** 80 vehicles, the riders' log-spread 0.4, the logger's dither 0.1. A world's logging
days are the case study's 5 % samples 1 and 2 of its eight dates, day indices 0 to 15; its scored
days are samples 3 and 4 of the same dates, day indices 16 to 31, with riders of their own:
``day.py`` draws a day's riders from its world and its index. World 0 is the development world, of
stage A's days and the arms' dry run; worlds 900 to 907 are the pilot's; a scored run draws its
worlds from 1000 to 2999, so it never reads a pilot world. ``--scored-samples 3`` keeps only
sample 3 of each date, the day indices 16, 18, ..., 30: the pilot's days at those indices are that
design's pilot.

**Under ROOT**: ``days/w<world>_d<day>_<arm>/``, one simulated day each, as ``day.py`` writes
it, the logger's under the arm ``log``; ``plans/w<world>_d<day>/``, each arm's schedule and
``plans.json``, what each arm plays and why; ``logs/``, each day's output; ``score.json`` and
``score.md``.

**The order.** Every logging day of the run, then every scored day's plans, then every arm's day,
then the score: no arm's day runs before every arm has planned it, so the frozen arms' plans are
made before the CHC arm's day is seen. A fitted arm that raises plays the status quo, and the
record keeps the error, as the scorecard counts a failed fit.

**No interim look.** ``--no-score`` writes and prints no score, so a scored run split over several
calls is read once, after its last world, by :mod:`causaldyn_bench.track_r.verdicts`.

**Resumable.** A day whose ``meta.json`` exists is not run again, nor is a scored day whose
``plans.json`` exists planned again. Each FleetPy day is a process of its own, prefixed by
``--wrap`` (a memory scope, for one), at most ``--parallel`` at once. A day that fails stops the run
before its next phase.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shlex
import subprocess
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import chc
import numpy as np

from causaldyn_bench.track_r import arms, chc_arm
from causaldyn_bench.track_r.panel import read_day
from causaldyn_bench.track_r.score import markdown, read_days, read_statuses, summarise

REPO = Path(__file__).resolve().parents[3]
DAY = REPO / "scripts" / "fleetpy" / "day.py"
ENVIRONMENT = REPO / "scripts" / "fleetpy.txt"
VEHICLES = 80
SD = 0.4
DITHER = 0.1
DATES = tuple(f"2018-11-{date}" for date in range(11, 19))
LOGGING_SAMPLES = (1, 2)
SCORED_SAMPLES = (3, 4)
DEVELOPMENT_WORLDS = (0,)
PILOT_WORLDS = tuple(range(900, 908))
SCORED_WORLDS = range(1000, 3000)

Planner = Callable[[arms.Log, str], arms.Plan]
PLANNERS: tuple[tuple[str, Planner], ...] = (
    ("status_quo", lambda log, day_file: arms.status_quo()),
    ("list_fare", lambda log, day_file: arms.list_fare()),
    ("predictive", arms.predictive),
    ("naive_causal", arms.naive_causal),
    ("chc", chc_arm.decide),
    ("reference", lambda log, day_file: arms.reference(log)),
)


@dataclass(frozen=True)
class DayJob:
    """One simulated day: a world, its day index, the arm that sets it (``log`` for the logger), the
    case study's sample and ``day.py``'s policy."""

    world: int
    day: int
    arm: str
    day_file: str
    policy: dict[str, Any]

    @property
    def name(self) -> str:
        """The day's folder, unique in a run: FleetPy names its scenario after it."""
        return f"w{self.world}_d{self.day}_{self.arm}"


def logging_days(world: int, count: int = 16) -> list[DayJob]:
    files = [f"{date}_sample_5_{sample}.csv" for date in DATES for sample in LOGGING_SAMPLES]
    policy = {"kind": "dithered", "scale": DITHER}
    return [DayJob(world, i, "log", name, policy) for i, name in enumerate(files[:count])]


def scored_days(count: int = 16, samples: Sequence[int] = SCORED_SAMPLES) -> list[tuple[int, str]]:
    """The scored days' indices and samples, after every logging day's index: each day keeps the
    index it has among all the scored samples, whichever ``samples`` are kept."""
    first = len(DATES) * len(LOGGING_SAMPLES)
    days = [(date, sample) for date in DATES for sample in SCORED_SAMPLES]
    kept = [
        (first + i, f"{date}_sample_5_{sample}.csv")
        for i, (date, sample) in enumerate(days)
        if sample in samples
    ]
    return kept[:count]


def command(job: DayJob, out: Path, wrap: Sequence[str] = ()) -> list[str]:
    """``day.py`` for ``job`` in FleetPy's environment, prefixed by ``wrap``."""
    return [
        *wrap,
        *("uv", "run", "--no-project", "--python", "3.12", "--with-requirements"),
        str(ENVIRONMENT),
        *("python", "-I", str(DAY)),
        *("--policy", json.dumps(job.policy), "--day-file", job.day_file),
        *("--world", str(job.world), "--day", str(job.day)),
        *("--vehicles", str(VEHICLES), "--sd", str(SD), "--out", str(out)),
    ]


def run_days(
    jobs: Sequence[DayJob],
    root: Path,
    fleetpy: Path,
    wrap: Sequence[str] = (),
    parallel: int = 1,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> list[str]:
    """Run the jobs whose day has no ``meta.json`` yet; the names of those that failed."""
    todo = [job for job in jobs if not (root / "days" / job.name / "meta.json").exists()]
    (root / "logs").mkdir(parents=True, exist_ok=True)
    env = os.environ | {
        "FLEETPY": str(fleetpy),
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }

    def one(job: DayJob) -> int:
        out = root / "days" / job.name
        with (root / "logs" / f"{job.name}.log").open("w") as log:
            done = runner(
                command(job, out, wrap), stdout=log, stderr=subprocess.STDOUT, env=env, cwd=REPO
            )
        return done.returncode

    with ThreadPoolExecutor(max_workers=parallel) as pool:
        codes = list(pool.map(one, todo))
    return [job.name for job, code in zip(todo, codes, strict=True) if code != 0]


def _attempt(arm: str, planner: Planner, log: arms.Log, day_file: str) -> arms.Plan:
    try:
        return planner(log, day_file)
    except ValueError as error:  # a fit the log does not support: counted, as a failed fit
        return arms.Plan(arm, "raised", rule=arms.SURGE, detail={"error": str(error)})


def plan_world(
    root: Path, logging: Sequence[DayJob], scored: Sequence[tuple[int, str]]
) -> list[DayJob]:
    """Every arm's plan for each scored day of the world the logging days ran in; the arms' days."""
    log = arms.Log.from_days([read_day(root / "days" / job.name) for job in logging])
    jobs = []
    for day, day_file in scored:
        folder = root / "plans" / f"w{log.world}_d{day}"
        record_path = folder / "plans.json"
        if not record_path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            record: dict[str, Any] = {
                "world": log.world,
                "day": day,
                "day_file": day_file,
                "logging_days": list(log.day_files),
                "arms": {},
            }
            for arm, planner in PLANNERS:
                plan = _attempt(arm, planner, log, day_file)
                policy = plan.rule
                if plan.schedule is not None:
                    np.save(folder / f"{arm}.npy", plan.schedule)
                    policy = {"kind": "schedule", "path": str(folder / f"{arm}.npy")}
                record["arms"][arm] = {
                    "status": plan.status,
                    "policy": policy,
                    "detail": plan.detail,
                }
            partial = folder / "plans.json.partial"
            partial.write_text(json.dumps(record, indent=1))
            partial.replace(record_path)
        record = json.loads(record_path.read_text())
        if record["logging_days"] != list(log.day_files):
            raise ValueError(f"{record_path} was planned from other logging days: use a new root")
        jobs += [
            DayJob(log.world, day, arm, day_file, entry["policy"])
            for arm, entry in record["arms"].items()
        ]
    return jobs


def commit(path: Path) -> str | None:
    """The commit checked out at ``path``, ``-dirty`` added where its tree has changes; ``None``
    outside a git checkout."""
    done = subprocess.run(
        ["git", "-C", str(path), "describe", "--always", "--dirty", "--abbrev=40", "--exclude=*"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() if done.returncode == 0 else None


def record_compute(root: Path, worlds: Sequence[int], started: str) -> None:
    """Append this run's CPU seconds, its own and its finished days', and the bench's and the
    library's commits to ``compute.jsonl``: a resumed campaign's compute is the sum of its lines."""
    own, days = (
        resource.getrusage(resource.RUSAGE_SELF),
        resource.getrusage(resource.RUSAGE_CHILDREN),
    )
    line = {
        "worlds": list(worlds),
        "started": started,
        "ended": datetime.now(UTC).isoformat(timespec="seconds"),
        "cpu_seconds": own.ru_utime + own.ru_stime + days.ru_utime + days.ru_stime,
        "bench_commit": commit(REPO),
        "chc_commit": commit(Path(chc.__file__).resolve().parents[2]),
    }
    with (root / "compute.jsonl").open("a") as handle:
        handle.write(json.dumps(line) + "\n")


def worlds_of(text: str) -> list[int]:
    """``900-907`` or ``0`` or ``1,2,5``."""
    out: list[int] = []
    for part in text.split(","):
        first, _, last = part.partition("-")
        out += list(range(int(first), int(last or first) + 1))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("root", type=Path, help="the run's folder, made if absent")
    parser.add_argument("--fleetpy", type=Path, required=True, help="the clone fetch.py made")
    parser.add_argument("--worlds", type=worlds_of, required=True, help="900-907, 0 or 1,2,5")
    parser.add_argument("--parallel", type=int, default=1, help="FleetPy days at once")
    parser.add_argument("--wrap", default="", help="a prefix for each FleetPy day's command")
    parser.add_argument("--logging-days", type=int, default=16)
    parser.add_argument("--scored-days", type=int, default=16)
    parser.add_argument(
        "--scored-samples",
        type=lambda text: tuple(int(part) for part in text.split(",")),
        default=SCORED_SAMPLES,
        help="the case study's samples a scored day draws, 3,4 by default",
    )
    parser.add_argument(
        "--no-score",
        action="store_true",
        help="write no score: a scored run is read once, at its end",
    )
    args = parser.parse_args(argv)
    root, wrap = args.root.expanduser().resolve(), shlex.split(args.wrap)
    fleetpy = args.fleetpy.expanduser().resolve()
    logging = {world: logging_days(world, args.logging_days) for world in args.worlds}
    scored = scored_days(args.scored_days, args.scored_samples)

    def run(jobs: list[DayJob], phase: str) -> None:
        failed = run_days(jobs, root, fleetpy, wrap, args.parallel)
        if failed:
            raise SystemExit(f"{phase}: {len(failed)} days failed, logs/ says why: {failed}")
        print(f"{phase}: {len(jobs)} days done", flush=True)

    root.mkdir(parents=True, exist_ok=True)
    started = datetime.now(UTC).isoformat(timespec="seconds")
    try:
        run([job for jobs in logging.values() for job in jobs], "logging days")
        arm_days = [
            job for world in args.worlds for job in plan_world(root, logging[world], scored)
        ]
        print(f"plans: {len(scored)} scored days in each of {len(args.worlds)} worlds", flush=True)
        run(arm_days, "arms' days")
    finally:
        record_compute(root, args.worlds, started)
    if args.no_score:
        return
    summary = summarise(read_days(root / "days"), read_statuses(root / "plans"))
    (root / "score.json").write_text(json.dumps(summary, indent=1))
    (root / "score.md").write_text(markdown(summary))
    print(markdown(summary))


if __name__ == "__main__":
    main()
