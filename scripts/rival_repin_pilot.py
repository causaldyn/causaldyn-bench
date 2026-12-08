"""A pilot of the rivals at new versions: scored worlds planned again by Meridian and PyMC-Marketing
at the versions a pin file beside the scored one names, each paired with the scored record of the
same world at the same rung.

The scored records name Meridian 2.1.0 and PyMC-Marketing 1.3.0 (``scripts/meridian_arm.txt``,
``scripts/pymc_marketing_arm.txt``). A run's ``scores.jsonl`` keeps each rival's scored plan, but
not the export it was fitted to, so the pilot exports each world again from its seed at the bench
commit the run was declared against, and holds two oracles before any new version is read:

* **the same world.** The export's scored world, its budget, its best plan's worth and the
  regret of the status quo and of the equal split, equals the stored row's within
  :data:`~causaldyn_bench.scorecard.reproduce.TOLERANCE` (``export``);
* **the same fit.** The old version, fitted again on a few of the exports, gives back its stored
  score and record within that tolerance, the keys of
  :data:`~causaldyn_bench.scorecard.reproduce.VARIES` aside (``score``, ``oracle.jsonl``).

Every record of one world at one rung, old or new, echoes the digest of the one export it was
fitted to, and :func:`~causaldyn_bench.scorecard.scoring.score_world` refuses a record fitted to
other data, so the two versions are paired on equal export digests.

Steps, each resumable, each a process of its own (``plan`` and ``table`` import no JAX; ``export``
and ``score`` do, and ``fit`` runs each world's fit through ``--wrap``, the command a heavy process
of this machine runs under):

    uv run --frozen python scripts/rival_repin_pilot.py plan --work W --family F \\
        --stored RUN/scores.jsonl --worlds 30 [--oracle 5] [--world-directory DIR]
    uv run --frozen python scripts/rival_repin_pilot.py export --work W
    uv run --frozen python scripts/rival_repin_pilot.py fit --work W --tool meridian \\
        --label 2.2.2 --python ENV/bin/python --scripts BENCH/scripts [--oracle-only] \\
        [--wrap 'flock LOCK systemd-run ... timeout {timeout}']
    uv run --frozen python scripts/rival_repin_pilot.py score --work W --old 2.1.0 1.3.0
    uv run --frozen python scripts/rival_repin_pilot.py table --work W [W ...] \\
        --new meridian 2.2.2 --new pymc-marketing 1.5.0 --trigger results/rival_repin/trigger.json

``table`` reads every work directory's scores and prints, per family, rung and rival, the new
version's regret less the stored one's, per euro, on the worlds where both planned, with its paired
95 % Student interval, the failures on each side, and the trigger of ``--trigger``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
from collections.abc import Iterator, Mapping
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev
from typing import Any

TOOLS = {
    "meridian": ("meridian_arm.py",),
    "pymc-marketing": ("pymc_marketing_arm.py", "--setting", "static"),
}
ONE_THREAD = {  # as causaldyn_bench.scorecard.reproduce.ONE_THREAD, without importing JAX
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PJRT_NPROC": "1",
}
PRECISION = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}  # as every scored run
TIMEOUT = {"meridian": 3600, "pymc-marketing": 2400}
BUILT = ("status quo", "equal split")
NO_RECORD = "no record"
CAP_KILLED = "cap-killed"  # the memory cap killed the fit: its own outcome, never a fit's failure
CAP_READING = "not read at 4 GiB"  # a cell with a cap-killed fit, whose pairs are survivors alone


def _family(number: int, directory: str | None) -> Any:
    from causaldyn_bench.scorecard.collinear import COLLINEAR
    from causaldyn_bench.scorecard.flat import FLAT
    from causaldyn_bench.scorecard.meridian import MERIDIAN
    from causaldyn_bench.scorecard.outside import OUTSIDE
    from causaldyn_bench.scorecard.pymc_marketing import PYMC_MARKETING
    from causaldyn_bench.scorecard.s_curves import S_CURVES
    from causaldyn_bench.scorecard.simmmulator import Simmmulator
    from causaldyn_bench.scorecard.track_m2 import TRACK_M2

    drawn = {
        0: TRACK_M2,
        3: COLLINEAR,
        4: S_CURVES,
        6: OUTSIDE,
        12: MERIDIAN,
        13: PYMC_MARKETING,
        19: FLAT,
    }
    if number == 15:
        if directory is None:
            raise SystemExit("family 15 reads its worlds from files: give --world-directory")
        return Simmmulator(Path(directory))
    if number not in drawn:
        raise SystemExit(f"the pilot covers families {sorted([*drawn, 15])}, not {number}")
    return drawn[number]


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def _append(path: Path, line: Mapping[str, Any]) -> None:
    with path.open("a") as sink:
        sink.write(json.dumps(line, allow_nan=False) + "\n")
        sink.flush()
        os.fsync(sink.fileno())


def _export_path(work: Path, environment: str, k: int, seed: int) -> Path:
    return work / "exports" / environment / f"k{k}" / f"world_{seed}.npz"


def _record_path(work: Path, tool: str, label: str, environment: str, k: int, seed: int) -> Path:
    return work / "records" / tool / label / environment / f"k{k}" / f"world_{seed}.json"


def plan(args: argparse.Namespace) -> None:
    """Each environment's first ``--worlds`` worlds of the stored run, by their place in its seeded
    order, at every rung the run scored, with the stored rows' scores of the world and the rivals;
    the first ``--oracle`` of each environment are re-fitted at the old version too."""
    rows: dict[tuple[str, int, int], dict[str, Any]] = {}
    for path in args.stored:
        for row in _lines(path):
            if row["family"] == args.family:
                rows[(row["environment"], row["seed"], row["k"])] = row
    by_environment: dict[str, dict[int, int]] = {}
    for (environment, seed, _), row in rows.items():
        by_environment.setdefault(environment, {})[seed] = row["index"]
    worlds = []
    for environment, seeds in sorted(by_environment.items()):
        chosen = sorted(seeds, key=seeds.__getitem__)[: args.worlds]
        for place, seed in enumerate(chosen):
            rungs = sorted(k for (e, s, k) in rows if (e, s) == (environment, seed))
            stored = {}
            for k in rungs:
                row = rows[(environment, seed, k)]
                stored[str(k)] = {
                    "world": {
                        "budget": row["budget"],
                        "best": row["best"],
                        **{arm: row["arms"][arm]["regret"] for arm in BUILT},
                    },
                    "rivals": {tool: row["arms"].get(tool) for tool in TOOLS},
                }
            worlds.append(
                {
                    "environment": environment,
                    "seed": seed,
                    "index": seeds[seed],
                    "oracle": place < args.oracle,
                    "stored": stored,
                }
            )
    held = {
        "family": args.family,
        "world_directory": args.world_directory,
        "stored": [str(p) for p in args.stored],
        "worlds": worlds,
    }
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "plan.json").write_text(json.dumps(held, allow_nan=False) + "\n")
    print(f"family {args.family}: {len(worlds)} worlds over {len(by_environment)} environments")


def _plan(work: Path) -> dict[str, Any]:
    return json.loads((work / "plan.json").read_text())


def _jobs(held: Mapping[str, Any]) -> Iterator[tuple[dict[str, Any], int]]:
    for world in held["worlds"]:
        for k in sorted(int(k) for k in world["stored"]):
            yield world, k


def export(args: argparse.Namespace) -> None:
    """Export every world of the plan at every rung, and check that each is the stored world."""
    from causaldyn_bench.scorecard.observe import export as write
    from causaldyn_bench.scorecard.observe import read
    from causaldyn_bench.scorecard.reproduce import differences
    from causaldyn_bench.scorecard.scoring import score_world

    held = _plan(args.work)
    family = _family(held["family"], held["world_directory"])
    log = args.work / "exports.jsonl"
    done = {(e["environment"], e["seed"], e["k"]) for e in _lines(log)}
    for world, k in _jobs(held):
        environment, seed = world["environment"], world["seed"]
        if (environment, seed, k) in done:
            continue
        path = _export_path(args.work, environment, k, seed)
        if not path.exists():
            observation = family.observe(family.world(environment, seed), k)
            write(observation, path.parent)
        archived = read(path)
        scored = score_world(family, environment, seed, k, {}, archived=archived)
        ours = {
            "budget": scored.budget,
            "best": scored.best,
            **{arm: scored.arms[arm].regret for arm in BUILT},
        }
        found = differences(ours, world["stored"][str(k)]["world"])
        line = {
            "environment": environment,
            "seed": seed,
            "k": k,
            "digest": archived.digest(),
            "same world": not found,
            "differences": found,
        }
        _append(log, line)
        print(f"{environment} {seed} k{k} {line['digest']} same world: {not found}", flush=True)


def fit(args: argparse.Namespace) -> None:
    """Fit every world-rung of the plan the label holds no record or failure of, one process a
    world-rung, each through ``--wrap``; a world-rung that ends without a record runs again, up
    to ``--attempts`` in all, and is then written down as a failure."""
    held = _plan(args.work)
    exported = {
        (e["environment"], e["seed"], e["k"]): e for e in _lines(args.work / "exports.jsonl")
    }
    script, *options = TOOLS[args.tool]
    tree = args.scripts.resolve().parent
    timeout = args.timeout or TIMEOUT[args.tool]
    wrap = shlex.split(args.wrap) if args.wrap else []
    environment_vars = os.environ | ONE_THREAD | PRECISION
    pending = [
        (world, k)
        for world, k in _jobs(held)
        if (world["oracle"] or not args.oracle_only)
        and exported.get((world["environment"], world["seed"], k), {}).get("same world", False)
        and not _record_path(
            args.work, args.tool, args.label, world["environment"], k, world["seed"]
        ).exists()
        and not _failed(
            args.work, args.tool, args.label, world["environment"], k, world["seed"]
        ).exists()
    ]
    place: dict[tuple[str, int], int] = {}
    count: dict[str, int] = {}
    for world in held["worlds"]:
        at = count.get(world["environment"], 0)
        place[(world["environment"], world["seed"])] = at
        count[world["environment"]] = at + 1
    # round robin over the environments, so a run cut short leaves them balanced
    pending.sort(
        key=lambda job: (
            place[(job[0]["environment"], job[0]["seed"])],
            job[0]["environment"],
            job[1],
        )
    )
    if args.only is not None:
        pending = pending[: args.only]
    print(f"{args.tool} {args.label}: {len(pending)} world-rungs to fit", flush=True)
    for world, k in pending:
        environment, seed = world["environment"], world["seed"]
        record = _record_path(args.work, args.tool, args.label, environment, k, seed)
        inputs = record.parent / f"inputs-{seed}"
        inputs.mkdir(parents=True, exist_ok=True)
        linked = inputs / f"world_{seed}.npz"
        if not linked.exists():
            os.link(_export_path(args.work, environment, k, seed), linked)
        made = inputs / f"world_{seed}.json"
        command = [
            str(args.python),
            f"scripts/{script}",
            *options,
            *(["--smoke"] if args.smoke else []),
            "--worlds",
            str(inputs),
            "--out",
            str(inputs),
        ]
        log = record.parent / f"world_{seed}.log"
        reasons, kind = [], NO_RECORD
        for attempt in range(1, args.attempts + 1):
            unit = f"rival-pilot-{args.tool}-{args.label}-{environment}-k{k}-{seed}-{attempt}"
            unit = "".join(c if c.isalnum() or c in "-_" else "_" for c in unit)
            wrapped = [part.format(timeout=timeout, unit=unit) for part in wrap]
            argv = [*wrapped, *command]
            with log.open("a") as sink:
                sink.write(f"attempt {attempt} of {args.attempts}: {shlex.join(argv)}\n")
                sink.flush()
                code = subprocess.call(
                    argv, cwd=tree, env=environment_vars, stdout=sink, stderr=subprocess.STDOUT
                )
            if _parses(made):
                made.replace(record)
                break
            made.unlink(missing_ok=True)
            reasons.append(f"attempt {attempt} ended with exit {code} and no record")
            if _cap_killed(code, unit if "{unit}" in (args.wrap or "") else None):
                # the cap kills it again: no second attempt, and never a fit's failure
                kind = CAP_KILLED
                break
        if not record.exists():
            failed = _failed(args.work, args.tool, args.label, environment, k, seed)
            failed.write_text(
                json.dumps({"outcome": kind, "reasons": reasons, "log": str(log)}) + "\n"
            )
        shutil.rmtree(inputs)
        outcome = "recorded" if record.exists() else "; ".join(reasons)
        print(f"{args.tool} {args.label} {environment} {seed} k{k}: {outcome}", flush=True)


def _cap_killed(code: int, unit: str | None) -> bool:
    """Whether the memory cap killed the fit: SIGKILL's exit, which nothing else here sends (the
    timeout sends SIGTERM), or the scope's journal saying its OOM killer struck."""
    if code in (-9, 137):
        return True
    if unit is None:
        return False
    journal = subprocess.run(
        ["journalctl", "--user", "-q", "--no-pager", "-u", f"{unit}.scope"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    return "OOM killer" in journal or "oom-kill" in journal


def _failed(work: Path, tool: str, label: str, environment: str, k: int, seed: int) -> Path:
    return _record_path(work, tool, label, environment, k, seed).with_suffix(".failed.json")


def _parses(path: Path) -> bool:
    try:
        return isinstance(json.loads(path.read_bytes()), dict)
    except (FileNotFoundError, ValueError):
        return False


def score(args: argparse.Namespace) -> None:
    """Score every record the work directory holds and ``scores.jsonl`` does not; an old-version
    record of an oracle world is held to the stored score too, in ``oracle.jsonl``."""
    from causaldyn_bench.scorecard.observe import read
    from causaldyn_bench.scorecard.reproduce import differences
    from causaldyn_bench.scorecard.scoring import score_world

    held = _plan(args.work)
    family = _family(held["family"], held["world_directory"])
    sink = args.work / "scores.jsonl"
    done = {(s["tool"], s["label"], s["environment"], s["seed"], s["k"]) for s in _lines(sink)}
    for world, k in _jobs(held):
        environment, seed = world["environment"], world["seed"]
        for tool in TOOLS:
            labels = (
                (args.work / "records" / tool).glob("*")
                if (args.work / "records" / tool).is_dir()
                else []
            )
            for label_path in sorted(labels):
                label = label_path.name
                if (tool, label, environment, seed, k) in done:
                    continue
                record = _record_path(args.work, tool, label, environment, k, seed)
                failed = _failed(args.work, tool, label, environment, k, seed)
                line: dict[str, Any] = {
                    "tool": tool,
                    "label": label,
                    "environment": environment,
                    "seed": seed,
                    "k": k,
                }
                if failed.exists():
                    kind = json.loads(failed.read_text()).get("outcome", NO_RECORD)
                    _append(sink, line | {"regret": None, "failure": kind, "digest": None})
                    continue
                if not record.exists():
                    continue
                made = json.loads(record.read_text())
                archived = read(_export_path(args.work, environment, k, seed))
                scored = score_world(family, environment, seed, k, {tool: made}, archived=archived)
                arm = scored.arms[tool]
                line |= {"regret": arm.regret, "failure": arm.failure, "digest": made.get("digest")}
                _append(sink, line)
                stored = world["stored"][str(k)]["rivals"][tool]
                if label in args.old and world["oracle"] and stored is not None:
                    found = differences(asdict(arm), stored)
                    _append(
                        args.work / "oracle.jsonl",
                        line
                        | {
                            "stored regret": stored["regret"],
                            "same fit": not found,
                            "differences": found[:20],
                            "count": len(found),
                        },
                    )


def _interval(values: list[float]) -> tuple[float, float, float]:
    from scipy.stats import t

    mean = fmean(values)
    if len(values) < 2:
        return mean, math.nan, math.nan
    half = t.ppf(0.975, len(values) - 1) * stdev(values) / math.sqrt(len(values))
    return mean, mean - half, mean + half


def table(args: argparse.Namespace) -> None:
    """The new version's regret less the stored one's, per family, rung and rival, on the worlds
    where both planned, and the trigger read off it."""
    trigger = json.loads(args.trigger.read_text())
    slack = {(r["family"], r["k"], r["rival"]): r for r in trigger["slack"]}
    lines = []
    for work in args.work:
        held = _plan(work)
        f = held["family"]
        scores = {
            (s["tool"], s["label"], s["environment"], s["seed"], s["k"]): s
            for s in _lines(work / "scores.jsonl")
        }
        environments = sorted({w["environment"] for w in held["worlds"]})
        for tool, new in args.new:
            for k in sorted({k for _, k in _jobs(held)}):
                pairs, per_environment = [], dict.fromkeys(environments, 0)
                failed = {"old": 0, "new": 0}
                planned, capped = 0, 0
                for world in held["worlds"]:
                    if str(k) not in world["stored"]:
                        continue
                    stored = world["stored"][str(k)]["rivals"][tool]
                    ours = scores.get((tool, new, world["environment"], world["seed"], k))
                    if ours is None:
                        continue
                    planned += 1
                    old_failed = stored is None or stored["failure"] is not None
                    if ours["failure"] == CAP_KILLED:
                        capped += 1
                        continue
                    new_failed = ours["regret"] is None or ours["failure"] is not None
                    failed["old"] += old_failed
                    failed["new"] += new_failed
                    if old_failed or new_failed:
                        continue
                    pairs.append(ours["regret"] - stored["regret"])
                    per_environment[world["environment"]] += 1
                mean, low, high = _interval(pairs) if pairs else (math.nan,) * 3
                claim = slack.get((f, k, tool))
                fall = -mean if pairs else math.nan
                fires = None
                if capped:
                    # never imputed, and never read over the survivors alone
                    fires = {"point": None, "interval": None, "not read": CAP_READING}
                elif claim is not None and claim["slack"] is not None and pairs:
                    room = float(claim["slack"])
                    fires = {"point": fall > room, "interval": -high > room}
                lines.append(
                    {
                        "family": f,
                        "k": k,
                        "rival": tool,
                        "new": new,
                        "fitted": planned,
                        "pairs": len(pairs),
                        "pairs by environment": per_environment,
                        "failed old": failed["old"],
                        "failed new": failed["new"],
                        "cap-killed new": capped,
                        "new less old": None if not pairs else mean,
                        "low": None if math.isnan(low) else low,
                        "high": None if math.isnan(high) else high,
                        "slack": None if claim is None else claim["slack"],
                        "fires": fires,
                    }
                )
    out = {
        "about": "exploratory: a pilot, not a claim",
        "outcome": outcome(lines, trigger, args.floor),
        "lines": lines,
    }
    print(markdown(out))
    if args.out is not None:
        args.out.with_suffix(".json").write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")
        args.out.with_suffix(".md").write_text(markdown(out))


def outcome(lines: list[dict[str, Any]], trigger: Mapping[str, Any], floor: int) -> str:
    """The trigger's outcome over every claimed family-rung and rival of ``trigger``: where it
    fires, ``M6 justified for`` them; else, where each holds ``floor`` pairs an environment, ``no
    slack consumed``; else ``incomplete``, with how many hold them."""
    read = {(line["family"], line["k"], line["rival"]): line for line in lines}
    claimed = [(r["family"], r["k"], r["rival"]) for r in trigger["slack"] if r["slack"]]
    fired = [key for key in claimed if key in read and (read[key]["fires"] or {}).get("point")]
    unread = [key for key in claimed if key in read and read[key]["cap-killed new"]]
    done = [
        key
        for key in claimed
        if key in read
        and key not in unread
        and min(read[key]["pairs by environment"].values(), default=0) >= floor
    ]
    capped = (
        ""
        if not unread
        else "; "
        + CAP_READING
        + ": "
        + ", ".join(f"family {f} k = {k} ({r})" for f, k, r in unread)
    )
    if fired:
        named = ", ".join(f"family {f} k = {k} ({rival})" for f, k, rival in fired)
        provisional = (
            "" if len(done) == len(claimed) else f"; incomplete: {len(done)} of {len(claimed)} done"
        )
        return f"M6 justified for {named}{provisional}{capped}"
    if len(done) == len(claimed):
        return "no slack consumed"
    return f"incomplete: {len(done)} of {len(claimed)} done{capped}"


def _number(value: float | None, sign: bool = True) -> str:
    return "n/a" if value is None else (f"{value:+.4f}" if sign else f"{value:.4f}")


def markdown(out: Mapping[str, Any]) -> str:
    """The paired table as markdown. A cell with a cap-killed fit prints its mean over the fits
    that survived the cap, says so, and is not read."""
    rows = [
        "| Family | k | Rival | New | Pairs (by environment) | Failed old / new | Cap-killed new "
        "| New less old [95 %] | Slack | Fires |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for line in out["lines"]:
        by = ", ".join(str(n) for n in line["pairs by environment"].values())
        interval = (
            f"{_number(line['new less old'])} [{_number(line['low'])}, {_number(line['high'])}]"
        )
        fires = line["fires"]
        if fires is None:
            word = "no claim"
        elif fires.get("not read"):
            word, interval = fires["not read"], f"{interval}, survivors only"
        else:
            word = "yes" if fires["point"] else "no"
            if fires["interval"]:
                word += " (on its interval too)"
        slack = "n/a" if line["slack"] is None else line["slack"]
        rows.append(
            f"| {line['family']} | {line['k']} | {line['rival']} | {line['new']} | "
            f"{line['pairs']} ({by}) | {line['failed old']} / {line['failed new']} | "
            f"{line['cap-killed new']} | {interval} | {slack} | {word} |"
        )
    return f"{out['about']}. Outcome: {out['outcome']}.\n\n" + "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    steps = parser.add_subparsers(dest="step", required=True)
    p = steps.add_parser("plan")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--family", type=int, required=True)
    p.add_argument("--stored", type=Path, nargs="+", required=True)
    p.add_argument("--worlds", type=int, default=30)
    p.add_argument("--oracle", type=int, default=0, help="worlds an environment fitted again old")
    p.add_argument("--world-directory")
    p = steps.add_parser("export")
    p.add_argument("--work", type=Path, required=True)
    p = steps.add_parser("fit")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--tool", choices=sorted(TOOLS), required=True)
    p.add_argument("--label", required=True, help="the version, naming the records' directory")
    p.add_argument("--python", type=Path, required=True, help="the tool's environment's python")
    p.add_argument("--scripts", type=Path, required=True, help="the bench's scripts directory")
    p.add_argument("--oracle-only", action="store_true")
    p.add_argument("--smoke", action="store_true", help="the arm's plumbing check, not a result")
    p.add_argument("--only", type=int, help="fit at most this many world-rungs, then stop")
    p.add_argument("--attempts", type=int, default=2)
    p.add_argument("--timeout", type=int)
    p.add_argument("--wrap", help="a command each fit runs under; {timeout} is its seconds")
    p = steps.add_parser("score")
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--old", nargs="+", required=True, help="the old versions' labels")
    p = steps.add_parser("table")
    p.add_argument("--work", type=Path, nargs="+", required=True)
    p.add_argument("--new", nargs=2, action="append", required=True, metavar=("TOOL", "LABEL"))
    p.add_argument("--trigger", type=Path, required=True)
    p.add_argument("--out", type=Path, help="the table's path, written as .json and .md")
    p.add_argument("--floor", type=int, default=30, help="pairs an environment a reading needs")
    args = parser.parse_args()
    {"plan": plan, "export": export, "fit": fit, "score": score, "table": table}[args.step](args)


if __name__ == "__main__":
    sys.exit(main())
