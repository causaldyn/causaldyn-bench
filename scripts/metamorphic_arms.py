"""BN10's arm relations: a permuted input gives the permuted plan, and a rescaled currency gives the
rescaled plan, each within the arm's Monte Carlo tolerance at a fixed sampler seed.

Each of a few pilot worlds of family 0 is exported at one rung four times (``export``):

* ``original``, as the scorecard exports it;
* ``reseeded``, the same data under another seed, which every arm seeds its sampler from: the
  plan's spread from one seed to another, the arm's Monte Carlo tolerance;
* ``permuted``, the channels in another order: every array with a channel axis, the box and the
  status quo taken in it; the lift rows name their channel and are left as they are;
* ``rescaled``, every amount of money :data:`CURRENCY` times: the sales, the spend, the budget, the
  box, the status quo and the lift rows' spend, changes and errors. The controls, a promotion's
  share and a price index, hold no money and are left as they are.

Every arm fits each export in a process of its own (``fit`` for a tool, in its own environment as
the rival re-pin pilot runs it, on the first :data:`RIVALS` worlds; ``engine`` for this engine's
arms, in mixdyn's environment, on every world), and
``table`` maps each transformed plan back, unpermuted or divided by the currency, and reads how far
it lies from the original plan: the largest gap of a channel's weekly spend, over the weekly
budget, and the gap of its regret per euro on the original world.

**Tolerance, stated before any fit.** An arm's tolerance on a reading is 3 times the root mean
square over the worlds of the reseeded plan's gap from the original, and at least 1e-9, the
rounding of an arm that draws nothing. A relation whose gap on a world exceeds its arm's tolerance
is a finding, recorded and not tuned.

    uv run --frozen python scripts/metamorphic_arms.py export --work W
    uv run --frozen python scripts/metamorphic_arms.py fit --work W --tool meridian \\
        --python ENV/bin/python --wrap 'flock LOCK systemd-run ... timeout {timeout}'
    PYTHONPATH=BENCH/src:MIXDYN MIXDYN_ENV/bin/python scripts/metamorphic_arms.py engine \\
        --work W --arm margin
    uv run --frozen python scripts/metamorphic_arms.py table --work W --out results/metamorphic_arms
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any

WORLDS = 4  # pilot worlds of family 0's drawn environment, the first of its seeded order
RIVALS = 2  # of those, the worlds a rival fits
RIVALS_WHY = (
    "a rival's fits wait on a heavy-job lock that other runs share, and the plan budgets two fits "
    "a world per relation"
)
K = 4  # the rung: every channel's four lift tests
CURRENCY = 100.0  # euros to cents
RESEED = 1_000_000  # the reseeded export's seed, past the world's
VARIANTS = ("original", "reseeded", "permuted", "rescaled")
FACTOR = 3.0  # a tolerance, in the root mean square of the reseeded gaps
ROUNDING = 1e-9  # the least tolerance, of the weekly budget or per euro
TOOLS = {
    "meridian": ("meridian_arm.py",),
    "pymc-marketing": ("pymc_marketing_arm.py", "--setting", "static"),
}
TIMEOUT = {"meridian": 3600, "pymc-marketing": 2400}
ONE_THREAD = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PJRT_NPROC": "1",
}
PRECISION = {"JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
CLAIMS = {"margin": "margin held", "anchored": "anchored held"}  # each engine arm's claim variant


def _order(n: int) -> list[int]:
    """The permuted export's channel ``i`` is the original's ``order[i]``."""
    return [(i - 1) % n for i in range(n)]


def _seeds() -> list[int]:
    from causaldyn_bench.scorecard.track_m2 import TRACK_M2

    return list(TRACK_M2.pilots["drawn"][:WORLDS])


def _export_path(work: Path, variant: str, seed: int) -> Path:
    return work / "exports" / variant / f"world_{seed}.npz"


def _record_path(work: Path, arm: str, variant: str, seed: int) -> Path:
    return work / "records" / arm / variant / f"world_{seed}.json"


def _variants(observation: Any) -> dict[str, Any]:
    import numpy as np

    o = observation
    order = _order(len(o.channels))
    c = CURRENCY
    lift = o.lift
    rescaled_lift = dataclasses.replace(
        lift,
        x=c * np.asarray(lift.x),
        delta_x=c * np.asarray(lift.delta_x),
        delta_y=c * np.asarray(lift.delta_y),
        sigma=c * np.asarray(lift.sigma),
        gaps=None if lift.gaps is None else c * np.asarray(lift.gaps),
    )
    held = o.held
    return {
        "original": o,
        "reseeded": dataclasses.replace(o, seed=o.seed + RESEED),
        "permuted": dataclasses.replace(
            o,
            channels=tuple(o.channels[i] for i in order),
            spend=o.spend[:, order],
            lower=o.lower[order],
            upper=o.upper[order],
            status_quo=o.status_quo[order],
            impressions=None if o.impressions is None else o.impressions[:, order],
        ),
        "rescaled": dataclasses.replace(
            o,
            sales=c * o.sales,
            spend=c * o.spend,
            budget=c * o.budget,
            lower=c * o.lower,
            upper=c * o.upper,
            status_quo=c * o.status_quo,
            lift=rescaled_lift,
            held=None if held is None else dataclasses.replace(held, planned=c * held.planned),
        ),
    }


def export(args: argparse.Namespace) -> None:
    from causaldyn_bench.scorecard.observe import export as archive
    from causaldyn_bench.scorecard.track_m2 import TRACK_M2

    manifest = []
    for seed in _seeds():
        observation = TRACK_M2.observe(TRACK_M2.world("drawn", seed), K)
        for variant, changed in _variants(observation).items():
            path = archive(changed, args.work / "exports" / variant)
            manifest.append(
                {
                    "variant": variant,
                    "world": seed,
                    "seed": changed.seed,
                    "path": str(path),
                    "digest": changed.digest(),
                }
            )
    (args.work / "exports.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"{len(manifest)} exports", flush=True)


def _manifest(work: Path) -> list[dict[str, Any]]:
    return json.loads((work / "exports.json").read_text())


def fit(args: argparse.Namespace) -> None:
    """Each export of the first :data:`RIVALS` worlds the tool holds no record of, fitted by its
    script in its own environment, one process each through ``--wrap``."""
    script, *options = TOOLS[args.tool]
    tree = args.scripts.resolve().parent
    wrap = shlex.split(args.wrap) if args.wrap else []
    environment = os.environ | ONE_THREAD | PRECISION
    worlds = _seeds()[:RIVALS]
    for entry in _manifest(args.work):
        if entry["world"] not in worlds:
            continue
        record = _record_path(args.work, args.tool, entry["variant"], entry["world"])
        if record.exists() or record.with_suffix(".failed.json").exists():
            continue
        record.parent.mkdir(parents=True, exist_ok=True)
        inputs = record.parent / f"inputs-{entry['world']}"
        inputs.mkdir(exist_ok=True)
        linked = inputs / Path(entry["path"]).name
        if not linked.exists():
            os.link(entry["path"], linked)
        made = inputs / f"world_{entry['seed']}.json"
        unit = f"bn10-{args.tool}-{entry['variant']}-{entry['world']}"
        argv = [
            *(part.format(timeout=TIMEOUT[args.tool], unit=unit) for part in wrap),
            str(args.python),
            f"scripts/{script}",
            *options,
            "--worlds",
            str(inputs),
            "--out",
            str(inputs),
        ]
        log = record.with_suffix(".log")
        with log.open("a") as sink:
            sink.write(shlex.join(argv) + "\n")
            sink.flush()
            code = subprocess.call(
                argv, cwd=tree, env=environment, stdout=sink, stderr=subprocess.STDOUT
            )
        if made.exists():
            made.replace(record)
        else:
            record.with_suffix(".failed.json").write_text(
                json.dumps({"exit": code, "log": str(log)}) + "\n"
            )
        shutil.rmtree(inputs)
        print(f"{args.tool} {entry['variant']} {entry['world']}: exit {code}", flush=True)


def engine(args: argparse.Namespace) -> None:
    """Each export fitted by one of this engine's arms, in this process: mixdyn's ``records``,
    each variant's record of the export as the bench's scorer reads it."""
    from scorecard.arms.base import records  # ty: ignore[import-not-found]
    from scorecard.run import ARMS  # ty: ignore[import-not-found]

    from causaldyn_bench.scorecard.observe import read

    for entry in _manifest(args.work):
        record = _record_path(args.work, args.arm, entry["variant"], entry["world"])
        if record.exists():
            continue
        record.parent.mkdir(parents=True, exist_ok=True)
        made = records(ARMS[args.arm](), read(Path(entry["path"])), smoke=False)
        record.write_text(json.dumps(made, allow_nan=True) + "\n")
        print(f"{args.arm} {entry['variant']} {entry['world']}: recorded", flush=True)


def _plans(record: dict[str, Any], arm: str) -> dict[str, dict[str, Any]]:
    """Each variant's record, a tool's one under its own name."""
    if "weekly" in record or "error" in record:
        return {arm: record}
    return record


def _held(work: Path, arm: str, variant: str, seed: int) -> dict[str, dict[str, Any]]:
    """An arm's records of an export; a tool's fit that wrote none fails with its exit status."""
    path = _record_path(work, arm, variant, seed)
    if path.exists():
        return _plans(json.loads(path.read_text()), arm)
    failed = path.with_suffix(".failed.json")
    if failed.exists():
        return {arm: {"error": f"exit {json.loads(failed.read_text())['exit']}"}}
    return {}


def _back(variant: str, weekly: list[float], n: int) -> Any:
    import numpy as np

    plan = np.asarray(weekly, dtype=float)
    if variant == "permuted":
        back = np.empty(n)
        back[_order(n)] = plan
        return back
    if variant == "rescaled":
        return plan / CURRENCY
    return plan


def _rms(values: list[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / len(values)) if values else math.nan


def table(args: argparse.Namespace) -> None:
    import numpy as np

    from causaldyn_bench.scorecard.scoring import _score
    from causaldyn_bench.scorecard.track_m2 import TRACK_M2

    truths = {seed: TRACK_M2.truth(TRACK_M2.world("drawn", seed)) for seed in _seeds()}
    arms = sorted(p.name for p in (args.work / "records").iterdir() if p.is_dir())
    rows: list[dict[str, Any]] = []
    for arm in arms:
        for seed, truth in truths.items():
            n = truth.quarter.status_quo.size
            rate = truth.quarter.budget / 13.0
            held = {variant: _held(args.work, arm, variant, seed) for variant in VARIANTS}
            for name, original in held["original"].items():
                row: dict[str, Any] = {"arm": arm, "variant": name, "world": seed}
                if original.get("error"):
                    row["original failed"] = original["error"]
                base = None if original.get("error") else np.asarray(original["weekly"], float)
                regret = _score(truth, original).regret
                for variant in VARIANTS[1:]:
                    other = held[variant].get(name)
                    if other is None:
                        row[variant] = {"missing": True}
                        continue
                    if other.get("error") or base is None:
                        row[variant] = {"failed": other.get("error") or "original failed"}
                        continue
                    back = _back(variant, other["weekly"], n)
                    moved = _score(truth, {"error": None, "weekly": list(back)}).regret
                    row[variant] = {
                        "plan_gap": float(np.max(np.abs(back - base)) / rate),
                        "regret_gap": float(abs(moved - regret)),
                    }
                rows.append(row)
    summary = []
    for arm in arms:
        for name in sorted({r["variant"] for r in rows if r["arm"] == arm}):
            mine = [r for r in rows if r["arm"] == arm and r["variant"] == name]
            line: dict[str, Any] = {"arm": arm, "variant": name, "worlds": len(mine)}
            for key in ("plan_gap", "regret_gap"):
                seeded = [r["reseeded"][key] for r in mine if key in r.get("reseeded", {})]
                tolerance = max(FACTOR * _rms(seeded), ROUNDING) if seeded else math.nan
                line[f"{key} tolerance"] = tolerance
                line[f"{key} reseeded max"] = max(seeded) if seeded else math.nan
                for variant in ("permuted", "rescaled"):
                    gaps = [r[variant][key] for r in mine if key in r.get(variant, {})]
                    line[f"{key} {variant} max"] = max(gaps) if gaps else math.nan
                    line[f"{key} {variant} beyond"] = sum(g > tolerance for g in gaps)
            line["failed"] = sum(
                1 for r in mine for v in VARIANTS[1:] if "failed" in r.get(v, {})
            ) + sum("original failed" in r for r in mine)
            summary.append(line)
    data = {
        "worlds": {"family": 0, "environment": "drawn", "seeds": list(truths), "k": K},
        "rivals": {"tools": sorted(TOOLS), "seeds": list(truths)[:RIVALS], "why": RIVALS_WHY},
        "currency": CURRENCY,
        "order": _order(3),
        "tolerance": f"{FACTOR:g} x RMS of the reseeded gaps over the worlds, at least "
        f"{ROUNDING:g}",
        "summary": summary,
        "rows": rows,
    }
    args.out.with_suffix(".json").write_text(json.dumps(data, indent=1, allow_nan=True) + "\n")
    args.out.with_suffix(".md").write_text(markdown(data))
    print(markdown(data))


def _g(value: float) -> str:
    return (
        "n/a"
        if value is None or (isinstance(value, float) and math.isnan(value))
        else f"{value:.3g}"
    )


def markdown(data: dict[str, Any]) -> str:
    w, r = data["worlds"], data["rivals"]
    lines = [
        "# Metamorphic relations of the arms (BN10)",
        "",
        f"Family {w['family']}'s {w['environment']} pilot worlds {', '.join(map(str, w['seeds']))} "
        f"at rung {w['k']}; channels in the order {data['order']} of the original's, currency "
        f"{data['currency']:g} times. The rivals, {' and '.join(r['tools'])}, fit "
        f"{len(r['seeds'])} worlds each, {' and '.join(map(str, r['seeds']))}: {r['why']}. "
        "Gaps are the largest gap of a channel's weekly spend over "
        "the weekly budget (plan) and the gap of the regret per euro on the original world "
        "(regret), the transformed plan mapped back. Tolerance: "
        f"{data['tolerance']}. A gap beyond it is a finding, not tuned.",
        "",
        "| arm | variant | worlds | failed | plan tol. | permuted max (beyond) "
        "| rescaled max (beyond) | regret tol. | permuted max (beyond) | rescaled max (beyond) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in data["summary"]:
        cells = [s["arm"], s["variant"], str(s["worlds"]), str(s["failed"])]
        for key in ("plan_gap", "regret_gap"):
            cells.append(_g(s[f"{key} tolerance"]))
            for variant in ("permuted", "rescaled"):
                cells.append(f"{_g(s[f'{key} {variant} max'])} ({s[f'{key} {variant} beyond']})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    steps = parser.add_subparsers(dest="step", required=True)
    for step in ("export", "fit", "engine", "table"):
        p = steps.add_parser(step)
        p.add_argument("--work", type=Path, required=True)
        if step == "fit":
            p.add_argument("--tool", choices=sorted(TOOLS), required=True)
            p.add_argument("--python", type=Path, required=True)
            p.add_argument("--scripts", type=Path, default=Path(__file__).resolve().parent)
            p.add_argument("--wrap", default="")
        if step == "engine":
            p.add_argument("--arm", choices=sorted(CLAIMS), required=True)
        if step == "table":
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"export": export, "fit": fit, "engine": engine, "table": table}[args.step](args)


if __name__ == "__main__":
    main()
