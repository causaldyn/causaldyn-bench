"""Stage E's sizing of Track R's scored run: the worlds each hypothesis needs for power 0.8 at
one-sided 0.025, from the pilot's spread alone, and each hypothesis's power at the compute cap.

    uv run python -m causaldyn_bench.track_r.power PILOT --cpu-seconds 6024,5868 [--cap 820] \\
        [--out FOLDER]

reads the pilot campaign under ``PILOT`` (:mod:`causaldyn_bench.track_r.campaign`) and writes
``power.json`` and ``power.md`` to ``FOLDER``, ``PILOT`` by default. ``--days 16,18`` sizes a run
whose worlds play only those scored days: the pilot's days are read as that design's pilot, and a
world's cost falls with its FleetPy days, the logger's and every arm's.

**The unit is the world.** A world's scored days share its log, so its arms' fits, and the bench's
reader takes one paired difference a world (:meth:`~causaldyn_bench.scorecard.gate.Gate.read`).
The sizing reads the standard deviation of the world means over the pilot's scored days, never the
days', and never the pilot's mean.

**The hypotheses**, tested in a fixed sequence, each at the full one-sided ``alpha``: CHC not worse
than the status quo by more than ``delta`` (margin ``delta``, sized where the two are equal), better
than ``predictive`` and better than ``naive_causal`` (margin 0, sized at a gain of ``delta``). Each
is sized ``delta`` from its margin, so by the normal law it needs
``N = ((z_{1 - alpha} + z_{power}) sd / delta)^2`` worlds.

**Hall's reader** reads the scored run at one look. Its power is checked on draws: ``draws`` runs
of normal world differences, each read by Hall's transform
(:func:`~causaldyn_bench.scorecard.gate.hall`) against the look's boundary. The normal law gives
their shape: the pilot's worlds are too few to give another.

**The cap.** A world costs its logging days, its arms' plans and its arms' days. ``--cpu-seconds``
are the pilot's runs' user and system CPU seconds, as ``/usr/bin/time -v`` reads them; their sum
over the pilot's worlds is a world's cost. The cap buys ``floor(cap / cost)`` worlds. K2 fires where
a hypothesis needs more.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import chi2, norm

from causaldyn_bench.scorecard.gate import ALPHA, boundaries, hall
from causaldyn_bench.track_r.arms import ARMS
from causaldyn_bench.track_r.score import read_days, read_statuses, summarise

POWER = 0.8
CAP_CORE_HOURS = 820.0  # the scored run's compute cap, decided before the pilot
MARGINS = {"status_quo": 1.0, "predictive": 0.0, "naive_causal": 0.0}  # in units of delta
DISTANCES = (0.5, 1.0, 2.0)  # the power table's distances from the margin, in units of delta
UPPER = 0.8  # the one-sided level of the pilot sd's upper bound
CHUNK = 1000  # simulated runs drawn at once


def worlds_needed(sd: float, distance: float, alpha: float = ALPHA, power: float = POWER) -> int:
    """The worlds a claim ``distance`` from its margin needs, world differences of SD ``sd``, by
    the normal law."""
    return math.ceil(((norm.isf(alpha) + norm.ppf(power)) * sd / distance) ** 2)


def normal_power(worlds: int, sd: float, distance: float, alpha: float = ALPHA) -> float:
    """The normal law's chance to show a claim ``distance`` from its margin over ``worlds``."""
    return float(norm.cdf(math.sqrt(worlds) * distance / sd - norm.isf(alpha)))


def reader_power(
    worlds: int, sd: float, distance: float, draws: int, seed: int, alpha: float = ALPHA
) -> float:
    """Hall's reader's chance to show a claim ``distance`` from its margin, over ``worlds`` normal
    world differences of SD ``sd``: the share of ``draws`` runs that show it."""
    rng = np.random.default_rng(seed)
    (boundary,) = boundaries((1.0,), alpha)
    shown = 0
    for start in range(0, draws, CHUNK):
        x = rng.normal(distance / sd, 1.0, size=(min(CHUNK, draws - start), worlds))
        mean, sigma = x.mean(axis=1), x.std(axis=1)
        skew = np.mean((x - mean[:, None]) ** 3, axis=1) / sigma**3
        shown += int(np.sum(hall(math.sqrt(worlds) * mean / sigma, worlds, skew) >= boundary))
    return shown / draws


def size(
    summary: Mapping[str, Any],
    cpu_seconds: Sequence[float],
    cap: float = CAP_CORE_HOURS,
    draws: int = 20_000,
    seed: int = 0,
    share: float = 1.0,
) -> dict[str, Any]:
    """Each hypothesis's worlds needed and its power at the run's worlds and at the cap; a world
    of the run costs ``share`` of a pilot world's CPU time."""
    delta = float(summary["delta_cents"])
    pilot_worlds = len({world for world, _ in summary["days"]})
    cost = sum(cpu_seconds) / 3600.0 / pilot_worlds * share
    at_cap = math.floor(cap / cost)
    rows: list[dict[str, Any]] = []
    for row in summary["comparisons"]:
        sd = float(row["sd_world_means_cents"]) / delta
        upper = sd * math.sqrt((row["worlds"] - 1) / chi2.ppf(1.0 - UPPER, row["worlds"] - 1))
        rows.append(
            {
                "first": row["first"],
                "second": row["second"],
                "margin_in_delta": MARGINS[row["second"]],
                "pilot_worlds": int(row["worlds"]),
                "sd_world_means_in_delta": sd,
                "sd_upper_in_delta": upper,
                "worlds_needed": worlds_needed(sd, 1.0),
                "worlds_needed_at_upper": worlds_needed(upper, 1.0),
                "power_at_cap": normal_power(at_cap, sd, 1.0),
                "reader_power_at_cap": reader_power(at_cap, sd, 1.0, draws, seed),
            }
        )
    worlds = max(row["worlds_needed"] for row in rows)
    for row in rows:
        sd = row["sd_world_means_in_delta"]
        row["power_table"] = {str(d): normal_power(worlds, sd, d) for d in DISTANCES}
        row["reader_power_at_worlds"] = reader_power(worlds, sd, 1.0, draws, seed)
    return {
        "delta_cents": delta,
        "alpha": ALPHA,
        "power": POWER,
        "pilot_worlds": pilot_worlds,
        "cpu_seconds": list(cpu_seconds),
        "cost_share": share,
        "scored_days_a_world": len(summary["days"]) // pilot_worlds,
        "core_hours_per_world": cost,
        "cap_core_hours": cap,
        "worlds_at_cap": at_cap,
        "worlds": worlds,
        "core_hours": worlds * cost,
        "draws": draws,
        "hypotheses": rows,
        "k2_fires": worlds > at_cap,
    }


def markdown(sized: Mapping[str, Any]) -> str:
    """The sizing as the report prints it."""
    upper = f"its {UPPER:.0%} upper bound"
    lines = [
        f"delta: {sized['delta_cents']:.0f} cents. One look, one-sided alpha {sized['alpha']}, "
        f"power {sized['power']}. {sized['scored_days_a_world']} scored days a world. A world "
        f"costs {sized['core_hours_per_world']:.3f} core-hours ({sized['cost_share']:.4g} of the "
        f"CPU time of a pilot world, over {sized['pilot_worlds']}); the cap of "
        f"{sized['cap_core_hours']:.0f} core-hours buys {sized['worlds_at_cap']} worlds.",
        "",
        f"| hypothesis | margin / delta | sd of world means / delta | {upper} | worlds needed "
        f"| at {upper} | power at the cap | Hall's reader at the cap |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in sized["hypotheses"]:
        lines.append(
            f"| {row['first']} - {row['second']} | {row['margin_in_delta']:.0f} | "
            f"{row['sd_world_means_in_delta']:.2f} | {row['sd_upper_in_delta']:.2f} | "
            f"{row['worlds_needed']} | {row['worlds_needed_at_upper']} | "
            f"{row['power_at_cap']:.3f} | {row['reader_power_at_cap']:.3f} |"
        )
    heads = " | ".join(f"{d} delta" for d in DISTANCES)
    lines += [
        "",
        f"The run's worlds: {sized['worlds']}, {sized['core_hours']:.0f} core-hours. Power there, "
        f"by the distance of the truth from the margin (Hall's reader at 1 delta, "
        f"{sized['draws']} draws):",
        "",
        f"| hypothesis | {heads} | Hall's reader |",
        "|---|" + "---|" * (len(DISTANCES) + 1),
    ]
    for row in sized["hypotheses"]:
        cells = " | ".join(f"{p:.3f}" for p in row["power_table"].values())
        lines.append(
            f"| {row['first']} - {row['second']} | {cells} | {row['reader_power_at_worlds']:.3f} |"
        )
    verdict = "fires: no freeze" if sized["k2_fires"] else "does not fire"
    lines += ["", f"K2 (a hypothesis needs more worlds than the cap buys): {verdict}."]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("pilot", type=Path, help="the pilot campaign's folder")
    parser.add_argument(
        "--days",
        type=lambda text: {int(part) for part in text.split(",")},
        default=None,
        help="the scored days a run's world plays, comma-separated; all if absent",
    )
    parser.add_argument(
        "--cpu-seconds",
        type=lambda text: [float(part) for part in text.split(",")],
        required=True,
        help="each pilot run's user and system CPU seconds, comma-separated",
    )
    parser.add_argument("--cap", type=float, default=CAP_CORE_HOURS, help="core-hours")
    parser.add_argument("--draws", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--out", type=Path, default=None, help="the folder written; PILOT if absent"
    )
    args = parser.parse_args(argv)
    outcomes = read_days(args.pilot / "days")
    kept = {key: arms for key, arms in outcomes.items() if args.days is None or key[1] in args.days}
    summary = summarise(kept, read_statuses(args.pilot / "plans"))
    worlds = {world for world, _ in summary["days"]}
    logged = sum(
        1
        for path in (args.pilot / "days").glob("w*_d*_log")
        if int(path.name[1:].split("_")[0]) in worlds
    )
    scored = {world: sum(1 for w, _ in outcomes if w == world) for world in worlds}
    kept_days = {world: sum(1 for w, _ in kept if w == world) for world in worlds}
    # a world's cost is its FleetPy days: the logger's, and every arm's on each scored day
    share = (logged + len(ARMS) * sum(kept_days.values())) / (
        logged + len(ARMS) * sum(scored.values())
    )
    sized = size(summary, args.cpu_seconds, args.cap, args.draws, args.seed, share)
    out = args.out or args.pilot
    out.mkdir(parents=True, exist_ok=True)
    (out / "power.json").write_text(json.dumps(sized, indent=1))
    (out / "power.md").write_text(markdown(sized))
    print(markdown(sized))


if __name__ == "__main__":
    main()
