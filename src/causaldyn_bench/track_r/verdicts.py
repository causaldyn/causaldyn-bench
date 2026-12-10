"""Track R's run read as its pre-registration fixes it: the three hypotheses in their sequence, each
by Hall's reader at one look, the Holm list of losses, the gain share against the reference, the
failure counts and the compute.

    uv run python -m causaldyn_bench.track_r.verdicts ROOT --preregistration FILE [--out FOLDER]
    uv run python -m causaldyn_bench.track_r.verdicts ROOT --pilot [--out FOLDER]

reads the campaign under ``ROOT`` (:mod:`causaldyn_bench.track_r.campaign`) and writes
``verdicts.json`` and ``verdicts.md`` to ``FOLDER``, ``ROOT`` by default. A scored reading prints
the pre-registration's path and SHA-256 in its header and its JSON
(:class:`~causaldyn_bench.scorecard.preregistration.Stamp`); a pilot reading prints none.

**A world's value** for an arm is its revenue a day over the world's scored days, a day on which
the arm fails the guardrail counted at the lesser of its revenue and the status quo's: breaking the
guardrail earns nothing. The bench's reader takes one paired difference a world.

**The hypotheses**, read in order at the bench's one-sided ``ALPHA``: CHC not worse than the status
quo by more than ``delta``, 1 % of the status quo's mean revenue a day; CHC better than
``predictive``; CHC better than ``naive_causal``. Each is read by Hall's statistic
(:func:`~causaldyn_bench.scorecard.gate.hall_statistic`): CONFIRMED where it shows the mean
difference above minus the margin, REFUTED where it shows it below, INCONCLUSIVE otherwise, and
:func:`interval` prints where both ends of its interval lie. A hypothesis is read only where each
one before it is CONFIRMED; otherwise it is NOT REACHED, and its interval is printed all the same.

**The losses**: for each comparison, the claim that the rival earns more, its level the normal tail
of Hall's statistic (:func:`~causaldyn_bench.scorecard.gate.hall_statistic`), shown by Holm over
the three (:func:`~causaldyn_bench.scorecard.gate.holm`).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

from causaldyn_bench.scorecard.gate import ALPHA, hall_statistic, holm
from causaldyn_bench.scorecard.preregistration import Stamp
from causaldyn_bench.track_r.arms import ARMS, MARGIN
from causaldyn_bench.track_r.score import COMPARISONS, DELTA, Key, Outcome, read_days, read_statuses

MARGINS = {"status_quo": 1.0, "predictive": 0.0, "naive_causal": 0.0}  # in units of delta


def _inverse(y: float, c: float) -> float:
    """The ``T`` at which Hall's cubic ``g(T) = ((1 + c T)^3 - 1) / (3 c) + c / 2`` is ``y``."""
    if c == 0.0:
        return y
    return (float(np.cbrt(1.0 + 3.0 * c * (y - c / 2.0))) - 1.0) / c


def interval(values: np.ndarray, alpha: float = ALPHA) -> tuple[float, float]:
    """The means ``m`` at which Hall's reader at one-sided ``alpha`` shows neither ``mean > m`` nor
    ``mean < m``: from the least ``m`` it does not show the mean above, to the greatest it does
    not show the mean below. Values that do not spread pin both ends to their mean."""
    mean, sigma = float(values.mean()), float(values.std())
    if sigma == 0.0:
        return mean, mean
    root = math.sqrt(values.size)
    c = float(np.mean((values - mean) ** 3)) / sigma**3 / (3.0 * root)
    z = float(norm.isf(alpha))
    return mean - sigma * _inverse(z, c) / root, mean + sigma * _inverse(z, -c) / root


def world_values(
    outcomes: Mapping[Key, Mapping[str, Outcome]],
) -> tuple[list[int], dict[str, np.ndarray], dict[str, int]]:
    """The worlds, each arm's value in each of them, and each arm's days that failed the guardrail,
    over the days every arm finished."""
    keys = sorted(key for key, arms in outcomes.items() if set(ARMS) <= set(arms))
    worlds = sorted({world for world, _ in keys})
    failed = dict.fromkeys(ARMS, 0)
    days: dict[str, dict[int, list[float]]] = {arm: {w: [] for w in worlds} for arm in ARMS}
    for world, day in keys:
        quo = outcomes[(world, day)]["status_quo"]
        for arm in ARMS:
            outcome = outcomes[(world, day)][arm]
            fails = outcome.share < quo.share - MARGIN
            failed[arm] += fails
            revenue = min(outcome.revenue, quo.revenue) if fails else outcome.revenue
            days[arm][world].append(revenue)
    values = {arm: np.array([np.mean(days[arm][w]) for w in worlds]) for arm in ARMS}
    return worlds, values, failed


def read(
    outcomes: Mapping[Key, Mapping[str, Outcome]], statuses: Mapping[Key, Mapping[str, str]]
) -> dict[str, Any]:
    """The verdicts, the losses, the gain share and the failure counts."""
    keys = sorted(key for key, arms in outcomes.items() if set(ARMS) <= set(arms))
    worlds, values, failed = world_values(outcomes)
    if len(worlds) < 2:
        raise ValueError(f"a reading needs two worlds every arm finished, not {len(worlds)}")
    delta = DELTA * float(values["status_quo"].mean())
    rows: list[dict[str, Any]] = []
    reached, z = True, float(norm.isf(ALPHA))
    for first, second in COMPARISONS:
        gaps = values[first] - values[second]
        low, high = interval(gaps)
        margin = MARGINS[second] * delta
        verdict = "NOT REACHED"
        if reached:
            verdict = (
                "CONFIRMED"
                if hall_statistic(gaps + margin) >= z
                else "REFUTED"
                if hall_statistic(-margin - gaps) >= z
                else "INCONCLUSIVE"
            )
            reached = verdict == "CONFIRMED"
        rows.append(
            {
                "first": first,
                "second": second,
                "margin_cents": margin,
                "mean_cents": float(gaps.mean()),
                "sd_cents": float(gaps.std(ddof=1)),
                "interval_cents": [low, high],
                "verdict": verdict,
                "loss_level": float(norm.sf(hall_statistic(-gaps))),
            }
        )
    losses = holm({row["second"]: row["loss_level"] for row in rows})
    for row in rows:
        row["loss_shown"] = row["second"] in losses
    gain = float(values["chc"].mean() - values["status_quo"].mean())
    reach = float(values["reference"].mean() - values["status_quo"].mean())
    played: dict[str, dict[str, int]] = {arm: {} for arm in ARMS}
    for key in keys:
        for arm, status in statuses.get(key, {}).items():
            played[arm][status] = played[arm].get(status, 0) + 1
    return {
        "worlds": worlds,
        "days": len(keys),
        "alpha": ALPHA,
        "delta_cents": delta,
        "mean_revenue_cents": {arm: float(values[arm].mean()) for arm in ARMS},
        "hypotheses": rows,
        "gain_share": gain / reach if reach else math.nan,
        "guardrail_failures": failed,
        "played": played,
    }


def markdown(reading: Mapping[str, Any]) -> str:
    """The reading as the report prints it."""
    stamp = reading.get("preregistration")
    lines = [
        Stamp.from_json(stamp).line if stamp else "pilot: read under no pre-registration",
        "",
        f"{len(reading['worlds'])} worlds, {reading['days']} days every arm finished. delta, 1 % "
        f"of the status quo's mean revenue a day: {reading['delta_cents']:.0f} cents. Hall's "
        f"reader, one look, one-sided alpha {reading['alpha']}.",
        "",
        "| hypothesis | margin (cents) | mean (cents) | sd of world differences (cents) | "
        "interval (cents) | verdict | rival better, by Holm |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in reading["hypotheses"]:
        low, high = row["interval_cents"]
        lines.append(
            f"| {row['first']} - {row['second']} | {row['margin_cents']:.0f} | "
            f"{row['mean_cents']:.0f} | {row['sd_cents']:.0f} | [{low:.0f}, {high:.0f}] | "
            f"{row['verdict']} | {'yes' if row['loss_shown'] else 'no'} "
            f"(level {row['loss_level']:.3g}) |"
        )
    lines += [
        "",
        f"CHC's gain over the status quo is {reading['gain_share']:.3f} of the reference's.",
        "",
        "| arm | mean revenue (cents) | guardrail failures (days) | played |",
        "|---|---|---|---|",
    ]
    for arm in ARMS:
        played = ", ".join(f"{s} {n}" for s, n in sorted(reading["played"][arm].items()))
        lines.append(
            f"| {arm} | {reading['mean_revenue_cents'][arm]:.0f} | "
            f"{reading['guardrail_failures'][arm]} | {played} |"
        )
    compute = reading.get("cpu_seconds")
    commits = reading.get("commits") or {}
    lines += [
        "",
        f"Compute: {compute / 3600.0:.1f} core-hours of CPU time, the runs at bench "
        f"{', '.join(commits.get('bench', []))} and chc {', '.join(commits.get('chc', []))}."
        if compute is not None
        else "Compute: not recorded.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("root", type=Path, help="the campaign's folder")
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--preregistration", type=Path, help="the file the scored run declares")
    kind.add_argument("--pilot", action="store_true", help="a pilot, read under no file")
    parser.add_argument("--out", type=Path, default=None, help="the folder written; ROOT if absent")
    args = parser.parse_args(argv)
    reading = read(read_days(args.root / "days"), read_statuses(args.root / "plans"))
    stamp = None if args.pilot else Stamp.of(args.preregistration)
    reading["preregistration"] = None if stamp is None else stamp.as_json()
    compute = args.root / "compute.jsonl"
    runs = (
        [json.loads(line) for line in compute.read_text().splitlines()] if compute.exists() else []
    )
    reading["cpu_seconds"] = sum(run["cpu_seconds"] for run in runs) if runs else None
    reading["commits"] = {
        repo: sorted({str(run.get(f"{repo}_commit")) for run in runs}) for repo in ("bench", "chc")
    }
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.json").write_text(json.dumps(reading, indent=1))
    (out / "verdicts.md").write_text(markdown(reading))
    print(markdown(reading))


if __name__ == "__main__":
    main()
