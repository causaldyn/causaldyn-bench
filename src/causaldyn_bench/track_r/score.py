"""Track R's scored days side by side: each arm's revenue and accepted share on the same riders,
the paired differences the comparisons read, and two references printed beside them.

**The scored quantity** is a paired difference of revenue between two arms on one world's scored
day: the same requests, riders and fleet, the factors alone differing. It is not a regret. No exact
oracle exists, since the fleet's dynamics have no closed form, and two references are printed
beside the differences instead, each under its label:

* ``reference``: the informed reference arm, a stated rule and not an optimum; an arm can beat it.
* ``best-of-arms``: on each day, the most revenue any of the six arms reached while meeting the
  guardrail, the arms' schedules being the simulator's search. The best arm reads 0 against it,
  and nothing says it is good.

**The guardrail.** An arm's day fails it where its accepted share is more than
:data:`causaldyn_bench.track_r.arms.MARGIN` under the status quo's on the same day. The failures
are counted beside the revenue, and a failed day is no candidate for ``best-of-arms``.

**The comparisons**: the CHC arm less the status quo, less ``predictive`` and less
``naive_causal``; and, for the pilot's checks, the reference less the status quo (does the plant
leave anything to win?) and less each of the two (does it separate a causal plan from a
predictive one?). Each prints its days, its mean and standard deviation in cents, and its mean in
units of ``delta``, 1 % of the status quo's mean revenue a day.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from causaldyn_bench.track_r.arms import ARMS, MARGIN

COMPARISONS = (("chc", "status_quo"), ("chc", "predictive"), ("chc", "naive_causal"))
CHECKS = (("reference", "status_quo"), ("reference", "predictive"), ("reference", "naive_causal"))
DELTA = 0.01  # the smallest effect of interest, as a share of the status quo's mean revenue a day
FOLDER = re.compile(r"w(?P<world>\d+)_d(?P<day>\d+)_(?P<arm>[a-z_]+)")

Key = tuple[int, int]  # a world and its scored day


@dataclass(frozen=True)
class Outcome:
    """One arm's simulated day: its revenue in cents, accepted riders and requests."""

    revenue: float
    accepted: int
    requests: int

    @property
    def share(self) -> float:
        return self.accepted / self.requests


def read_days(days: Path) -> dict[Key, dict[str, Outcome]]:
    """The arms' finished days under ``days``, by world and scored day; the logger's are skipped."""
    out: dict[Key, dict[str, Outcome]] = {}
    for meta_path in sorted(days.glob("*/meta.json")):
        match = FOLDER.fullmatch(meta_path.parent.name)
        if match is None or match["arm"] not in ARMS:
            continue
        meta = json.loads(meta_path.read_text())
        key = (int(match["world"]), int(match["day"]))
        out.setdefault(key, {})[match["arm"]] = Outcome(
            float(meta["fares_cents"]), int(meta["accepted"]), int(meta["requests"])
        )
    return out


def read_statuses(plans: Path) -> dict[Key, dict[str, str]]:
    """Each scored day's ``plans.json``: what each arm played, by world and day."""
    out: dict[Key, dict[str, str]] = {}
    for path in sorted(plans.glob("w*_d*/plans.json")):
        record = json.loads(path.read_text())
        out[(int(record["world"]), int(record["day"]))] = {
            arm: entry["status"] for arm, entry in record["arms"].items()
        }
    return out


def _difference(
    keys: list[Key], days: list[Mapping[str, Outcome]], first: str, second: str, delta: float
) -> dict:
    """The paired difference over the days, and over the worlds' means: a world's days share its
    log and so its arms' fits."""
    gaps = np.array([day[first].revenue - day[second].revenue for day in days])
    worlds = sorted({world for world, _ in keys})
    means = np.array([gaps[[w == world for w, _ in keys]].mean() for world in worlds])
    mean = float(gaps.mean()) if gaps.size else math.nan
    return {
        "first": first,
        "second": second,
        "days": int(gaps.size),
        "worlds": len(worlds),
        "mean_cents": mean,
        "sd_cents": float(gaps.std(ddof=1)) if gaps.size > 1 else math.nan,
        "sd_world_means_cents": float(means.std(ddof=1)) if means.size > 1 else math.nan,
        "mean_in_delta": mean / delta if delta > 0 else math.nan,
    }


def summarise(
    outcomes: Mapping[Key, Mapping[str, Outcome]], statuses: Mapping[Key, Mapping[str, str]]
) -> dict[str, Any]:
    """The comparisons, the references and each arm's record over the days every arm finished."""
    keys = sorted(key for key, arms in outcomes.items() if set(ARMS) <= set(arms))
    days = [outcomes[key] for key in keys]
    quo = np.array([day["status_quo"].revenue for day in days])
    delta = DELTA * float(quo.mean()) if quo.size else math.nan
    passed = {
        arm: [day[arm].share >= day["status_quo"].share - MARGIN for day in days] for arm in ARMS
    }
    best = [max(day[arm].revenue for arm in ARMS if passed[arm][i]) for i, day in enumerate(days)]
    arms: dict[str, Any] = {}
    for arm in ARMS:
        revenue = np.array([day[arm].revenue for day in days])
        played = [statuses.get(key, {}).get(arm, "unknown") for key in keys]
        arms[arm] = {
            "mean_revenue_cents": float(revenue.mean()) if revenue.size else math.nan,
            "mean_share": float(np.mean([day[arm].share for day in days])) if days else math.nan,
            "guardrail_failures": int(sum(not ok for ok in passed[arm])),
            "statuses": {status: played.count(status) for status in sorted(set(played))},
            "best_of_arms_days": int(sum(r == b for r, b in zip(revenue, best, strict=True))),
            "below_best_of_arms_cents": float(np.mean(np.array(best) - revenue))
            if days
            else math.nan,
        }
    return {
        "days": [list(key) for key in keys],
        "delta_cents": delta,
        "arms": arms,
        "comparisons": [_difference(keys, days, a, b, delta) for a, b in COMPARISONS],
        "checks": [_difference(keys, days, a, b, delta) for a, b in CHECKS],
    }


def markdown(summary: Mapping[str, Any]) -> str:
    """The summary as the tables a report prints."""
    lines = [
        f"Days every arm finished: {len(summary['days'])}. "
        f"delta, 1 % of the status quo's mean revenue a day: {summary['delta_cents']:.0f} cents.",
        "",
        "| arm | mean revenue (cents) | mean accepted share | guardrail failures | below "
        "best-of-arms (cents) | best-of-arms days | played |",
        "|---|---|---|---|---|---|---|",
    ]
    for arm, row in summary["arms"].items():
        label = " (reference)" if arm == "reference" else ""
        played = ", ".join(f"{status} {n}" for status, n in row["statuses"].items())
        lines.append(
            f"| {arm}{label} | {row['mean_revenue_cents']:.0f} | {row['mean_share']:.4f} | "
            f"{row['guardrail_failures']} | {row['below_best_of_arms_cents']:.0f} | "
            f"{row['best_of_arms_days']} | {played} |"
        )
    lines += [
        "",
        "| difference | days | worlds | mean (cents) | sd (cents) | sd of world means (cents) "
        "| mean / delta |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in [*summary["comparisons"], *summary["checks"]]:
        lines.append(
            f"| {row['first']} - {row['second']} | {row['days']} | {row['worlds']} | "
            f"{row['mean_cents']:.0f} | {row['sd_cents']:.0f} | {row['sd_world_means_cents']:.0f} "
            f"| {row['mean_in_delta']:+.2f} |"
        )
    return "\n".join(lines) + "\n"
