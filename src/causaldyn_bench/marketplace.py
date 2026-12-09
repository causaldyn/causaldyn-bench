"""Track H: offline causal control under equilibrium interference (the marketplace moat).

Learn an incentive policy from *confounded, switchback-logged* marketplace data where the logging
policy chased demand (so demand confounds treatment and outcome) and drivers are mobile (SUTVA fails
through a shared congestion equilibrium -- incentivising a zone cannibalises its neighbours). The
method lives in ``chc.marketplace`` (grounded in Munro-Wager-Xu market equilibrium, shared-state DML
arXiv:2504.08836, pessimism-as-DR-MDP); this track scores it.

The leaderboard scores one market, ``SharedStateMarket(seed=0)``. ``python -m
causaldyn_bench.marketplace`` (``just track-h``) scores it with seeds 1-29 into
``results/track_h_markets_v4.{md,json}``, and again under ``JAX_ENABLE_X64=1``, where each seed
draws another market, into ``results/track_h_markets_v4_x64.{md,json}``, against the exact oracle.
Version 4 scores version 3's four planners on causal-hybrid-control 1.5.0. Equilibrium-CHC expected,
the same planner as equilibrium-CHC through the same fitted equilibrium with
``objective="expected"``, which maximises the fit's expected completions under its own uncertainty,
has the least regret on all 60 markets and wins 0.92-1.00 of the oracle's lift over doing nothing, a
median of 0.997 and 0.971 at the two precisions. The tilted planner, equilibrium-CHC, has less
regret than both SUTVA planners on all 60 too and wins 0.69-1.00, a median of 0.951 and 0.955. The
predictive (MOPO) and naive-causal planners assume SUTVA and leave large regret: the naive one wins
a median of 0.28 and 0.35 of the lift at the two precisions, at most 0.80, and the predictive one
0.04 and 0.00, at most 0.35; the naive one realises less than doing nothing on 8 and 7 of the 30
markets, the predictive one on 13 and 15. :func:`marketplace_report` reads what the logs'
confounding does to the responses the two plan on. Version 3,
``results/track_h_markets_v3{,_x64}.{md,json}``, scored the same planners on
causal-hybrid-control 0.23.0, whose tilted ascent started from the even split alone: it won a median
of 0.92 at both precisions, and on float32 market 18 it stopped short on the fitted equilibrium at
0.735 of the lift, below the naive-causal plan's 0.805. Version 2,
``results/track_h_markets_v2{,_x64}.{md,json}``, scored the three other planners on
causal-hybrid-control 0.22.0, and every reading it shares with version 3 is identical. Version 1,
``results/track_h_markets{,_x64}.{md,json}``, scored them on 0.21.0 against a 2500-step ascent of
the oracle's, which fell short of the exact optimum on 30 of the 60.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from chc.marketplace import (
    SharedStateMarket,
    calibrate_naive_causal,
    calibrate_predictive,
    calibrate_shared_state,
    fit_equilibrium,
    interference_bias,
    pessimistic_equilibrium_allocation,
    sutva_allocation,
)

from causaldyn_bench.tracks import TrackResult

TRACK = "H-marketplace"
SEEDS = tuple(range(30))
BLOCKS = 400
VERSION = 4
# a run's file name, by x64: version 4's, version 3's planners on causal-hybrid-control 1.5.0
NAMES = {False: "track_h_markets_v4", True: "track_h_markets_v4_x64"}
# version 3's, which added the expected-completions planner, on causal-hybrid-control 0.23.0
V3_NAMES = {False: "track_h_markets_v3", True: "track_h_markets_v3_x64"}
# version 2's, scored on causal-hybrid-control 0.22.0 against the exact oracle
V2_NAMES = {False: "track_h_markets_v2", True: "track_h_markets_v2_x64"}
# version 1's, scored on causal-hybrid-control 0.21.0 against a 2500-step ascent of the oracle's
V1_NAMES = {False: "track_h_markets", True: "track_h_markets_x64"}
# Two planners' regrets closer than this are counted as a tie: half the last digit the tables quote,
# far above either precision's rounding of a market's completions.
TIE = 5e-4
# each planner's name on the leaderboard, and the prefix of its keys in a report
PLANNERS = {
    "predictive-MOPO": "predictive",
    "naive-causal": "naive",
    "equilibrium-CHC": "chc",
    "equilibrium-CHC expected": "chc_expected",
}


def _allocations(market: SharedStateMarket, logs: dict, radius: float = 1.0) -> dict:
    """The four offline planners' allocations from the same confounded logs. The two
    equilibrium-CHC planners plan through the same fitted equilibrium: one maximises its
    completions plus the response's pessimism tilt, the other its expected completions under the
    fit's own uncertainty, ``objective="expected"``."""
    equilibrium = fit_equilibrium(logs)
    return {
        "predictive-MOPO": sutva_allocation(market, calibrate_predictive(logs), radius),
        "naive-causal": sutva_allocation(market, calibrate_naive_causal(logs), radius),
        "equilibrium-CHC": pessimistic_equilibrium_allocation(
            market,
            calibrate_shared_state(logs),
            radius=radius,
            equilibrium=equilibrium,
            objective="tilted",
        ),
        "equilibrium-CHC expected": pessimistic_equilibrium_allocation(
            market, None, equilibrium=equilibrium, objective="expected"
        ),
    }


def chase(market: SharedStateMarket, demand: jax.Array, total: jax.Array) -> jax.Array:
    """The logging policy of :meth:`SharedStateMarket.generate_logs`: each block's total incentive
    ``total``, shape ``(n_blocks, 1)``, split across the zones by a softmax of the demand it
    chases, ``(n_blocks, n_zones)``."""
    return total * jax.nn.softmax(market.confounding * demand, axis=-1)


def rerun(market: SharedStateMarket, logs: dict, u: jax.Array) -> dict[str, jax.Array]:
    """The logged blocks under the incentives ``u``: each block keeps its demand, the
    attractiveness that moves with it and its completions noise, and its drivers settle anew. The
    shared exposure aggregate is the new incentives' total, as the logs record it."""
    base_demand, base_attract = market._base()
    attract = base_attract * logs["demand"] / base_demand
    settle = jax.vmap(market._equilibrium)
    noise = logs["y"] - jnp.minimum(logs["demand"], settle(attract, logs["u"]))
    y = jnp.minimum(logs["demand"], settle(attract, u)) + noise
    aggregate = jnp.broadcast_to(jnp.sum(u, axis=1, keepdims=True), u.shape)
    return {"u": u, "demand": logs["demand"], "aggregate": aggregate, "y": y}


def _completely_adjusted(market: SharedStateMarket, logs: dict, order: np.ndarray) -> jax.Array:
    """Each zone's naive-causal slope on the logged blocks rerun with that zone's incentive chasing
    its own logged demand and, in every other zone, the demand of the block ``order`` puts in its
    place. Its own demand is then the zone's only confounder, and adjusting for it is complete."""
    total = logs["aggregate"][:, :1]
    slopes = []
    for zone in range(market.n_zones):
        chased = logs["demand"][order].at[:, zone].set(logs["demand"][:, zone])
        rerun_logs = rerun(market, logs, chase(market, chased, total))
        slopes.append(calibrate_naive_causal(rerun_logs).marginal[zone])
    return jnp.stack(slopes)


def _correlation(a: jax.Array, b: jax.Array) -> float:
    return float(jnp.corrcoef(a, b)[0, 1])


def marketplace_report(seed: int = 0, n_blocks: int = BLOCKS) -> dict[str, float]:
    """One market: the confounding in the calibrated responses, and each planner's realised lift,
    regret and the naive planner's interference over-count, against the no-incentive baseline and
    the oracle.

    The confounding is read against references the logs cannot give, built from the market. The
    *randomised twin* reruns the logged blocks with each block's incentives another block's (a
    fixed permutation), so the incentives no longer follow the block's demand, and reads it with
    the naive-causal regression. ``predictive_confounding_bias`` and ``naive_confounding_bias`` are
    the predictive and the naive-causal response's mean excess over the twin's, across the zones:
    how far the logging policy's chase of demand moves each. ``naive_cross_zone_confounding`` is the
    naive-causal response's mean excess over the slope its regression reads where adjusting each
    zone for its own demand is complete (:func:`_completely_adjusted`): the confounding that runs
    through the other zones' demand, which the logging policy also chases.
    ``chc_confounding_bias`` is equilibrium-CHC's response, adjusted for each zone's own demand and
    the block's total incentive, less its own regression on the twin. At a fixed total and own
    demand a zone's incentive moves only with the other zones' demand, so holding the total takes
    out the randomised budget and keeps the confounding; the planner reads the response only
    through its pessimism tilt.

    ``randomised_demand_corr`` and ``naive_demand_corr`` are the twin's and the naive-causal
    response's correlation with the zones' base demand. The first is why a correlation is no test
    of de-confounding here: with the confounding removed, the response still follows demand.
    """
    market = SharedStateMarket(seed=seed)
    demand, _ = market._base()
    logs = market.generate_logs(n_blocks, jax.random.key(seed + 1))
    base = market.value(jnp.zeros(market.n_zones))
    oracle = market.value(market.oracle_allocation())
    allocations = _allocations(market, logs)
    values = {name: market.value(u) for name, u in allocations.items()}
    predictive, naive = calibrate_predictive(logs), calibrate_naive_causal(logs)
    shared = calibrate_shared_state(logs)
    order = np.random.default_rng(seed).permutation(n_blocks)
    twin = rerun(market, logs, logs["u"][order])
    randomised = calibrate_naive_causal(twin).marginal
    complete = _completely_adjusted(market, logs, order)
    return {
        "oracle_lift": oracle - base,
        "predictive_confounding_bias": float(jnp.mean(predictive.marginal - randomised)),
        "naive_confounding_bias": float(jnp.mean(naive.marginal - randomised)),
        "naive_cross_zone_confounding": float(jnp.mean(naive.marginal - complete)),
        "chc_confounding_bias": float(
            jnp.mean(shared.marginal - calibrate_shared_state(twin).marginal)
        ),
        "randomised_demand_corr": _correlation(randomised, demand),
        "naive_demand_corr": _correlation(naive.marginal, demand),
        **{f"{key}_realised_lift": values[name] - base for name, key in PLANNERS.items()},
        **{f"{key}_regret": oracle - values[name] for name, key in PLANNERS.items()},
        "naive_interference_overcount": interference_bias(
            market, naive, allocations["naive-causal"]
        ),
    }


def track_marketplace(seed: int = 0, n_blocks: int = BLOCKS) -> list[TrackResult]:
    """Score realised-completions regret vs the equilibrium-aware oracle for each planner."""
    report = marketplace_report(seed, n_blocks)
    return [
        TrackResult(TRACK, name, "regret", report[f"{key}_regret"])
        for name, key in PLANNERS.items()
    ]


def readings(report: dict[str, float]) -> dict[str, float]:
    """A report's readings the 30-market tables summarise: the lifts as shares of the oracle's,
    the naive-causal bias as a share of the predictive one, and the rest as reported. A report of
    version 1 or 2 carries no expected-completions planner, and reads none."""
    lift = report["oracle_lift"]
    planners = [key for key in PLANNERS.values() if f"{key}_regret" in report]
    return {
        **{f"{key}_share": report[f"{key}_realised_lift"] / lift for key in planners},
        **{f"{key}_regret": report[f"{key}_regret"] for key in planners},
        "predictive_confounding_bias": report["predictive_confounding_bias"],
        "naive_confounding_bias": report["naive_confounding_bias"],
        "naive_kept_share": report["naive_confounding_bias"]
        / report["predictive_confounding_bias"],
        "naive_cross_zone_confounding": report["naive_cross_zone_confounding"],
        "chc_confounding_bias": report["chc_confounding_bias"],
        "randomised_demand_corr": report["randomised_demand_corr"],
        "naive_demand_corr": report["naive_demand_corr"],
        "naive_interference_overcount": report["naive_interference_overcount"],
        "oracle_lift": lift,
    }


LABELS = {
    "chc_expected_share": "equilibrium-CHC expected's share of the oracle's lift",
    "chc_share": "equilibrium-CHC's share of the oracle's lift",
    "naive_share": "naive-causal's share of the oracle's lift",
    "predictive_share": "predictive-MOPO's share of the oracle's lift",
    "chc_expected_regret": "equilibrium-CHC expected's regret",
    "chc_regret": "equilibrium-CHC's regret",
    "naive_regret": "naive-causal's regret",
    "predictive_regret": "predictive-MOPO's regret",
    "predictive_confounding_bias": "predictive response less the randomised twin's",
    "naive_confounding_bias": "naive-causal response less the randomised twin's",
    "naive_kept_share": "naive-causal bias as a share of the predictive one",
    "naive_cross_zone_confounding": "naive-causal response less the completely adjusted one",
    "chc_confounding_bias": "equilibrium-CHC's response less its own on the randomised twin",
    "randomised_demand_corr": "randomised twin's response, correlation with demand",
    "naive_demand_corr": "naive-causal response, correlation with demand",
    "naive_interference_overcount": "naive-causal interference over-count",
    "oracle_lift": "oracle's lift over doing nothing",
}


def summary(values: Sequence[float]) -> dict[str, float]:
    """Quantiles, mean and sample SD of one reading over the markets."""
    a = np.asarray(values, dtype=float)
    q25, median, q75 = np.quantile(a, [0.25, 0.5, 0.75])
    return {
        "min": float(a.min()),
        "q25": float(q25),
        "median": float(median),
        "q75": float(q75),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)),
    }


def counts(markets: Sequence[dict[str, Any]]) -> dict[str, int]:
    """The orderings and signs the prose quotes, as counts of markets."""
    read = [readings(m["report"]) for m in markets]
    expected = (
        {
            "chc_expected_least_regret": sum(
                r["chc_expected_regret"] < min(r["naive_regret"], r["predictive_regret"])
                for r in read
            ),
            "chc_expected_below_chc": sum(
                r["chc_expected_regret"] < r["chc_regret"] - TIE for r in read
            ),
            "chc_expected_above_chc": sum(
                r["chc_expected_regret"] > r["chc_regret"] + TIE for r in read
            ),
        }
        if all("chc_expected_regret" in r for r in read)
        else {}
    )
    return {
        "markets": len(read),
        "chc_least_regret": sum(
            r["chc_regret"] < min(r["naive_regret"], r["predictive_regret"]) for r in read
        ),
        **expected,
        "predictive_confounding_bias_positive": sum(
            r["predictive_confounding_bias"] > 0.0 for r in read
        ),
        "naive_bias_below_predictive": sum(
            r["naive_confounding_bias"] < r["predictive_confounding_bias"] for r in read
        ),
        "naive_confounding_bias_positive": sum(r["naive_confounding_bias"] > 0.0 for r in read),
        "naive_cross_zone_confounding_positive": sum(
            r["naive_cross_zone_confounding"] > 0.0 for r in read
        ),
        "chc_bias_above_naive": sum(
            r["chc_confounding_bias"] > r["naive_confounding_bias"] for r in read
        ),
        "naive_interference_overcount_positive": sum(
            r["naive_interference_overcount"] > 0.0 for r in read
        ),
        "naive_below_doing_nothing": sum(r["naive_share"] < 0.0 for r in read),
        "predictive_below_doing_nothing": sum(r["predictive_share"] < 0.0 for r in read),
    }


def record(markets: Sequence[dict[str, Any]], n_blocks: int, x64: bool, chc: str) -> dict[str, Any]:
    """A run: its markets' reports, and the summary and counts they read, under version ``chc``
    of causal-hybrid-control."""
    read = [readings(m["report"]) for m in markets]
    return {
        "track": TRACK,
        "version": VERSION,
        "chc": chc,
        "x64": x64,
        "blocks": n_blocks,
        "oracle": "exact",
        "twin": "numpy default_rng(seed).permutation(blocks)",
        "summary": {key: summary([r[key] for r in read]) for key in LABELS if key in read[0]},
        "counts": counts(markets),
        "markets": list(markets),
    }


def _markdown(result: dict[str, Any]) -> str:
    c = result["counts"]
    n = c["markets"]
    other = NAMES[not result["x64"]]
    precision = "float64, under `JAX_ENABLE_X64=1`" if result["x64"] else "float32, JAX's default"
    seed0 = next((m["report"] for m in result["markets"] if m["seed"] == 0), None)
    if result["x64"]:
        leaderboard = " The leaderboard, in float32, scores the other run's seed 0."
    elif seed0 is not None:
        leaderboard = (
            " The leaderboard scores seed 0, one of these: equilibrium-CHC expected's regret on it "
            f"reads {seed0['chc_expected_regret']:.4f}, equilibrium-CHC's "
            f"{seed0['chc_regret']:.4f}, naive-causal's {seed0['naive_regret']:.4f} and "
            f"predictive-MOPO's {seed0['predictive_regret']:.4f}."
        )
    else:
        leaderboard = ""
    lines = [
        f"# Track H over {n} markets, version {result['version']}",
        "",
        f"`SharedStateMarket(seed=s)` for {n} seeds, each scored on {result['blocks']} logged "
        f"blocks drawn from `jax.random.key(s + 1)`, in {precision}, on causal-hybrid-control "
        f"{result['chc']} (`causaldyn_bench.marketplace`, `just track-h`). The other precision is "
        f"`{other}.md`: a seed draws another market there, so the two runs are {2 * n} markets."
        + leaderboard,
        "",
        "A planner's share is its lift over doing nothing as a share of the oracle's, its regret "
        "the oracle's completions less its own. The oracle is the exact optimum "
        "(`SharedStateMarket.oracle_allocation()`, `chc.games.exact_congestion_allocation`), so "
        "no plan passes it by more than the equilibrium solve's tolerance. The naive-causal "
        "planner's interference over-count is the lift its per-zone response predicts for its "
        "allocation less the lift the market realises.",
        "",
        "The two equilibrium-CHC planners plan through the same equilibrium, fitted to the logs. "
        "Equilibrium-CHC maximises the fit's completions plus the shared-state response's "
        'pessimism tilt (`objective="tilted"`, `pessimistic_equilibrium_allocation`\'s default '
        'before the library\'s 1.3.0). Equilibrium-CHC expected (`objective="expected"`) '
        "maximises the fit's expected completions under its own uncertainty, the fit's sandwich "
        "covariance and its planning demand's; it reads no response. Each objective is ascended "
        "600 steps from the even split and from the fitted game's exact optimum, and the plan "
        "better on it is kept.",
        "",
        f"Version 3, `{V3_NAMES[result['x64']]}.md`, scored the same planners on the same markets "
        "on causal-hybrid-control 0.23.0. Every reading no ascent ends is version 3's: to the bit "
        "in float32, and in float64 to 3.2e-14, by which the library's 0.24.1 moved the exact "
        "oracle when it bisected the level without the budget in its scale. From the library's "
        "1.2.0 the tilted objective is ascended from the fitted game's exact optimum too, where "
        "version 3 ascended it from the even split alone, so equilibrium-CHC's plans moved: its "
        "mean share of the oracle's lift rose from 0.907 to 0.941 in float32 and from 0.900 to "
        "0.948 in float64. By more than 5e-4 of the lift it rose on 11 and 17 markets and fell on "
        "2 and 3, by up to 0.058 and 0.079, each time to a plan better on its own objective, and "
        "on float32 market 18, where the ascent had stopped at 0.735 below the naive-causal "
        "plan's 0.805, it wins 0.978. "
        "Equilibrium-CHC expected's plans moved by at most 2e-4 rides, 8e-5 of the oracle's "
        "lift, since the library's 1.3.0 reads the drivers' Jacobians at the best response's "
        "shares. Version 3 is reproducible from this repository at `f386767` beside the library "
        "at `v0.23.0`.",
        "",
        f"Version 2, `{V2_NAMES[result['x64']]}.md`, scored the same markets on "
        "causal-hybrid-control 0.22.0 against the exact oracle, without the expected planner, "
        "which that version did not have; every reading it shares with this version is computed "
        "the same way. Version 2 is reproducible from this repository at `c2dce11` beside the "
        "library at `v0.22.0`.",
        "",
        f"Version 1, `{V1_NAMES[result['x64']]}.md`, scored the same markets on "
        "causal-hybrid-control 0.21.0 against a 2500-step ascent of the oracle's and through an "
        "equilibrium fit that stopped short of convergence. The ascent fell short of the exact "
        "optimum on 13 of the 30 float32 markets, by up to 0.303 rides, and on 17 of the 30 "
        "float64 ones, by up to 0.215. Version 1 is reproducible from this repository at "
        "`cd43c6d` beside the library at `v0.21.0`.",
        "",
        "The confounding is read against two reruns of the logged blocks, which no log gives: each "
        "block keeps its demand, the attractiveness that moves with it and its completions noise, "
        "and its drivers settle anew under other incentives. In the *randomised twin* each block "
        "takes another block's incentives (`numpy.random.default_rng(s).permutation`), which no "
        "longer follow its demand; the naive-causal regression on it is the reference, and a "
        "response's bias is its mean over the zones less the reference's. In the *complete "
        "adjustment* a zone's incentive chases its own logged demand and, in every other zone, the "
        "permuted block's, so its own demand is its only confounder and adjusting for it is "
        "complete. The logging policy splits one budget by a softmax of every zone's demand, so "
        "the per-zone adjustment cannot block the other zones' demand, which moves a zone's "
        "incentive and draws its drivers: the naive-causal response's excess over the complete "
        "adjustment is that confounding. Equilibrium-CHC's response, adjusted for each zone's own "
        "demand and the block's total incentive, is read against its own regression on the twin: "
        "at a fixed total and own demand a zone's incentive moves only with the other zones' "
        "demand, so holding the total takes out the randomised budget and keeps the confounding. "
        "The planner reads that response only through its pessimism tilt. A response's correlation "
        "with the zones' demand is no test of de-confounding: the randomised twin's response "
        "follows demand too.",
        "",
        "| reading | min | 25% | median | 75% | max | mean | SD |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for key, label in LABELS.items():
        s = result["summary"][key]
        lines.append(
            f"| {label} | {s['min']:.3f} | {s['q25']:.3f} | {s['median']:.3f} | {s['q75']:.3f} "
            f"| {s['max']:.3f} | {s['mean']:.3f} | {s['sd']:.3f} |"
        )
    lines += [
        "",
        "- Against the two SUTVA planners, equilibrium-CHC expected has the least regret on "
        f"{c['chc_expected_least_regret']} of the {n} markets and equilibrium-CHC on "
        f"{c['chc_least_regret']}. Equilibrium-CHC expected leaves less regret than "
        f"equilibrium-CHC on {c['chc_expected_below_chc']}, more on "
        f"{c['chc_expected_above_chc']} and the same, to within {TIE:g}, on the rest.",
        "- The predictive response exceeds the randomised twin's on "
        f"{c['predictive_confounding_bias_positive']}. The naive-causal response exceeds it on "
        f"{c['naive_confounding_bias_positive']}, by less than the predictive one on "
        f"{c['naive_bias_below_predictive']}, and exceeds the complete adjustment on "
        f"{c['naive_cross_zone_confounding_positive']}. Equilibrium-CHC's response exceeds its "
        f"own on the twin by more than the naive-causal one does on {c['chc_bias_above_naive']}.",
        "- The naive-causal planner predicts more lift than it realises on "
        f"{c['naive_interference_overcount_positive']}, and realises less than doing nothing on "
        f"{c['naive_below_doing_nothing']}; the predictive planner on "
        f"{c['predictive_below_doing_nothing']}.",
        "",
        "`tests/test_marketplace.py` asserts on seeds 0-2 the orderings and signs above that hold "
        "on every market of the two runs, and the equilibrium-CHC planners' least regret, which "
        "holds on the markets counted above, and bounds at the markets' mean less or plus three "
        "SDs, at whichever precision reads wider, rounded outward to two decimals.",
    ]
    return "\n".join(lines) + "\n"


def _leaderboard_chc(results: Path, seeds: Sequence[int]) -> str | None:
    """The causal-hybrid-control version the leaderboard's per-seed runs scored ``seeds`` on, as
    their files record it; ``None`` when a seed's run is not there to read.

    Raises:
        ValueError: the runs record more than one version.
    """
    paths = [results / "leaderboard_runs" / f"seed-{seed}.json" for seed in seeds]
    if not all(path.exists() for path in paths):
        return None
    versions = sorted({json.loads(path.read_text())["chc"] for path in paths})
    if len(versions) != 1:
        msg = f"the leaderboard's runs scored on causal-hybrid-control {versions}, not one version"
        raise ValueError(msg)
    return versions[0]


def leaderboard_note(results: Path = Path("results"), seeds: Sequence[int] = (0,)) -> str | None:
    """The leaderboard's paragraph under Track H: where its markets, ``seeds`` in float32, sit
    among the committed runs' markets. ``None`` when a run is not there to read. The version the
    rows rescore the markets on is the one the per-seed runs record, not the one installed.

    Raises:
        ValueError: a seed is not among the float32 run's markets, or the per-seed runs record
            more than one causal-hybrid-control version.
    """
    paths = [results / f"{NAMES[x64]}.json" for x64 in (False, True)]
    if not all(path.exists() for path in paths):
        return None
    run, run_x64 = (json.loads(path.read_text()) for path in paths)
    n = run["counts"]["markets"]
    regrets = {
        key: [m["report"][f"{key}_regret"] for m in run["markets"]] for key in PLANNERS.values()
    }
    scored = [m["seed"] for m in run["markets"]]
    missing = sorted(set(seeds) - set(scored))
    if missing:
        msg = f"seeds {missing} are not among the markets of results/{NAMES[False]}.json"
        raise ValueError(msg)
    if len(seeds) == 1:
        one = scored.index(seeds[0])
        largest = all(regrets[key][one] == max(regrets[key]) for key in ("naive", "predictive"))
        where = (
            ", and the one of them on which both SUTVA planners leave their largest regret"
            if largest
            else ""
        )
        markets = f"The market is `SharedStateMarket(seed={seeds[0]})`, one of the {n}"
    else:
        rescored = _leaderboard_chc(results, seeds)
        if rescored is None:
            return None
        where = (
            ". **Not fresh:** that report published these markets before the leaderboard's seeds "
            f"were frozen, scored on causal-hybrid-control {run['chc']}; the rows above rescore "
            f"them on causal-hybrid-control {rescored}"
        )
        markets = (
            f"The markets are `SharedStateMarket(seed=s)` at the leaderboard's {len(seeds)} seeds, "
            f"{len(seeds)} of the {n}"
        )

    def on(counts: dict[str, int], key: str = "chc") -> str:
        least = counts[f"{key}_least_regret"]
        return "every one" if least == counts["markets"] else f"{least} of them"

    def both(counts: dict[str, int]) -> str:
        return (
            f"equilibrium-CHC expected has less regret than both SUTVA planners on "
            f"{on(counts, 'chc_expected')}, and equilibrium-CHC on {on(counts)}"
        )

    spans = ", ".join(
        f"{name} from {min(regrets[key]):.3f} to {max(regrets[key]):.3f} "
        f"(median {float(np.median(regrets[key])):.3f})"
        for name, key in reversed(PLANNERS.items())
    )
    return (
        f"{markets} that "
        f"`results/{NAMES[False]}.md` scores in float32 (`just track-h`){where}. Over the {n}, "
        f"{both(run['counts'])}; the regrets run {spans}. On {run_x64['counts']['markets']} "
        f"markets drawn under `JAX_ENABLE_X64=1` (`results/{NAMES[True]}.md`) "
        f"{both(run_x64['counts'])}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    x64 = bool(jnp.zeros(()).dtype == jnp.float64)
    markets = []
    for seed in args.seeds:
        markets.append({"seed": seed, "report": marketplace_report(seed, args.blocks)})
        print(f"seed {seed}: {json.dumps(markets[-1]['report'])}", flush=True)
    result = record(markets, args.blocks, x64, importlib.metadata.version("causal-hybrid-control"))
    name = NAMES[x64]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{name}.md").write_text(_markdown(result))
    (args.out / f"{name}.json").write_text(json.dumps(result, indent=1) + "\n")
    print(f"written to {args.out}/{name}.md and {args.out}/{name}.json")


if __name__ == "__main__":
    main()
