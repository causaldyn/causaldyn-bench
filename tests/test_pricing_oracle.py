"""D pricing's oracle is the optimum: the Riccati value is Maxima's in exact rationals, the LQR
policy reaches it, every controller's expected cost is what simulation reads, and no regret on the
committed board falls below it."""

import json
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chc.causal import ConfoundedLinearSystem
from chc.research.benchmark import PricingTask
from chc.research.flagship import closed_loop

from causaldyn_bench.pricing_oracle import (
    estimates,
    expected_cost,
    lqr_policy,
    optimal_cost,
    pricing_regrets,
    rule_policy,
)
from causaldyn_bench.tracks import EVAL_STREAM

ROOT = Path(__file__).resolve().parents[1]
TASK = PricingTask()
SYSTEM = ConfoundedLinearSystem(kappa=TASK.kappa)


def test_the_optimum_is_maximas_riccati_value() -> None:
    """``scripts/pricing_lqr.mac``: at two steps the Riccati value equals the minimum over affine
    policies, 840658817/206565200; at the task's 30 steps it is 4.62969736405653516809 and the
    one-step rule at the true effect costs 1.02763594346483190550e-3 more."""
    two = float(Fraction(840658817, 206565200))
    assert optimal_cost(replace(TASK, n_steps=2), SYSTEM) == pytest.approx(two, rel=1e-14)
    best = optimal_cost(TASK, SYSTEM)
    assert best == pytest.approx(4.62969736405653516809, rel=1e-14)
    rule = expected_cost(TASK, SYSTEM, rule_policy(SYSTEM, TASK.x_target, SYSTEM.b_true))
    assert rule - best == pytest.approx(1.02763594346483190550e-3, rel=1e-9)


def test_the_lqr_policy_reaches_the_optimum_inside_the_box() -> None:
    """Its expected cost by moments is the Riccati value, so the box never binds on it and the
    box's optimum, bounded below by the Riccati value, is reached."""
    reached = expected_cost(TASK, SYSTEM, lqr_policy(TASK, SYSTEM))
    assert reached == pytest.approx(optimal_cost(TASK, SYSTEM), abs=1e-12)


def _simulated(b_hat: float, paths: int, seed: int) -> tuple[float, float]:
    """The rule at ``b_hat`` on the true plant, ``paths`` noise paths: mean cost and its error."""
    noise = SYSTEM.noise_scale * np.random.default_rng(seed).standard_normal((paths, TASK.n_steps))
    x = np.full(paths, TASK.x0)
    cost = np.zeros(paths)
    for t in range(TASK.n_steps):
        u = np.clip((TASK.x_target - SYSTEM.a * x) / b_hat, TASK.u_lo, TASK.u_hi)
        cost += (x - TASK.x_target) ** 2 + TASK.control_weight * u**2
        x = SYSTEM.a * x + SYSTEM.b_true * u + noise[:, t]
    cost += (x - TASK.x_target) ** 2
    return float(cost.mean()), float(cost.std(ddof=1) / np.sqrt(paths))


@pytest.mark.parametrize("b_hat", [1.0, 1.02, 0.95, -0.2])
def test_an_expected_cost_is_what_simulation_reads(b_hat: float) -> None:
    """Within four standard errors over 200 000 paths, a clipped rule (``-0.2``, the sign the
    omitted confounder gives) included."""
    exact = expected_cost(TASK, SYSTEM, rule_policy(SYSTEM, TASK.x_target, b_hat))
    mean, error = _simulated(b_hat, 200_000, 20261209)
    assert abs(mean - exact) < 4.0 * error


def test_the_estimates_are_the_ones_the_task_scores() -> None:
    """On one noise path the bench's estimates give each controller the cost
    ``PricingTask.run`` gives it, so the arms scored here are the task's."""
    seed = 3
    ran = {r.controller: r.cost for r in TASK.run(seed_data=seed, seed_eval=EVAL_STREAM + seed)}
    key = jax.random.key(EVAL_STREAM + seed)
    for name, b_hat in estimates(TASK, SYSTEM, seed).items():
        xs, us = closed_loop(
            SYSTEM,
            b_hat,
            jnp.asarray(TASK.x0),
            TASK.x_target,
            TASK.n_steps,
            TASK.u_lo,
            TASK.u_hi,
            key,
        )
        cost = float(np.sum((xs - TASK.x_target) ** 2) + TASK.control_weight * np.sum(us**2))
        task_name = "oracle" if name == "true-effect-rule" else name
        assert cost == pytest.approx(ran[task_name], rel=1e-6), name


def test_no_controller_beats_the_optimum() -> None:
    regrets = pricing_regrets(0)
    assert abs(regrets.pop("oracle")) < 1e-12
    assert all(regret > 0.0 for regret in regrets.values())


def test_the_committed_board_reads_no_pricing_regret_below_zero() -> None:
    """At every frozen seed and in the mean, each pricing arm's regret is at least 0: the oracle
    is the optimum in expectation and the arms are scored in expectation."""
    rows = json.loads((ROOT / "results" / "leaderboard.json").read_text())
    pricing = [row for row in rows if row["method"].startswith("pricing/")]
    assert len(pricing) == 5
    for row in pricing:
        assert row["oracle"] == "exact"
        assert row["value"] >= 0.0 and min(row["values"]) >= 0.0, row["method"]
