"""D pricing's oracle: the least expected cost any controller reaches on the true pricing plant.

``chc.research.benchmark.PricingTask`` scores each controller against its own one-step rule at the
true effect, on one noise path. That rule is not the best policy: it ignores the control weight.
The plant is linear with Gaussian noise and the cost quadratic, so the best policy open to a
controller that sees the state is the finite-horizon LQR policy, and its expected cost is the
Riccati value (``scripts/pricing_lqr.mac`` checks it in exact rationals, and against a direct
minimisation at two steps). The action box ``[u_lo, u_hi]`` only removes policies, so the Riccati
value bounds the box's optimum from below; the LQR policy itself leaves the box with probability
under :data:`TAIL` at every step (:func:`expected_cost` refuses otherwise), so the bound is reached.

Each controller is scored in expectation over noise paths: its rule ``u = clip((X - a x)/b_hat)``
keeps the state Gaussian while the clip binds with probability 0 or 1, so its expected cost is a
sum of first and second moments, exact to that tail. The regret, its expected cost less the
Riccati value, is then non-negative by construction, and an estimate's draw is the only thing a
seed moves: the scoring path no longer enters.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import numpy as np
from chc.causal import ConfoundedLinearSystem, estimate_control_effect
from chc.estimators import BackdoorOLS
from chc.research.benchmark import PricingTask

TAIL = 1e-12  # the probability, at any step, that the clip's branch is not the one taken

# the columns PricingTask's ``predictive-all`` regresses on besides the state and the action
_LOGGED = ("z", "w")

Policy = Callable[[int], tuple[float, float]]  # step -> (gain, offset): u = gain * x + offset


def riccati(task: PricingTask, system: ConfoundedLinearSystem) -> tuple[np.ndarray, np.ndarray]:
    """The LQR gains ``K_t`` and value matrices ``P_t`` over the state ``[x - X, 1]``: ``(N, 2)``
    and ``(N + 1, 2, 2)``, the optimal action ``u_t = -K_t [x_t - X, 1]``."""
    a, b, target = system.a, system.b_true, task.x_target
    plant = np.array([[a, target * (a - 1.0)], [0.0, 1.0]])
    push = np.array([[b], [0.0]])
    weight = np.diag([1.0, 0.0])
    value = weight
    values, gains = [value], []
    for _ in range(task.n_steps):
        scale = task.control_weight + float((push.T @ value @ push)[0, 0])
        gain = (push.T @ value @ plant) / scale
        value = weight + plant.T @ value @ plant - plant.T @ value @ push @ gain
        gains.append(gain.ravel())
        values.append(value)
    return np.array(gains[::-1]), np.array(values[::-1])


def optimal_cost(task: PricingTask, system: ConfoundedLinearSystem) -> float:
    """The least expected cost over all policies that see the state: the Riccati value."""
    _, values = riccati(task, system)
    start = np.array([task.x0 - task.x_target, 1.0])
    noise = system.noise_scale**2 * math.fsum(values[1:, 0, 0])
    return float(start @ values[0] @ start) + noise


def lqr_policy(task: PricingTask, system: ConfoundedLinearSystem) -> Policy:
    gains, _ = riccati(task, system)
    return lambda t: (-gains[t, 0], gains[t, 0] * task.x_target - gains[t, 1])


def rule_policy(system: ConfoundedLinearSystem, target: float, b_hat: float) -> Policy:
    """The controllers' one-step rule, ``u = (X - a x) / b_hat`` before the box."""
    return lambda t: (-system.a / b_hat, target / b_hat)


def _tails(mean: float, spread: float, lo: float, hi: float) -> tuple[float, float]:
    if spread == 0.0:
        return float(mean < lo), float(mean > hi)
    below = 0.5 * math.erfc((mean - lo) / (spread * math.sqrt(2.0)))
    above = 0.5 * math.erfc((hi - mean) / (spread * math.sqrt(2.0)))
    return below, above


def expected_cost(task: PricingTask, system: ConfoundedLinearSystem, policy: Policy) -> float:
    """The expected cost of ``u = clip(gain x + offset)`` on the true plant, by the state's mean and
    variance, which stay Gaussian while the clip's branch is certain.

    Raises:
        ValueError: at some step the clip's branch has probability between :data:`TAIL` and
            ``1 - TAIL``, where the state is no longer Gaussian.
    """
    a, b, noise = system.a, system.b_true, system.noise_scale**2
    target, weight, lo, hi = task.x_target, task.control_weight, task.u_lo, task.u_hi
    mean, var, cost = task.x0, 0.0, 0.0
    for t in range(task.n_steps):
        gain, offset = policy(t)
        cost += (mean - target) ** 2 + var
        action, spread = gain * mean + offset, abs(gain) * math.sqrt(var)
        below, above = _tails(action, spread, lo, hi)
        if below < TAIL and above < TAIL:
            cost += weight * (action**2 + gain**2 * var)
            mean, var = (a + b * gain) * mean + b * offset, (a + b * gain) ** 2 * var + noise
            continue
        edge = lo if below > 1.0 - TAIL else hi if above > 1.0 - TAIL else None
        if edge is None:
            msg = f"step {t}: the box binds with probability {below + above}, neither 0 nor 1"
            raise ValueError(msg)
        cost += weight * edge**2
        mean, var = a * mean + b * edge, a**2 * var + noise
    return cost + (mean - target) ** 2 + var


def estimates(task: PricingTask, system: ConfoundedLinearSystem, seed: int) -> dict[str, float]:
    """Each controller's effect, read off the log drawn at ``seed`` as ``PricingTask.run`` reads
    it: ``true-effect-rule`` is the rule at the true effect, the row the task called its oracle."""
    data = system.sample(task.n_data, jax.random.key(seed))
    return {
        "true-effect-rule": system.b_true,
        "causal-CHC": float(BackdoorOLS().estimate(data, covariates=("x", "z")).effect),
        "predictive-omitted": float(estimate_control_effect(data, adjust_for=())),
        "predictive-all": float(estimate_control_effect(data, adjust_for=_LOGGED)),
    }


def pricing_regrets(seed: int, task: PricingTask | None = None) -> dict[str, float]:
    """Each controller's expected cost less the optimum, on the log drawn at ``seed``; ``oracle``
    is the LQR policy's, the optimum reached, 0 to rounding."""
    task = task or PricingTask()
    system = ConfoundedLinearSystem(kappa=task.kappa)
    best = optimal_cost(task, system)
    policies = {"oracle": lqr_policy(task, system)} | {
        name: rule_policy(system, task.x_target, b_hat)
        for name, b_hat in estimates(task, system, seed).items()
    }
    return {name: expected_cost(task, system, policy) - best for name, policy in policies.items()}
