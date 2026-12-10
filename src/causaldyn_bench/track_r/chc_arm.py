"""Track R's CHC arm: the riders' response fitted on the logger's draws as instruments, planned by
the library's economic planner under the box and the day's guardrail, and played only where the
planner certifies the plan.

**The response.** Every zone shares one fleet, so a zone's riders answer its own factor and the
fleet's price level, now and a period before: a higher price elsewhere prices riders out and leaves
vehicles free, and a ride taken now holds its vehicle into the next period. Over every zone ``z``,
period ``k`` and logging day,

    accepted = requests (a_z + b (f_kz - 1) + c0 (P_k - 1) + c1 (P_(k-1) - 1)),

where ``P_k = sum_z r_kz f_kz / sum_z r_kz`` is the fleet's price level, the day's factors weighted
by its requests ``r``, 1 in a period without one, and the last term is absent in the first period.
A zone without requests moves no rider, so it moves the level no more than it moves its own riders.
Every term carries the cell's own requests, which no price moves: demand arrives whatever it is
offered. Two-stage least squares estimates the coefficients, just identified: the instruments are
the zone columns, the logger's draw for ``f``, and the level of the draws, ``sum_z r_kz d_kz /
sum_z r_kz``, now and a period before for ``P``, each times the requests. A draw is independent of
every other draw and of the cell's demand, so the response the plan uses is the one the factors
cause, not the one the status quo's rule left in the log: the rule raised the factor where demand
ran ahead of the fleet. One slope ``b`` serves every zone: a zone with a few requests a day reads a
slope of its own mostly from noise, and the planner refuses a value that rises in any price.

**The plan.** :func:`chc.economic.economic_plan` on the scored day, with the requests and the list
fare a rider pays as :func:`causaldyn_bench.track_r.arms.forecast` expects them: the revenue,
``BilinearValue`` with each cell's list fare on the diagonal of its lever-times-riders weight; the
response above on the requests expected, as an ``AffineResponse``; the guardrail, ``OutcomeSum`` on
the accepted riders with ``lower`` the logger's share less one point of the requests expected, and
no upper side; the box ``[0.6, 2]``. On this response the value is concave where ``b + c0`` is
negative and the period before's pull, ``c1``, is the smaller. A cell that expects no request moves
no rider on the response, so any factor there is as good as any other, and the plan keeps the one
the planner returns.

**When it plays the status quo.** A plan the certificate does not call ``certified``, refused
for a value not concave in the factors or uncertified for a gap or a violation above its tolerance,
is not played: the arm plays the status quo and the record keeps the certificate, as the scorecard
counts a failed fit. So does a guardrail the fitted response cannot meet anywhere in the box,
``infeasible``.

The library is used through its public names only: :mod:`chc.economic`, experimental.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from chc.economic import AffineResponse, BilinearValue, OutcomeSum, economic_plan

from causaldyn_bench.track_r.arms import SURGE, Forecast, Log, Plan, forecast
from causaldyn_bench.track_r.policies import BOX


@dataclass(frozen=True)
class Fit:
    """The response's coefficients, per request: ``levels`` ``(zones,)``, each zone's accepted
    share with every factor at 1; ``slope``, a zone's own factor's; ``spill``, the fleet's price
    level's now and a period before."""

    levels: np.ndarray
    slope: float
    spill: np.ndarray


def price_weights(requests: np.ndarray) -> np.ndarray:
    """Each zone's share of its period's requests, over the last axis; 0 in a period with none."""
    total = requests.sum(axis=-1, keepdims=True)
    return np.divide(requests, total, out=np.zeros(requests.shape), where=total > 0)


def two_stage(regressors: np.ndarray, instruments: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    """The just-identified two-stage least squares estimate, ``(Z'X)^-1 Z'y``.

    Raises:
        ValueError: where ``Z'X`` has no full rank: the instruments do not move every regressor.
    """
    moment = instruments.T @ regressors
    if np.linalg.matrix_rank(moment) < moment.shape[1]:
        raise ValueError(
            "the logger's draws do not move every regressor: the response is not identified"
        )
    return np.linalg.solve(moment, instruments.T @ outcome)


def _before(level: np.ndarray) -> np.ndarray:
    """``(days, 96)`` ``level`` a period later, 0 in the first period."""
    return np.concatenate([np.zeros((level.shape[0], 1)), level[:, :-1]], axis=1)


def fit(log: Log) -> Fit:
    """The response's coefficients by two-stage least squares on ``log`` (the module states the
    model). A zone without a request on any logging day has no level and reads 0.

    Raises:
        ValueError: as :func:`two_stage` does.
    """
    requests = log.requests
    weights = price_weights(requests)
    moved = np.einsum("dkz,dkz->dk", weights, log.factors - 1.0)  # P_k - 1, 0 without requests
    drawn = np.einsum("dkz,dkz->dk", weights, log.dither)
    present = np.flatnonzero(requests.sum(axis=(0, 1)) > 0)
    zone = np.arange(requests.shape[2])
    own = [requests * (zone == z) for z in present]
    regressors = [
        *own,
        requests * (log.factors - 1.0),
        requests * moved[:, :, None],
        requests * _before(moved)[:, :, None],
    ]
    instruments = [
        *own,
        requests * log.dither,
        requests * drawn[:, :, None],
        requests * _before(drawn)[:, :, None],
    ]
    coefficients = two_stage(
        np.stack([column.ravel() for column in regressors], axis=1),
        np.stack([column.ravel() for column in instruments], axis=1),
        log.accepted.ravel(),
    )
    levels = np.zeros(requests.shape[2])
    levels[present] = coefficients[: present.size]
    return Fit(
        levels=levels,
        slope=float(coefficients[present.size]),
        spill=coefficients[present.size + 1 :].copy(),
    )


def response(fitted: Fit, expected: Forecast) -> AffineResponse:
    """The accepted riders of the scored day, affine in its factors: ``offset (96, zones)`` and
    ``matrix (96, zones, 96, zones)``, the fit read on the requests expected."""
    requests = expected.requests
    periods, zones = requests.shape
    weights = price_weights(requests)
    now = weights.sum(axis=1, keepdims=True)  # 1, or 0 in a period expecting no request
    before = np.concatenate([np.zeros((1, 1)), now[:-1]])
    offset = requests * (
        fitted.levels - fitted.slope - fitted.spill[0] * now - fitted.spill[1] * before
    )
    matrix = np.zeros((periods, zones, periods, zones))
    k = np.arange(periods)
    own = fitted.slope * np.eye(zones) + fitted.spill[0] * weights[:, None, :]
    matrix[k, :, k, :] = requests[:, :, None] * own
    matrix[k[1:], :, k[:-1], :] = requests[1:, :, None] * fitted.spill[1] * weights[:-1, None, :]
    return AffineResponse(offset, matrix)


def most_riders(fitted: AffineResponse) -> float:
    """The most accepted riders over the day that ``fitted`` allows within the box."""
    pull = fitted.matrix.sum(axis=(0, 1))
    return float(fitted.offset.sum() + np.where(pull > 0, pull * BOX[1], pull * BOX[0]).sum())


def decide(log: Log, day_file: str) -> Plan:
    """The CHC arm's plan for the scored day ``day_file``, or the status quo where the planner
    does not certify one (the module says when).

    Raises:
        ValueError: as :func:`fit` and :func:`causaldyn_bench.track_r.arms.forecast` do.
    """
    expected = forecast(log, day_file)
    fitted = fit(log)
    detail = {
        "levels": fitted.levels.tolist(),
        "slope": fitted.slope,
        "spill": fitted.spill.tolist(),
        "share": expected.share,
        "lower": expected.lower,
    }
    riders = response(fitted, expected)
    reach = most_riders(riders)
    if reach < expected.lower:
        return Plan("chc", "infeasible", rule=SURGE, detail=detail | {"most_riders": reach})
    zones = expected.requests.shape[1]
    plan = economic_plan(
        BilinearValue(product_weight=expected.list_fare[:, :, None] * np.eye(zones)),
        riders,
        BOX[0],
        BOX[1],
        outcome_sums=[OutcomeSum(np.ones(zones), lower=expected.lower)],
    )
    certificate = plan.certificate
    detail |= {
        "certificate": certificate.status,
        "max_eigenvalue": certificate.max_eigenvalue,
        "concavity_tolerance": certificate.concavity_tolerance,
        "gap": certificate.gap,
        "gap_tolerance": certificate.gap_tolerance,
        "violation": certificate.violation,
        "reason": certificate.reason,
        "value": plan.value,
    }
    if certificate.status != "certified" or plan.actions is None:
        return Plan("chc", certificate.status, rule=SURGE, detail=detail)
    return Plan("chc", "planned", schedule=np.array(plan.actions), detail=detail)
