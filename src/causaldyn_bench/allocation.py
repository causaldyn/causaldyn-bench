"""Track M: allocation over time -- which axis of the media-planning problem actually pays.

The MMM case study (``chc.research.mmm``) as a scored track. Four rules read one confounded weekly
log and are audited on the true plant at matched budget, so the comparison is about allocation and
not about how much was spent:

* ``CHC-adjusted`` -- the season adjusted for, the whole horizon optimised;
* ``myopic-greedy`` -- the SAME identified fit, spent on this week's return alone;
* ``equal-split``  -- a flat allocation, neither identified nor forward-looking;
* ``naive-MMM``    -- the whole horizon optimised against an observational fit.

That is a 2x2 in (identified?) x (forward-looking?), which is what separates the two claims the
case study makes into two measurements. What it measured is not what the track was built to show.

**On the shipped plant the identification axis pays and the horizon axis pays little.** Over eight
seeds (:func:`allocation_report`, float32, causal-hybrid-control 0.23.0), mean lift over doing
nothing: ``CHC-adjusted 49.26``, ``myopic-greedy 48.31``, ``equal-split 45.98``,
``naive-MMM 35.46``. Adjusting for the season is worth ``+13.8`` and wins at **8 of 8** seeds;
looking past this week is worth ``+0.95``, positive at every seed but ``+0.25..+1.54``, under 3.3%
of ``CHC-adjusted``'s lift at each. ``CHC-adjusted`` and ``myopic-greedy`` each beat the equal
split at **8 of 8**.

**And the design that makes the horizon pay is one line, which is what makes the small gain above
a measurement.** A myopic rule
loses when the carryover ordering CONTRADICTS the immediate one -- not merely because carryover
exists. On the shipped plant ``beta_c/theta_c`` ranks the channels ``(1.29, 1.50, 1.60)`` against
``gamma_c``'s ``(0.50, 0.20, 0.35)``: the two orderings disagree about the top channel but AGREE
about which to drop, and dropping ``social`` is most of the available gain. Re-parameterise so the
best immediate channel is the worst carryover channel -- ``beta/theta`` of ``(0.10, 8.00, 1.60)`` at
unchanged ``gamma``, so the myopic rule's ordering is untouched by construction -- and
``CHC-adjusted`` beats ``myopic-greedy`` at **8 of 8** seeds by ``2.29..2.86`` (``+8.1%`` on the
mean). The equal split then catches the optimiser, at ``+0.22..+0.85``, because concentration is now
the error: ``myopic-greedy`` loses to it at 8 of 8.

So the transferable reading is: looking ahead buys nothing on its own; it buys the difference
between two orderings, and only when there is one.

**The board scores a regret against the best schedule** (:func:`best_schedule`). The audit is the
plant at season 0 rolled out by RK4, and on it the summed sales are concave in the schedule:
within a step every RK4 stage's adstock is a non-negative combination of the adstock and the
spend (``theta * dt <= 0.7`` keeps every coefficient positive), so each stage's adstock is affine
and non-decreasing in the schedule; the Hill response is concave above ``-half``; and the sales
row is linear, so the summed sales weigh each stage's response with a weight the decay leaves
positive (``-decay * dt = -0.5``). :class:`MixAudit` writes that plant here, in float64, builds
the weights and the stage maps, and refuses a plant where one is negative. A concave worth over
the box at a total spend has its maximum certified as the scorecard's schedule oracle certifies
its own (``scorecard/schedule.py``): it lies below the tangent plane, so the best move along the
gradient within the box at the budget, the Frank-Wolfe gap, bounds what any schedule adds. Each
arm is held to the best schedule at its own total spend, so the regret is what its allocation
leaves undone, not what its budget does: the confounded arm's under-investment is in the lift the
track printed before, not here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from chc.research.mmm import SALES, MarketingMixSystem, MmmReport, run_marketing_mix
from scipy.optimize import Bounds, LinearConstraint, minimize

from causaldyn_bench.tracks import TrackResult

GAP = 1e-9  # the best schedule's certified gap, relative to the summed sales
AUDIT = 1e-5  # the float32 audit's relative distance from the float64 one an arm may read

# the library's arm names, and what they are as decision rules
_ARMS: tuple[tuple[str, str], ...] = (
    ("adjusted", "CHC-adjusted"),
    ("myopic", "myopic-greedy"),
    ("flat", "equal-split"),
    ("confounded", "naive-MMM"),
)

# Same gammas as the default, so the myopic rule's channel ordering is unchanged; only the
# carryover is moved, and moved until it contradicts that ordering rather than merely differing.
# Search decays at 1.0 a week and no faster because the plan reads the weekly log through RK4: at
# 1.5 seed 0's log falls by more in a week (0.2668 +- 0.0033) than any RK4 step can (0.2704), at
# 1.2 the rk4 fit has no fixed point at seed 5, and prescribe refuses both.
CARRYOVER_DOMINANT = MarketingMixSystem(beta=(0.1, 1.6, 0.8), theta=(1.0, 0.2, 0.5))


@dataclass(frozen=True)
class MixAudit:
    """The audit of ``chc.research.mmm``: the plant at season 0 from ``start``, rolled out by RK4
    at ``dt`` over ``horizon`` weeks, its sales summed over the weeks after the start, written as
    ``const + sum_(k,j) weight[k,j] (sum_c beta_c hill_c(adstock[c,k,j]) + gamma . u_k)`` with each
    RK4 stage's adstock ``stage[c] @ u[:, c] + carry[c]``.

    Raises:
        ValueError: a weight or a stage coefficient is negative, or a stage's adstock can reach
            ``-half`` inside the box: the worth is then not certified concave.
    """

    system: MarketingMixSystem
    start: np.ndarray  # (1 + C,) sales and adstocks
    horizon: int
    dt: float = 1.0
    stage: np.ndarray = field(init=False, repr=False)  # (C, horizon * 4, horizon)
    carry: np.ndarray = field(init=False, repr=False)  # (C, horizon * 4)
    weight: np.ndarray = field(init=False, repr=False)  # (horizon * 4,)
    offset: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        theta = np.asarray(self.system.theta, dtype=np.float64)
        a_stage, u_stage, a_next, u_next = _rk4_linear(-theta, self.dt)
        weeks, channels = self.horizon, theta.size
        stage = np.zeros((channels, weeks, 4, weeks))
        carry = np.zeros((channels, weeks, 4))
        reach = np.zeros((channels, weeks))  # week k's adstock in the spends before it
        level = np.asarray(self.start[1:], dtype=np.float64)
        for k in range(weeks):
            for j in range(4):
                stage[:, k, j] = a_stage[:, j, None] * reach
                stage[:, k, j, k] += u_stage[:, j]
                carry[:, k, j] = a_stage[:, j] * level
            reach = a_next[:, None] * reach
            reach[:, k] += u_next
            level = a_next * level
        rate, forcing, constant = _rk4_sales(-self.system.decay, self.dt)
        weight = np.zeros((weeks, 4))
        for k in range(weeks):
            weight[k] = forcing * sum(rate**m for m in range(weeks - k))
        start_sales = float(self.start[0])
        offset = sum(rate ** (k + 1) * start_sales for k in range(weeks))
        offset += (
            constant
            * self.system.decay
            * self.system.base
            * sum(sum(rate**m for m in range(weeks - k)) for k in range(weeks))
        )
        object.__setattr__(self, "stage", stage.reshape(channels, weeks * 4, weeks))
        object.__setattr__(self, "carry", carry.reshape(channels, weeks * 4))
        object.__setattr__(self, "weight", weight.ravel())
        object.__setattr__(self, "offset", offset)
        half = np.asarray(self.system.half, dtype=np.float64)
        lowest = self.carry + self.stage.sum(axis=2) * self.system.spend_floor
        if (
            np.any(self.weight < 0.0)
            or np.any(self.stage < 0.0)
            or np.any(lowest <= -half[:, None])
            or np.any(np.asarray(self.system.beta) < 0.0)
        ):
            msg = "the audit's weights or stage maps are not non-negative: not certified concave"
            raise ValueError(msg)

    def _adstock(self, schedule: np.ndarray) -> np.ndarray:
        return np.einsum("csk,kc->cs", self.stage, schedule) + self.carry

    def worth(self, schedule: np.ndarray) -> float:
        """The sales ``schedule``, ``(horizon, C)``, sums over the weeks after the start."""
        beta, gamma, half = (
            np.asarray(v, dtype=np.float64)
            for v in (self.system.beta, self.system.gamma, self.system.half)
        )
        adstock = self._adstock(schedule)
        response = beta[:, None] * adstock / (half[:, None] + adstock)
        immediate = np.repeat(schedule @ gamma, 4)
        return self.offset + float(self.weight @ (response.sum(axis=0) + immediate))

    def slopes(self, schedule: np.ndarray) -> np.ndarray:
        """``(horizon, C)``: what one more unit of spend in each week on each channel adds."""
        beta, gamma, half = (
            np.asarray(v, dtype=np.float64)
            for v in (self.system.beta, self.system.gamma, self.system.half)
        )
        adstock = self._adstock(schedule)
        response = beta[:, None] * half[:, None] / (half[:, None] + adstock) ** 2
        through = np.einsum("cs,csk->kc", self.weight * response, self.stage)
        return through + np.outer(self.weight.reshape(-1, 4).sum(axis=1), gamma)

    def gap(self, schedule: np.ndarray) -> float:
        """The Frank-Wolfe gap at ``schedule`` over the box at its own total spend: every cell
        from its floor, the rest of the spend where the slope is steepest first. The worth is
        concave, so no schedule at that spend is worth more than ``schedule``'s and this."""
        slopes = self.slopes(schedule).ravel()
        lo, hi = self.system.spend_floor, self.system.spend_ceiling
        vertex = np.full(slopes.size, lo)
        rest = float(schedule.sum()) - lo * slopes.size
        for k in np.argsort(-slopes, kind="stable"):
            if rest <= 0.0:
                break
            vertex[k] += min(hi - lo, rest)
            rest -= hi - lo
        return float(slopes @ (vertex - schedule.ravel()))


def _rk4_linear(rate: np.ndarray, dt: float) -> tuple[np.ndarray, ...]:
    """RK4 on ``a' = rate * a + u`` per channel, as coefficients on ``(a, u)``: each stage's
    ``a`` (``(C, 4)`` twice) and the step's (``(C,)`` twice)."""
    one = np.ones_like(rate)
    state = (one, 0.0 * one)

    def slope(at: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        return rate * at[0], rate * at[1] + one

    stages = [state]
    k1 = slope(stages[0])
    stages.append((one + 0.5 * dt * k1[0], 0.5 * dt * k1[1]))
    k2 = slope(stages[1])
    stages.append((one + 0.5 * dt * k2[0], 0.5 * dt * k2[1]))
    k3 = slope(stages[2])
    stages.append((one + dt * k3[0], dt * k3[1]))
    k4 = slope(stages[3])
    step = [one + dt / 6.0 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])]
    step.append(dt / 6.0 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]))
    return (
        np.stack([s[0] for s in stages], axis=1),
        np.stack([s[1] for s in stages], axis=1),
        step[0],
        step[1],
    )


def _rk4_sales(rate: float, dt: float) -> tuple[float, np.ndarray, float]:
    """RK4 on ``s' = rate * (s - base) + F_j`` with ``F_j`` each stage's forcing: the step is
    ``r s + forcing @ F + constant * decay * base``, as ``(r, forcing, constant)``. Each
    quantity is a coefficient vector over ``(s, F_1..F_4, decay * base)``."""
    basis = np.eye(6)

    def slope(at: np.ndarray, j: int) -> np.ndarray:
        return rate * at + basis[1 + j] + basis[5]

    k1 = slope(basis[0], 0)
    k2 = slope(basis[0] + 0.5 * dt * k1, 1)
    k3 = slope(basis[0] + 0.5 * dt * k2, 2)
    k4 = slope(basis[0] + dt * k3, 3)
    step = basis[0] + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    return float(step[0]), step[1:5], float(step[5])


def start_state(
    system: MarketingMixSystem, seed: int, n_regions: int = 40, n_weeks: int = 26
) -> np.ndarray:
    """The state ``run_marketing_mix`` plans and audits from: the regions' mean last state."""
    logs = system.sample(n_regions=n_regions, n_weeks=n_weeks, dt=1.0, seed=seed)
    last = logs["week"] == n_weeks - 1
    columns = (SALES, *system.adstock_columns)
    return np.array([float(np.mean(logs[name][last])) for name in columns])


@dataclass(frozen=True)
class BestSchedule:
    """The best schedule at a total spend, its worth and the certified gap above it."""

    schedule: np.ndarray
    worth: float
    gap: float


def best_schedule(audit: MixAudit, total: float) -> BestSchedule:
    """The schedule in the box at ``total`` spend that sums the most sales, by SLSQP from the
    even split, with its Frank-Wolfe gap. The gap is the certificate, not the solver's status:
    SLSQP reports a failed line search once no step improves the worth in float64, which is where
    it should stop.

    Raises:
        ValueError: the gap exceeds :data:`GAP` of the worth.
    """
    weeks, channels = audit.horizon, len(audit.system.channels)
    size = weeks * channels
    lo, hi = audit.system.spend_floor, audit.system.spend_ceiling
    result = minimize(
        lambda v: -audit.worth(v.reshape(weeks, channels)),
        np.full(size, total / size),
        jac=lambda v: -audit.slopes(v.reshape(weeks, channels)).ravel(),
        bounds=Bounds(np.full(size, lo), np.full(size, hi)),
        constraints=[LinearConstraint(np.ones((1, size)), total, total)],
        method="SLSQP",
        options={"ftol": 1e-15, "maxiter": 2000},
    )
    schedule = np.clip(result.x.reshape(weeks, channels), lo, hi)
    schedule *= total / schedule.sum()
    worth, gap = audit.worth(schedule), audit.gap(schedule)
    if gap > GAP * abs(worth):
        msg = f"the best schedule at {total} is not certified: {result.message}, gap {gap}"
        raise ValueError(msg)
    return BestSchedule(schedule, worth, gap)


def allocation_regrets(
    seed: int = 0, horizon: int = 12, system: MarketingMixSystem | None = None
) -> dict[str, tuple[float, float]]:
    """Each arm's regret, the best schedule's worth at its own total spend less its own, with the
    best schedule's certified gap: ``{method: (regret, gap)}``.

    Raises:
        ValueError: the audit written here does not reproduce the library's audit of an arm to
            :data:`AUDIT`, or a best schedule is not certified (:func:`best_schedule`).
    """
    system = system or MarketingMixSystem()
    report = run_marketing_mix(system, horizon=horizon, seed=seed)
    audit = MixAudit(system, start_state(system, seed), horizon)
    out: dict[str, tuple[float, float]] = {}
    for arm, method in _ARMS:
        spend = np.asarray(report.arm(arm).spend, dtype=np.float64)
        worth = audit.worth(spend)
        library = report.arm(arm).cumulative_sales
        if not math.isclose(worth, library, rel_tol=AUDIT):
            msg = f"{method}: the audit here sums {worth}, the library's {library}"
            raise ValueError(msg)
        best = best_schedule(audit, float(spend.sum()))
        out[method] = (best.worth - worth, best.gap)
    return out


def track_allocation(seed: int = 0, horizon: int = 12) -> list[TrackResult]:
    """Score each allocation rule's regret against the best schedule at its own total spend,
    audited on the true plant (:func:`allocation_regrets`).

    The track printed the lift over doing nothing before it had an optimum to read against: lift
    rather than cumulative sales, because cumulative sales is dominated by the do-nothing baseline,
    and rather than lift per unit spend, which rewards under-investment. The regret differences
    the arms at matched budget exactly as their lifts did; it no longer prices the confounded
    arm's budget, which its lift did.
    """
    return allocation_rows(allocation_regrets(seed, horizon))


def allocation_rows(regrets: dict[str, tuple[float, float]]) -> list[TrackResult]:
    """Track M's rows from :func:`allocation_regrets`."""
    return [
        TrackResult("M-allocation", method, "regret", regret)
        for method, (regret, _) in regrets.items()
    ]


def allocation_report(
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7),
    *,
    horizon: int = 12,
    system: MarketingMixSystem | None = None,
) -> dict[str, dict[str, float]]:
    """Per-arm lift across seeds, plus the head-to-heads the single-seed track cannot resolve.

    ``adjusted_over_myopic`` is the horizon axis and ``adjusted_over_confounded`` the identification
    axis; ``wins`` counts seeds, because a mean over eight draws hides a sign that flips.
    """
    lifts: dict[str, list[float]] = {arm: [] for arm, _ in _ARMS}
    for seed in seeds:
        report: MmmReport = run_marketing_mix(system, horizon=horizon, seed=seed)
        for arm, _ in _ARMS:
            lifts[arm].append(report.lift(arm))

    def head_to_head(left: str, right: str) -> dict[str, float]:
        gap = np.asarray(lifts[left]) - np.asarray(lifts[right])
        return {
            "mean": float(gap.mean()),
            "min": float(np.min(gap)),
            "max": float(np.max(gap)),
            "wins": float((gap > 0.0).sum()),
            "seeds": float(gap.size),
        }

    out: dict[str, dict[str, float]] = {
        method: {
            "mean": float(np.mean(lifts[arm])),
            "min": float(np.min(lifts[arm])),
            "max": float(np.max(lifts[arm])),
        }
        for arm, method in _ARMS
    }
    out["adjusted_over_myopic"] = head_to_head("adjusted", "myopic")
    out["adjusted_over_confounded"] = head_to_head("adjusted", "confounded")
    out["myopic_over_flat"] = head_to_head("myopic", "flat")
    out["adjusted_over_flat"] = head_to_head("adjusted", "flat")
    return out
