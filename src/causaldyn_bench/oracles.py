"""What each track's score is read against, and how strong that reference is.

The standard is ``docs/oracle-standard.md``; this is its machine-readable half. Every track names
its estimand, the class of its oracle, who wrote its data generator and how many seeds its number
averages, and quotes the source text that builds its oracle (``evidence``), so a label cannot
outlive the code that justifies it without a test failing. A win against a ``self`` oracle holds
by construction; a ``reference`` is a stated rule, not an optimum, so an arm can land below it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

OracleClass = Literal[
    "exact", "independent", "monte-carlo", "reference", "best-of-arms", "self", "none"
]
Generator = Literal["chc", "bench", "third-party"]

# The classes under which a regret is not distance from an optimum the arms could not see.
WEAK: frozenset[OracleClass] = frozenset({"reference", "best-of-arms", "self", "none"})
LEADERBOARD = "results/leaderboard.md"


@dataclass(frozen=True)
class Oracle:
    """One track's label. ``parts`` gives a bundled task its own class, keyed by the task's prefix
    of the method name (``pricing`` in ``pricing/causal-CHC``); ``oracle`` is the track's class,
    its weakest part's. ``evidence`` pairs a module with source text, a single line of it, that
    builds or states the oracle. ``report`` is where the track's numbers are printed."""

    estimand: str
    oracle: OracleClass
    basis: str
    generator: Generator
    seeds: int
    evidence: tuple[tuple[str, str], ...]
    parts: tuple[tuple[str, OracleClass], ...] = ()
    report: str = LEADERBOARD


ORACLES: dict[str, Oracle] = {
    "A-onestep": Oracle(
        "RMSE of the one-step map (x_t, u_t) -> x_(t+1) on 2000 fresh transitions the fit did not "
        "see, the in-sample RMSE beside it for one release",
        "exact",
        "the plant's own RK4 step",
        "bench",
        20,
        (
            (
                "causaldyn_bench.tracks",
                "x_next = jax.vmap(lambda x, u: rk4_step(plant, 0.0, x, u, DT))",
            ),
        ),
    ),
    "B-rollout": Oracle(
        "RMSE of a 40-step open-loop rollout from 40 drawn starts",
        "exact",
        "the plant's own rollout",
        "bench",
        20,
        (("causaldyn_bench.tracks", "truth = jax.vmap(lambda x0, u: rollout(plant, x0, u, DT))"),),
    ),
    "C-effect": Oracle(
        "absolute error of the estimated effect of u under a logged confounder",
        "exact",
        "the system's known `b_true`",
        "chc",
        20,
        (("causaldyn_bench.tracks", "b_true = system.b_true"),),
    ),
    "D-control": Oracle(
        "closed-loop cost less the task oracle's, on pricing (in expectation over noise paths), "
        "inventory and support-shift",
        "monte-carlo",
        "pricing: the least expected cost of any policy that sees the state, the LQR policy's "
        "Riccati value, checked in exact rationals; inventory: the critical fractile of the true "
        "demand, scored on 5000 common draws; support-shift: the planner's descent on the true "
        "plant, convex there",
        "chc",
        20,
        (
            (
                "causaldyn_bench.pricing_oracle",
                "def optimal_cost(task: PricingTask, system: ConfoundedLinearSystem) -> float:",
            ),
            ("causaldyn_bench.tracks", "for name, regret in pricing_regrets(seed).items()"),
            (
                "chc.research.benchmark",
                "critical_ratio = self.stockout / (self.stockout + self.holding)",
            ),
            (
                "chc.research.benchmark",
                "its stationarity 8.4e-7 in float64, is the problem's minimum",
            ),
        ),
        (("pricing", "exact"), ("inventory", "monte-carlo"), ("support-shift", "exact")),
    ),
    "D-planner": Oracle(
        "realised cost on the true plant of each model-by-planner cell's plan, less the cheapest",
        "best-of-arms",
        "the cheapest cell's realised cost, so the best arm reads 0",
        "bench",
        20,
        (("causaldyn_bench.shooting", "best = min(realised.values())"),),
    ),
    "D-adaptive-cv": Oracle(
        "weighted queue cost of each GPU split over the horizon, less the cheapest plan's",
        "exact",
        "the cheapest plan, the optimum of the mixed-integer programme that states the queue, "
        "solved to a MIP gap of 0; its linear relaxation's bound printed beside",
        "bench",
        1,
        (
            (
                "causaldyn_bench.adaptive_cv",
                "oracle_cost = float(self._cost_of_open_loop(jnp.asarray(self.exact_plan()",
            ),
            ("causaldyn_bench.adaptive_cv", 'options={"mip_rel_gap": 0.0},'),
        ),
    ),
    "D-interference": Oracle(
        "completed rides of the optimal allocation less each arm's, under driver migration",
        "exact",
        "the split that completes the most rides at equilibrium, found exactly with the vertex "
        "that certifies it; the bench's own multi-start never passes it",
        "bench",
        20,
        (
            ("causaldyn_bench.interference", "u_oracle = jnp.asarray(self.oracle_allocation()"),
            ("chc.games", "Exact where the objective is completed rides and the budget a lump"),
        ),
    ),
    "H-marketplace": Oracle(
        "completed rides of the optimal incentive split less each planner's, one market per seed",
        "exact",
        "the market's optimum at equilibrium, found exactly with the vertex that certifies it",
        "chc",
        20,
        (
            ("causaldyn_bench.marketplace", "oracle = market.value(market.oracle_allocation())"),
            ("chc.marketplace", "Paid as a lump sum it is exact"),
        ),
    ),
    "I-sensitivity": Oracle(
        "worst-case closed-loop cost over a sweep of true confounding strengths",
        "none",
        "a cost level, not a regret: the track scores an assumed sensitivity",
        "chc",
        20,
        (("causaldyn_bench.sensitivity", 'METRIC = "worst-case closed-loop cost"'),),
    ),
    "F-structure": Oracle(
        "F1 of the discovered lagged edges of a sparse VAR(2)",
        "exact",
        "the VAR's known edge set",
        "bench",
        20,
        (("causaldyn_bench.structure", "_TRUE_EDGES = set(_COEF)"),),
    ),
    "F-payoff": Oracle(
        "absolute error of the effect estimated with the discovered adjustment set",
        "exact",
        "the generator's effect, 1.0",
        "bench",
        20,
        (("causaldyn_bench.structure", "b_true = 1.0"),),
    ),
    "G-effect": Oracle(
        "largest absolute error of the estimated impulse response over six lags",
        "exact",
        "the analytic response b a^(h-1)",
        "bench",
        20,
        (
            (
                "causaldyn_bench.dynamic_effect",
                "[_B * _A ** (h - 1) for h in range(1, horizon + 1)]",
            ),
        ),
    ),
    "G-payoff": Oracle(
        "largest absolute tracking error to a unit target on the distributed-lag plant",
        "exact",
        "the target itself, reached through the known kernel",
        "bench",
        20,
        (("causaldyn_bench.dynamic_effect", "achieved = _distributed_lag_state(_KERNEL, padded)"),),
    ),
    "K-delay": Oracle(
        "absolute error of the estimated actuation delay",
        "exact",
        "the plant's delay, 1.0",
        "bench",
        20,
        (("causaldyn_bench.delay_identification", "_TAU_U = 1.0  # the incentive's delay"),),
    ),
    "K-payoff": Oracle(
        "closed-loop cost at the true delay of the gain each estimate picks, less the oracle's",
        "exact",
        "exact on a grid: the cheapest gain at the true delay on the 400-point grid every arm "
        "picks its gain from",
        "bench",
        20,
        (
            ("causaldyn_bench.delay_identification", 'gains["oracle"] = _best_gain(_TAU_U)'),
            ("causaldyn_bench.delay_identification", "grid = np.geomspace(0.05, 6.0, _GAIN_GRID)"),
        ),
    ),
    "N-fold-direct": Oracle(
        "MSE of the direct coefficient relative to random-unit folds, 120 draws per seed",
        "exact",
        "the generator's coefficient, 1.0",
        "chc",
        20,
        (("causaldyn_bench.fold_design", '_TRUE = {"direct": 1.0, "spillover": 0.6}'),),
    ),
    "N-fold-spillover": Oracle(
        "MSE of the spillover coefficient relative to random-unit folds, 120 draws per seed",
        "exact",
        "the generator's coefficient, 0.6",
        "chc",
        20,
        (("causaldyn_bench.fold_design", '_TRUE = {"direct": 1.0, "spillover": 0.6}'),),
    ),
    "M-allocation": Oracle(
        "summed sales of the best schedule at the arm's own total spend less the arm's, audited "
        "on the true plant",
        "exact",
        "the best schedule in the box at that spend, certified by its Frank-Wolfe gap: the "
        "audited sales are concave in the schedule",
        "chc",
        20,
        (
            ("causaldyn_bench.allocation", "def best_schedule(audit: MixAudit, total: float)"),
            ("causaldyn_bench.allocation", 'TrackResult("M-allocation", method, "regret", regret)'),
        ),
    ),
    **{
        f"L-dcbo-{scm}": Oracle(
            f"total regret over three steps of DCBO's `{scm}` SCM, mean over 10 seeds",
            "independent",
            "the best response to the arm's own history, a grid search refined past the "
            "reference's 100-point grid on the noise-free SCM, with no bound on its gap",
            "third-party",
            10,
            (
                ("causaldyn_bench.dcbo_scm", "best.append(best_response(scm, t, prev).value)"),
                ("causaldyn_bench.dcbo_scm", "``refine=True`` then zooms around each set's"),
            ),
        )
        for scm in ("stat", "ind", "nonstat")
    },
    "E-systems": Oracle(
        "control-solve latency, the minimum of 7 timed solves after 2 warm-ups",
        "none",
        "a latency, not a regret",
        "bench",
        1,
        (("causaldyn_bench.tracks", 'TrackResult("E-systems", name, "solve_ms", best)'),),
    ),
    "J-pendulum": Oracle(
        "absolute error of the fitted control gain on Gymnasium's Pendulum-v1",
        "exact",
        "the environment's gain 3/(m l^2) = 3.0",
        "third-party",
        5,
        (("causaldyn_bench.pendulum_causal", "gain=3.0 / (env.m * env.l**2),"),),
        report="results/pendulum_causal.md",
    ),
    "J-pendulum-closed-loop": Oracle(
        "cumulative Gymnasium cost of 200 stabilising steps, less the oracle model's",
        "reference",
        "the same planner on the environment's own dynamics, which lands within 14% of "
        "L-BFGS-B's optimum on that model: a reference, not an optimum",
        "third-party",
        5,
        (
            ("causaldyn_bench.pendulum_causal", '"oracle": oracle_fit(spec),'),
            ("causaldyn_bench.pendulum_causal", "it lands within 14% of the optimum on the oracle"),
        ),
        report="results/pendulum_causal.md",
    ),
    "O-ope": Oracle(
        "coverage of the nominal 95% off-policy interval of a plan's average cost",
        "monte-carlo",
        "the plan's online average cost over 400 000 steps, with its batch-means standard error",
        "third-party",
        500,
        (
            ("causaldyn_bench.ope_calibration", "def online_truth(spec: Design, plan: str"),
            ("causaldyn_bench.ope_calibration", "TRUTH_STEPS = 400_000"),
        ),
        report="results/track_o_v2.md",
    ),
    "D-causal": Oracle(
        "8-hour step response of the heating channel, adjusted and naive, on two logging policies",
        "none",
        "no ground truth on an emulator: the randomised arms are the reference, identification "
        "by design",
        "third-party",
        5,
        (
            (
                "causaldyn_bench.boptest_causal",
                "the randomised arms are the reference (identification",
            ),
        ),
        report="results/boptest_causal.md",
    ),
}


def label(track: str) -> Oracle:
    """``track``'s entry in :data:`ORACLES`.

    Raises:
        ValueError: the track has no label.
    """
    entry = ORACLES.get(track)
    if entry is None:
        msg = f"track {track!r} has no oracle label in causaldyn_bench.oracles.ORACLES"
        raise ValueError(msg)
    return entry


def oracle_of(track: str, method: str) -> OracleClass:
    """The class of the oracle ``method``'s row on ``track`` is scored against: its task's, where
    the track bundles tasks."""
    entry = label(track)
    return dict(entry.parts).get(method.split("/", 1)[0], entry.oracle)


def oracle_line(track: str) -> str:
    """The line a page prints under ``track``'s heading."""
    entry = label(track)
    if entry.parts:
        classes = ", ".join(f"{cls} on {task}" for task, cls in entry.parts)
    else:
        classes = entry.oracle
    return (
        f"oracle: {classes} ({entry.basis}); data generator: {entry.generator}; "
        f"seeds: {entry.seeds}"
    )


def check_regret(
    track: str, method: str, metric: str, value: float, tolerance: float = 0.0
) -> None:
    """Refuse a negative regret where the oracle bounds the scored sample itself: below an
    ``exact``, ``independent``, ``best-of-arms`` or ``self`` oracle the oracle or the score is
    broken. A ``reference`` may be beaten, and a ``monte-carlo`` oracle is optimal in expectation,
    so an arm can beat it on the finite draws it is scored on. ``tolerance`` is the rounding of
    the two values the regret differences: an arm that reaches the oracle's plan can read a few
    ulps below it.

    Raises:
        ValueError: ``value`` is a negative regret, past ``tolerance``, against an oracle that
            bounds the sample.
    """
    if (
        "regret" in metric
        and value < -tolerance
        and oracle_of(track, method) not in ("reference", "monte-carlo")
    ):
        cls = oracle_of(track, method)
        msg = f"{track}/{method}: regret {value!r} below a {cls} oracle"
        raise ValueError(msg)
