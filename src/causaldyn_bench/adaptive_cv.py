"""Adaptive video-inference compute control: split a shared GPU budget across streams over time.

Each camera has a known, bursty arrival schedule and a priority (some critical, some cheap). Every
tick the controller splits a fixed compute budget ``B`` across streams; compute drives throughput
(frames processed), unprocessed frames queue up (latency) and eventually drop. The queue dynamics
are known, the budget is a hard constraint, and the objective is a weighted decision cost.

The point is *priority-aware, constrained* planning: a naive split proportional to current backlog
is blind to which streams matter, so big cheap bursts crowd out small critical ones. An MPC that
minimises the weighted cost under the budget serves the critical streams and wins -- the
adaptive-CV-compute benchmark, fully synthetic: the queueing model is the task.

**The oracle is exact** (:meth:`AdaptiveCVTask.exact_plan`). The cost is piecewise linear in the
plan, and a mixed-integer linear programme states the dynamics exactly: per tick and stream the
frames processed ``p <= throughput * alloc``, the queue ``q`` in ``[0, q_max]`` and the drops
``d >= 0`` balance the load, ``q + d + p = q_prev + arrivals``, and a binary ``z`` lets a frame drop
only from a full queue (``d <= M z``, ``q >= q_max z``). Every plan's trajectory is feasible there
at its own cost. Conversely a feasible point is the trajectory of the plan ``p / throughput``: it
processes ``p``, at most its load, and the binary leaves the overflow rule's ``q`` and ``d``. That
plan spends at most the budget, and more compute on a stream never raises the cost (the queue
next tick, its drops and every later load are non-decreasing in the remainder), so the
programme's optimum is the task's. HiGHS solves it to a relative MIP gap of 0, and the plan's
cost is read back through :meth:`AdaptiveCVTask._cost_of_open_loop`, the simulator every arm is
scored on. Without the binaries (:meth:`AdaptiveCVTask.relaxed_bound`) the programme is a linear
programme whose optimum bounds the task's from below, tight only if dropping a frame before the
queue is full never pays; at ``c_drop = 8`` against ``c_latency = 1`` a tick it can, for a frame
that would otherwise wait out more than eight ticks of the horizon, and the two values say by how
much. ``scripts/adaptive_cv_milp.mac`` solves both on a two-stream, two-tick instance in exact
rationals.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax
from chc.games import project_simplex
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from causaldyn_bench.tracks import TrackResult


@dataclass(frozen=True)
class ExactPlan:
    """The cheapest plan, ``(horizon, n_streams)`` spending the budget each tick; its cost in the
    programme, in float64; and the solver's dual bound, below which no plan costs."""

    allocation: np.ndarray
    cost: float
    bound: float


@dataclass(frozen=True)
class AdaptiveCVTask:
    """Dynamic GPU-budget allocation across video streams under bursty, known arrivals."""

    n_streams: int = 4
    horizon: int = 24
    budget: float = 4.0  # total compute per tick (tight: < sum of peak demand)
    throughput: float = 6.0  # frames processed per unit compute
    q_max: float = 25.0  # queue cap; overflow is dropped frames
    c_latency: float = 1.0  # cost per queued frame per tick
    c_drop: float = 8.0  # cost per dropped frame
    base_arrivals: float = 1.5
    burst_height: float = 10.0
    crit_weight: float = 6.0  # latency/drop cost multiplier for the critical (even-indexed) streams
    seed: int = 0

    def weights(self) -> jax.Array:
        """Per-stream priority: even-indexed streams are critical (high cost), odd are cheap."""
        idx = jnp.arange(self.n_streams)
        return jnp.where(idx % 2 == 0, self.crit_weight, 1.0)

    def arrivals(self) -> jax.Array:
        """Known schedule ``(horizon, n_streams)``: base load + overlapping bursts sized *inversely*
        to priority, so a size-greedy split serves cheap bursts over small critical streams."""
        t = jnp.arange(self.horizon)[:, None]
        idx = jnp.arange(self.n_streams)
        centers = (self.horizon / 2 + 1.5 * jnp.where(idx % 2 == 0, -1.0, 1.0))[
            None, :
        ]  # overlapping
        size = jnp.where(
            idx % 2 == 0, 0.5, 1.7
        )  # critical streams burst small, cheap streams burst big
        bursts = self.burst_height * size * jnp.exp(-0.5 * ((t - centers) / 1.6) ** 2)
        return self.base_arrivals + bursts

    def _cost_of_open_loop(self, allocations: jax.Array) -> jax.Array:
        """Cumulative cost of a full ``(horizon, n_streams)`` allocation plan."""
        arrivals = self.arrivals()
        weights = self.weights()

        def step(queue: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
            load = queue + arrivals[t]
            processed = jnp.minimum(load, self.throughput * allocations[t])
            remaining = load - processed
            dropped = jnp.maximum(remaining - self.q_max, 0.0)
            queue_next = jnp.minimum(remaining, self.q_max)
            cost = jnp.sum(weights * (self.c_latency * queue_next + self.c_drop * dropped))
            return queue_next, cost

        _, costs = jax.lax.scan(step, jnp.zeros(self.n_streams), jnp.arange(self.horizon))
        return jnp.sum(costs)

    def _cost_of_policy(self, policy: str) -> float:
        """Simulate a closed-loop myopic/uniform policy that sees only the current state."""
        arrivals = self.arrivals()
        weights = self.weights()

        def step(queue: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
            load = queue + arrivals[t]
            if policy == "uniform":
                alloc = jnp.full(self.n_streams, self.budget / self.n_streams)
            else:  # myopic: split the budget proportional to imminent load (blind to priority)
                alloc = self.budget * load / (jnp.sum(load) + 1e-8)
            processed = jnp.minimum(load, self.throughput * alloc)
            remaining = load - processed
            dropped = jnp.maximum(remaining - self.q_max, 0.0)
            queue_next = jnp.minimum(remaining, self.q_max)
            cost = jnp.sum(weights * (self.c_latency * queue_next + self.c_drop * dropped))
            return queue_next, cost

        _, costs = jax.lax.scan(step, jnp.zeros(self.n_streams), jnp.arange(self.horizon))
        return float(jnp.sum(costs))

    def plan_mpc(self, steps: int = 400, lr: float = 0.1) -> jax.Array:
        """Projected-gradient MPC on the known dynamics: plan the allocation under the budget.

        Adam (scale-invariant) handles the large gradients; the plan is re-projected onto the
        per-tick budget simplex after each step, and the best feasible plan seen is returned.
        """
        alloc = jnp.full((self.horizon, self.n_streams), self.budget / self.n_streams)
        value_and_grad = jax.jit(jax.value_and_grad(self._cost_of_open_loop))
        cost_of = jax.jit(self._cost_of_open_loop)
        project = jax.vmap(lambda row: project_simplex(row, self.budget))
        optimizer = optax.adam(lr)
        opt_state = optimizer.init(alloc)
        best_alloc, best_cost = alloc, float(cost_of(alloc))
        for _ in range(steps):
            _, grad = value_and_grad(alloc)
            updates, opt_state = optimizer.update(grad, opt_state)
            alloc = project(optax.apply_updates(alloc, updates))
            cost = float(cost_of(alloc))
            if cost < best_cost:  # Adam is not monotone; keep the best feasible plan seen
                best_alloc, best_cost = alloc, cost
        return best_alloc

    def _programme(self, drop_rule: bool) -> tuple[np.ndarray, LinearConstraint, np.ndarray]:
        """The plan's cost as a (mixed-integer) linear programme over the blocks ``alloc``, ``p``,
        ``q``, ``d`` and, with ``drop_rule``, ``z``, each ``(horizon, n_streams)``: the objective,
        the constraints and the integrality."""
        arrivals = np.asarray(self.arrivals(), dtype=np.float64)
        weights = np.asarray(self.weights(), dtype=np.float64)
        ticks, streams = arrivals.shape
        cell = ticks * streams
        blocks = 5 if drop_rule else 4
        index = np.arange(blocks * cell).reshape(blocks, ticks, streams)
        alloc, done, queue, drop = index[:4]
        cost = np.zeros(blocks * cell)
        cost[queue.ravel()] = np.tile(weights * self.c_latency, ticks)
        cost[drop.ravel()] = np.tile(weights * self.c_drop, ticks)
        rows: list[tuple[np.ndarray, np.ndarray]] = []  # (columns, coefficients) per row
        lo: list[float] = []
        hi: list[float] = []

        def row(columns: list[int], coefficients: list[float], low: float, high: float) -> None:
            rows.append((np.array(columns), np.array(coefficients)))
            lo.append(low)
            hi.append(high)

        cap = self.q_max + float(arrivals.max())  # a tick's load, the most it can drop
        for t in range(ticks):
            row(list(alloc[t]), [1.0] * streams, self.budget, self.budget)
            for i in range(streams):
                row([done[t, i], alloc[t, i]], [1.0, -self.throughput], -np.inf, 0.0)
                previous = [queue[t - 1, i]] if t else []
                row(
                    [queue[t, i], drop[t, i], done[t, i], *previous],
                    [1.0, 1.0, 1.0, *([-1.0] * len(previous))],
                    float(arrivals[t, i]),
                    float(arrivals[t, i]),
                )
                if drop_rule:
                    full = index[4][t, i]
                    row([drop[t, i], full], [1.0, -cap], -np.inf, 0.0)
                    row([queue[t, i], full], [1.0, -self.q_max], 0.0, np.inf)
        matrix = coo_array(
            (
                np.concatenate([c for _, c in rows]),
                (
                    np.concatenate([np.full(len(c), k) for k, (c, _) in enumerate(rows)]),
                    np.concatenate([c for c, _ in rows]),
                ),
            ),
            shape=(len(rows), blocks * cell),
        )
        integrality = np.zeros(blocks * cell)
        if drop_rule:
            integrality[index[4].ravel()] = 1
        return cost, LinearConstraint(matrix.tocsr(), lo, hi), integrality

    def _solve(self, drop_rule: bool) -> tuple[np.ndarray, float, float]:
        """The programme's optimum: the solution, its value and the dual bound.

        Raises:
            ValueError: HiGHS did not solve the programme to optimality.
        """
        cost, constraints, integrality = self._programme(drop_rule)
        cell = self.horizon * self.n_streams
        upper = np.full(cost.size, np.inf)
        upper[2 * cell : 3 * cell] = self.q_max
        upper[4 * cell :] = 1.0
        result = milp(
            cost,
            constraints=constraints,
            integrality=integrality,
            bounds=Bounds(np.zeros(cost.size), upper),
            options={"mip_rel_gap": 0.0},
        )
        if result.status != 0:
            msg = f"HiGHS did not solve the plan's programme: {result.message}"
            raise ValueError(msg)
        bound = getattr(result, "mip_dual_bound", None) if drop_rule else None
        return result.x, float(result.fun), float(result.fun if bound is None else bound)

    def exact_plan(self) -> ExactPlan:
        """The cheapest plan, from the mixed-integer programme that states the dynamics exactly."""
        solution, cost, bound = self._solve(drop_rule=True)
        cell = self.horizon * self.n_streams
        allocation = solution[:cell].reshape(self.horizon, self.n_streams)
        return ExactPlan(allocation, cost, bound)

    def relaxed_bound(self) -> tuple[float, float]:
        """The linear programme without the drop rule: its optimum, a lower bound on the task's,
        and the frames it drops from a queue below the cap."""
        solution, cost, _ = self._solve(drop_rule=False)
        cell = self.horizon * self.n_streams
        queue, drop = solution[2 * cell : 3 * cell], solution[3 * cell : 4 * cell]
        early = float(np.sum(drop[queue < self.q_max * (1.0 - 1e-9)]))
        return cost, early

    def run(self, mpc_steps: int = 300) -> list[TrackResult]:
        """Score uniform / myopic / CHC-MPC against the exact optimum, the cheapest plan read
        through the same simulator as every arm; report regret."""
        oracle_cost = float(self._cost_of_open_loop(jnp.asarray(self.exact_plan().allocation)))
        controllers = {
            "uniform": self._cost_of_policy("uniform"),
            "myopic": self._cost_of_policy("myopic"),
            "CHC-MPC": float(self._cost_of_open_loop(self.plan_mpc(steps=mpc_steps))),
        }
        return [
            TrackResult("D-adaptive-cv", name, "regret", cost - oracle_cost)
            for name, cost in controllers.items()
        ]


def track_adaptive_cv(mpc_steps: int = 300) -> list[TrackResult]:
    """Track-D task: sequential GPU-budget allocation across video streams (CHC-MPC vs myopic)."""
    return AdaptiveCVTask().run(mpc_steps=mpc_steps)
