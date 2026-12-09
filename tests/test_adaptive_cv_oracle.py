"""D-adaptive-cv's oracle is exact: the mixed-integer programme's optimum is Maxima's on an instance
small enough for exact rationals, no plan on a grid beats it there, its plan costs what the
programme says in the simulator every arm is scored on, and no arm beats it."""

from dataclasses import dataclass
from itertools import product

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from causaldyn_bench.adaptive_cv import AdaptiveCVTask
from causaldyn_bench.leaderboard import FLOAT32_ROUNDING


@dataclass(frozen=True)
class _Tiny(AdaptiveCVTask):
    """``scripts/adaptive_cv_milp.mac``'s instance: two streams, two ticks, a drop as dear as a
    tick of waiting."""

    n_streams: int = 2
    horizon: int = 2
    budget: float = 1.0
    throughput: float = 2.0
    q_max: float = 2.0
    c_latency: float = 1.0
    c_drop: float = 1.0

    def arrivals(self) -> jax.Array:
        return jnp.array([[3.0, 1.0], [2.0, 4.0]])

    def weights(self) -> jax.Array:
        return jnp.array([3.0, 1.0])


def test_the_programme_and_its_relaxation_are_maximas_on_a_small_instance() -> None:
    """Maxima: the exact optimum 12, the minimum over the 16 settings of the drop rule's binaries;
    the relaxation 8, where an early drop pays."""
    tiny = _Tiny()
    plan = tiny.exact_plan()
    relaxed, early = tiny.relaxed_bound()
    assert plan.cost == pytest.approx(12.0, abs=1e-9)
    assert plan.bound == pytest.approx(12.0, abs=1e-9)
    assert relaxed == pytest.approx(8.0, abs=1e-9)
    assert early > 0.0


def test_no_plan_on_a_grid_beats_the_programme_on_a_small_instance() -> None:
    """Every split of each tick's budget on a 0.01 grid costs at least the programme's optimum in
    the simulator, and the grid's best reaches it."""
    tiny = _Tiny()
    cost = jax.jit(tiny._cost_of_open_loop)
    grid = np.linspace(0.0, 1.0, 101)
    costs = [
        float(cost(jnp.array([[a, 1.0 - a], [b, 1.0 - b]]))) for a, b in product(grid, repeat=2)
    ]
    assert min(costs) == pytest.approx(tiny.exact_plan().cost, abs=1e-5)


@pytest.fixture(scope="module")
def shipped() -> AdaptiveCVTask:
    return AdaptiveCVTask()


def test_the_plan_costs_what_the_programme_says_in_the_simulator(shipped: AdaptiveCVTask) -> None:
    plan = shipped.exact_plan()
    assert plan.bound == pytest.approx(plan.cost, rel=1e-9)
    np.testing.assert_allclose(plan.allocation.sum(axis=1), shipped.budget, rtol=1e-9)
    assert plan.allocation.min() >= -1e-9
    read = float(shipped._cost_of_open_loop(jnp.asarray(plan.allocation)))
    assert read == pytest.approx(plan.cost, rel=1e-6)
    relaxed, _ = shipped.relaxed_bound()
    assert relaxed <= plan.cost + 1e-9


def test_no_arm_beats_the_exact_plan(shipped: AdaptiveCVTask) -> None:
    regrets = {r.method: r.value for r in shipped.run()}
    assert set(regrets) == {"uniform", "myopic", "CHC-MPC"}
    assert all(regret >= -FLOAT32_ROUNDING for regret in regrets.values())
    assert regrets["CHC-MPC"] < regrets["myopic"] < regrets["uniform"]
