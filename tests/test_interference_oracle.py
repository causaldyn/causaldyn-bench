"""D-interference's oracle is exact: the game is the one ``chc.games.exact_congestion_allocation``
solves, its equilibrium written here agrees with the library's, the bench's own multi-start search
never passes the exact optimum and reaches it, and no arm reads below it."""

import jax.numpy as jnp
import numpy as np
import pytest
from chc.games import softmax_congestion_equilibrium

from causaldyn_bench.interference import ZoneIncentiveGame, _shares, multistart_allocation
from causaldyn_bench.leaderboard import FLOAT32_ROUNDING


def test_the_equilibrium_written_here_is_the_librarys() -> None:
    game = ZoneIncentiveGame(seed=4)
    _, attract = (np.asarray(v, dtype=np.float64) for v in game._demand_attract())
    u = game.budget * np.random.default_rng(1).dirichlet(np.ones(game.n_zones))
    here, _ = _shares(attract, u, game.beta, game.congestion, np.full(game.n_zones, 1 / 8))
    library = softmax_congestion_equilibrium(
        jnp.asarray(attract), jnp.asarray(u), game.congestion, game.driver_mass, game.beta
    ).x
    np.testing.assert_allclose(game.driver_mass * here, np.asarray(library), atol=1e-5)


@pytest.mark.parametrize("seed", [1, 8])
def test_the_multistart_reaches_the_exact_optimum_and_never_passes_it(seed: int) -> None:
    """Seed 1 completes every ride, 8.0; seed 8 leaves rides undone at the optimum, where the
    subgradient ascent ends within 1e-5 of it."""
    game = ZoneIncentiveGame(seed=seed)
    exact = game.oracle_allocation()
    found, allocation = multistart_allocation(game)
    assert found <= exact.value + 1e-12
    assert found == pytest.approx(exact.value, abs=1e-5)
    assert allocation.min() >= 0.0 and allocation.sum() == pytest.approx(game.budget)


def test_the_exact_allocation_completes_its_value_through_the_games_solve() -> None:
    game = ZoneIncentiveGame(seed=8)
    exact = game.oracle_allocation()
    assert exact.allocation.min() >= 0.0
    assert exact.allocation.sum() == pytest.approx(game.budget)
    assert float(game.completions(jnp.asarray(exact.allocation))) == pytest.approx(
        exact.value, abs=1e-5
    )


def test_no_arm_reads_below_the_exact_optimum() -> None:
    regrets = {r.method: r.value for r in ZoneIncentiveGame(seed=8).run()}
    assert all(regret >= -FLOAT32_ROUNDING for regret in regrets.values())
    if jnp.zeros(()).dtype == jnp.float64:
        # at x64 the ascent reaches the optimum on seed 8, to rounding
        assert regrets["equilibrium-CHC"] == pytest.approx(0.0, abs=1e-12)
    else:
        assert regrets["equilibrium-CHC"] > 0.0  # in float32 it ends short of it
