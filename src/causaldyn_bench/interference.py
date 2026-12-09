"""Interference flagship: differentiable Stackelberg zone-incentive game (SUTVA breaks on markets).

Naive causal uplift assumes one zone's incentive does not change other zones' state (SUTVA). In a
marketplace it does -- incentivising a zone pulls drivers *from neighbours*, so a per-zone uplift
over-states the effect and over-allocates budget ("the incentive eats its own advantage"). Here the
platform is a Stackelberg leader over a congestion game of mobile drivers; the equilibrium is a
softmax congestion fixed point, and the leader's allocation is optimised by differentiable bilevel
gradient ascent through it (cf. Stackelberg Congestion Games, arXiv 2209.07618). Equilibrium-aware
CHC realises more rides than the SUTVA-naive one -- which predicts a lift it never realises.

**The oracle is exact.** The game is the one ``chc.games.exact_congestion_allocation`` solves: the
shares ``x / mass = softmax(beta (attract + u - congestion x / mass))``, a lump-sum incentive
``u >= 0`` summing to the budget, and ``sum min(demand, x)`` completed rides. The kink at
``min(demand, x)`` is that objective's own, not an obstacle to it: the solver's vertex enumeration
is over which zones sit at their demand. Its certificate holds for any ``beta * congestion``, and
here the equilibrium is unique (``beta * congestion = 5 < 6``, a contraction), so the rides it
certifies are the ones :meth:`ZoneIncentiveGame.completions` reads. :func:`multistart_allocation`
is the cross-check written here, in float64 and without ``chc``: a projected subgradient ascent
from the even split, every vertex and random points, on an equilibrium solved by Newton's method.
No start may beat the exact optimum, and on the frozen seeds the best start reaches it or falls
short (``tests/test_interference_oracle.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from chc.games import (
    CongestionAllocation,
    exact_congestion_allocation,
    softmax_congestion_equilibrium,
    stackelberg_allocation,
)

from causaldyn_bench.tracks import TrackResult


@dataclass(frozen=True)
class ZoneIncentiveGame:
    """Mobile drivers best-respond to per-zone incentives; the platform allocates a fixed budget."""

    n_zones: int = 8
    driver_mass: float = 8.0
    budget: float = 4.0
    beta: float = 2.5  # driver price-sensitivity (sharpness of the migration response)
    congestion: float = 2.0  # crowding penalty (more drivers in a zone -> lower per-driver value)
    seed: int = 0

    def _demand_attract(self) -> tuple[jax.Array, jax.Array]:
        """Per-zone demand and base attractiveness, anti-correlated to bait the naive allocator."""
        k = jax.random.split(jax.random.key(self.seed), 2)
        demand = 0.4 + 1.6 * jax.random.uniform(k[0], (self.n_zones,))
        # zones drivers already flock to (high attractiveness) tend to be the *already-served* ones,
        # so pulling more drivers there via incentives mostly cannibalises supply.
        attract = 1.5 * demand + 0.3 * jax.random.normal(k[1], (self.n_zones,))
        return demand, attract

    def equilibrium(self, u: jax.Array) -> jax.Array:
        """Follower equilibrium via ``chc.games`` (softmax congestion fixed point) given ``u``.

        ``beta*congestion = 5 < 6``, so the map is certified contracting
        (``chc.research.games.congestion_contraction_certificate``) and the solve converges.
        """
        _, attract = self._demand_attract()
        return softmax_congestion_equilibrium(
            attract, u, self.congestion, self.driver_mass, self.beta
        ).x

    def completions(self, u: jax.Array) -> jax.Array:
        """Total completed rides = sum of min(demand, drivers) over zones at the equilibrium."""
        demand, _ = self._demand_attract()
        return jnp.sum(jnp.minimum(demand, self.equilibrium(u)))

    def naive_allocation(self) -> jax.Array:
        """SUTVA allocation: budget split by each zone's local uplift (d compl_i / d u_i)."""
        zero = jnp.zeros(self.n_zones)
        demand, _ = self._demand_attract()

        def local_completion(u: jax.Array, i: int) -> jax.Array:
            return jnp.minimum(demand[i], self.equilibrium(u)[i])

        grads = jnp.stack([jax.grad(local_completion)(zero, i)[i] for i in range(self.n_zones)])
        weights = jnp.maximum(grads, 0.0)
        return self.budget * weights / (jnp.sum(weights) + 1e-9)

    def optimal_allocation(self, steps: int = 400) -> jax.Array:
        """Equilibrium-aware allocation: bilevel ascent on completions through chc.games."""
        return stackelberg_allocation(self.completions, self.n_zones, self.budget, steps=steps)

    def oracle_allocation(self) -> CongestionAllocation:
        """The split that completes the most rides, found exactly, in float64."""
        demand, attract = (np.asarray(v, dtype=np.float64) for v in self._demand_attract())
        return exact_congestion_allocation(
            attract, demand, self.beta, self.congestion, self.driver_mass, self.budget
        )

    def run(self, steps: int = 400) -> list[TrackResult]:
        """Score no-incentive / naive / equilibrium-CHC by realised-completions regret against the
        exact optimum, read through the same equilibrium solve as every arm."""
        base = float(self.completions(jnp.zeros(self.n_zones)))
        u_naive = self.naive_allocation()
        u_chc = self.optimal_allocation(steps=steps)
        u_oracle = jnp.asarray(self.oracle_allocation().allocation)
        realised = {
            "no-incentive": base,
            "naive-uplift": float(self.completions(u_naive)),
            "equilibrium-CHC": float(self.completions(u_chc)),
        }
        oracle = float(self.completions(u_oracle))
        return [
            TrackResult("D-interference", name, "regret", oracle - value)
            for name, value in realised.items()
        ]


def _shares(
    attract: np.ndarray, u: np.ndarray, beta: float, congestion: float, start: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The equilibrium shares ``s = softmax(beta (attract + u - congestion s))`` by Newton's method
    on ``s - softmax(.)``, whose Jacobian ``I + beta congestion (diag p - p p^T)`` is positive
    definite; with the softmax ``p`` at them."""
    shares = start
    for _ in range(_NEWTON):
        z = beta * (attract + u - congestion * shares)
        p = np.exp(z - z.max())
        p /= p.sum()
        residual = shares - p
        if np.max(np.abs(residual)) <= _SOLVED:
            break
        jacobian = np.eye(shares.size) + beta * congestion * (np.diag(p) - np.outer(p, p))
        shares = shares - np.linalg.solve(jacobian, residual)
    else:
        msg = f"the equilibrium did not solve in {_NEWTON} Newton steps"
        raise ValueError(msg)
    return shares, p


def _project(v: np.ndarray, budget: float) -> np.ndarray:
    """``v``'s Euclidean projection onto ``{u >= 0, sum u = budget}``."""
    ordered = np.sort(v)[::-1]
    excess = np.cumsum(ordered) - budget
    rho = np.flatnonzero(ordered - excess / np.arange(1, v.size + 1) > 0)[-1]
    return np.maximum(v - excess[rho] / (rho + 1), 0.0)


_NEWTON = 100
_SOLVED = 1e-14


def multistart_allocation(
    game: ZoneIncentiveGame, randoms: int = 64, steps: int = 600, seed: int = 0
) -> tuple[float, np.ndarray]:
    """The most rides a projected subgradient ascent finds over the even split, every vertex and
    ``randoms`` Dirichlet points: ``(rides, allocation)``, in float64 and on an equilibrium solved
    here, so it shares no code with ``chc.games`` beyond the game's draw.

    Each ascent's step shrinks geometrically from the budget's quarter to ``1e-5`` of it along the
    normalised subgradient, ``ds/du = (I + beta c J)^(-1) beta J`` with ``J = diag p - p p^T``
    (the implicit function theorem at the equilibrium) times ``mass`` on each zone below its
    demand. A lower bound on the optimum, with no certificate of its own.
    """
    demand, attract = (np.asarray(v, dtype=np.float64) for v in game._demand_attract())
    n, budget, mass = game.n_zones, game.budget, game.driver_mass
    rng = np.random.default_rng(seed)
    starts = [np.full(n, budget / n), *(budget * np.eye(n))]
    starts += [budget * rng.dirichlet(np.ones(n)) for _ in range(randoms)]
    sizes = 0.25 * budget * (1e-5 / 0.25) ** (np.arange(steps) / max(steps - 1, 1))
    best, best_u = -np.inf, starts[0]
    for u in starts:
        shares = np.full(n, 1.0 / n)
        for size in sizes:
            shares, p = _shares(attract, u, game.beta, game.congestion, shares)
            rides = float(np.sum(np.minimum(demand, mass * shares)))
            if rides > best:
                best, best_u = rides, u
            spread = np.diag(p) - np.outer(p, p)
            response = np.linalg.solve(
                np.eye(n) + game.beta * game.congestion * spread, game.beta * spread
            )
            ascent = response.T @ (mass * (mass * shares < demand))
            norm = float(np.linalg.norm(ascent))
            if norm == 0.0:
                break
            u = _project(u + size * ascent / norm, budget)
    return best, best_u


def interference_report(steps: int = 400) -> dict[str, float]:
    """Diagnostics: what the naive allocator predicts vs realises (the interference bias)."""
    game = ZoneIncentiveGame()
    base = float(game.completions(jnp.zeros(game.n_zones)))
    u_naive = game.naive_allocation()
    zero = jnp.zeros(game.n_zones)
    demand, _ = game._demand_attract()
    local_grads = jnp.stack(
        [
            jax.grad(lambda u, i=i: jnp.minimum(demand[i], game.equilibrium(u)[i]))(zero)[i]
            for i in range(game.n_zones)
        ]
    )
    predicted_lift = float(jnp.sum(local_grads * u_naive))  # the naive SUTVA belief
    realised_lift = float(game.completions(u_naive)) - base
    chc_lift = float(game.completions(game.optimal_allocation(steps=steps))) - base
    return {
        "naive_predicted_lift": predicted_lift,
        "naive_realised_lift": realised_lift,
        "chc_realised_lift": chc_lift,
        "interference_bias": predicted_lift - realised_lift,  # SUTVA over-count (completions)
    }


def track_interference(steps: int = 400, seed: int = 0) -> list[TrackResult]:
    """Track-D task: zone-incentive allocation under driver migration (naive vs equilibrium), on
    the zones' demand and attractiveness drawn at ``seed``."""
    return ZoneIncentiveGame(seed=seed).run(steps=steps)
