"""BN5's three certificates, their premises as boxes over a world generator, and the wrong
certificates planted to test the search (:mod:`causaldyn_bench.certificate_search`).

Each certificate is checked on a world the bench writes and whose truth is exact: a closed form, or
a parameter the generator set. All three worlds are linear, so a premise is a range of a parameter
or a switch, and a box holds them all.

* ``ope``: the nominal 95 % interval of :func:`chc.evaluate_plan`. Claim: it holds the plan's
  average cost on at least 95 % of the logs it does not refuse. Premises (the library's: "a
  linear-Gaussian plant and affine policies", the plant's model given, the certificate's own
  refusals): a two-state linear plant with Gaussian noise, an affine Gaussian logger, an affine
  plan, both loops stable, the model either the plant itself or one fitted to the log with its
  whole smoothing correction carried (``model_error = 1``). Truth: the plan's average cost in
  closed form, by the Lyapunov equation.
* ``drift``: the false-alarm bound of :class:`chc.gate.DriftAlarm` on
  :func:`chc.gate.channel_drift_evalues`. Claim: on a channel whose every entry lies within the
  radius of the model's, the alarm sounds by decision ``H`` on at most ``H / A`` of the runs.
  Premises (the function's docstring): a plant affine in the action over one step, any error in
  the model's drift, any noise law independent of the step's dither, a Gaussian dither drawn as
  stated and logged as drawn, applied whole or cut by a box on the action fixed before the draw.
  Truth: every run is a null, so every alarm by ``H`` is a false one. The bound has a
  machine-checked core (``proofs/dither_drift_evalue.v``: the e-values' mean inside the radius,
  clipped or not, and the averaged Shiryaev-Roberts step; the Gaussian integral and the optional
  stopping are cited there), which makes this certificate the one on which the search must find
  nothing.
* ``safety``: the certified steps of :func:`chc.plan.certify_safety`. Claim (its docstring): every
  plant whose channel is within the radius of the model's, its drift the model's, stepped by the
  model's one-step map under the plan's actions from the plan's start, is in the safe set at each
  certified step's state and the next. Premises: a model affine in the state and in the action, a
  relative radius (a channel error that does not move with the state), a barrier affine or
  quadratic, so that the room is read exactly. The claim is universal, so its level is 0: one
  plant that leaves is a break. Truth: the plant's path, by the same RK4 map, with the channel
  drawn on the radius's edge.

What the boxes leave out is listed with each certificate (``not_swept``), with the reason.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chc import AffinePolicy, InfeasibleEvaluation, LinearGaussianPlant, QuadraticCost
from chc.dynamics import LinearDynamics
from chc.evaluation import evaluate_plan
from chc.gate import DecisionLog, DriftAlarm, channel_drift_evalues
from chc.plan import BarrierConstraint, causal_plan, certify_safety
from chc.uncertainty import confounding_robust_inflation
from jax import Array
from scipy.linalg import expm, solve_discrete_lyapunov

from causaldyn_bench.certificate_search import Budget, Certificate, Parameter, Sweep, fixed

TAU = 2.0 * math.pi


def _with(box: tuple[Parameter, ...], *relaxed: Parameter) -> tuple[Parameter, ...]:
    """``box`` with the parameters of ``relaxed`` put in place of those of the same name."""
    by_name = {p.name: p for p in relaxed}
    assert set(by_name) <= {p.name for p in box}, set(by_name) - {p.name for p in box}
    return tuple(by_name.get(p.name, p) for p in box)


def _noise(rng: np.random.Generator, law: str, shape: tuple[int, ...]) -> np.ndarray:
    """Unit-variance draws of ``law``."""
    if law == "gaussian":
        return rng.standard_normal(shape)
    if law == "laplace":
        return rng.laplace(0.0, 1.0 / math.sqrt(2.0), shape)
    if law == "student_t3":
        return rng.standard_t(3.0, shape) / math.sqrt(3.0)
    raise ValueError(f"no noise law {law!r}")


# ── ope: the interval of evaluate_plan ────────────────────────────────────────

OPE_BURN_IN = 500
OPE_TOLERANCE = 0.02  # Track O's gate: coverage within two points of nominal
# method / model / model_error. Inside: the plant itself as the model, or a fitted one whose whole
# correction the interval carries. A fitted model trusted (model_error 0) states a model error of
# zero that it does not have: that is the premise one sweep relaxes.
OPE_ARMS = (
    "mis/exact/0",
    "mis/exact/1",
    "dr/exact/0",
    "dr/exact/1",
    "fqe/exact/0",
    "fqe/exact/1",
    "mis/fitted/1",
    "dr/fitted/1",
    "fqe/fitted/1",
)
OPE_TRUSTED_FIT = ("mis/fitted/0", "dr/fitted/0", "fqe/fitted/0")


def _companion(radius: float, angle: float) -> tuple[float, float]:
    """``(a0, a1)`` of ``z^2 + a1 z + a0``, whose roots are ``radius e^(+-i angle)``."""
    return radius * radius, -2.0 * radius * math.cos(angle)


@dataclass(frozen=True)
class OpeWorld:
    """A plant in companion form, ``x' = A x + b u + w``, ``b = e_2``, so that a gain places the
    closed loop's poles: the logger's and the plan's are parameters of the world."""

    a: np.ndarray
    b: np.ndarray
    noise: float
    logger: AffinePolicy
    plan: AffinePolicy
    cost: QuadraticCost

    @classmethod
    def of(cls, world: Mapping[str, Any]) -> OpeWorld:
        a0, a1 = _companion(world["open_radius"], world["open_angle"])
        a = np.array([[0.0, 1.0], [-a0, -a1]])
        b = np.array([[0.0], [1.0]])

        def gain(radius: float, angle: float) -> np.ndarray:
            c0, c1 = _companion(radius, angle)
            return np.array([[a0 - c0, a1 - c1]])

        dither = world["dither"]
        logger = AffinePolicy(
            gain(world["logger_radius"], world["logger_angle"]),
            np.zeros(1),
            np.array([[dither * dither]]),
        )
        plan = AffinePolicy(
            gain(world["plan_radius"], world["plan_angle"]),
            np.array([world["offset"]]),
            np.zeros((1, 1)),
        )
        cost = QuadraticCost(Q=jnp.eye(2), R=jnp.eye(1), Qf=jnp.eye(2), x_target=jnp.zeros(2))
        return cls(a, b, world["noise"], logger, plan, cost)

    @property
    def plant(self) -> LinearGaussianPlant:
        return LinearGaussianPlant(self.a, self.b, np.zeros(2), self.noise**2 * np.eye(2))

    def truth(self) -> float:
        """The plan's average cost, ``E (x' Q x + u' R u) / 2`` at the stationary law, in closed
        form: the noise enters through its covariance alone, so this holds for every law."""
        k, offset = self.plan.gain, self.plan.offset
        closed = self.a + self.b @ k
        sx = solve_discrete_lyapunov(closed, self.noise**2 * np.eye(2))
        mx = np.linalg.solve(np.eye(2) - closed, self.b @ offset)
        mu = k @ mx + offset
        return 0.5 * float(np.trace(sx) + mx @ mx + np.trace(k @ sx @ k.T) + mu @ mu)

    def logger_spread(self) -> float:
        """The logger's stationary action sd: the unit a clip on its actuator is set in."""
        k = self.logger.gain
        closed = self.a + self.b @ k
        sx = solve_discrete_lyapunov(
            closed, self.b @ self.logger.covariance @ self.b.T + self.noise**2 * np.eye(2)
        )
        return math.sqrt(float((k @ sx @ k.T)[0, 0] + self.logger.covariance[0, 0]))

    def logs(
        self, seeds: Sequence[Sequence[int]], transitions: int, law: str, clip: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """One log per seed, all stepped together: ``(R, T + 1, 2)`` states and ``(R, T, 1)``
        actions as applied, after a burn-in under the logger from rest."""
        steps = OPE_BURN_IN + transitions
        noise = np.empty((len(seeds), steps, 2))
        dither = np.empty((len(seeds), steps))
        for r, seed in enumerate(seeds):
            rng = np.random.default_rng(list(seed))
            dither[r] = rng.standard_normal(steps)
            noise[r] = _noise(rng, law, (steps, 2))
        sigma = math.sqrt(float(self.logger.covariance[0, 0]))
        k = self.logger.gain[0]
        x = np.zeros((len(seeds), steps + 1, 2))
        u = np.empty((len(seeds), steps))
        for t in range(steps):
            command = x[:, t] @ k + sigma * dither[:, t]
            u[:, t] = command if clip is None else np.clip(command, -clip, clip)
            x[:, t + 1] = (
                x[:, t] @ self.a.T + u[:, t, None] * self.b[:, 0] + self.noise * noise[:, t]
            )
        return x[:, OPE_BURN_IN:], u[:, OPE_BURN_IN:, None]


def fitted_plant(x: np.ndarray, u: np.ndarray) -> LinearGaussianPlant:
    """Least squares of ``x'`` on ``(x, u, 1)``, with the residual covariance as the noise: Track
    O's fit."""
    features = np.hstack([x[:-1], u, np.ones((u.shape[0], 1))])
    coef, *_ = np.linalg.lstsq(features, x[1:], rcond=None)
    residual = x[1:] - features @ coef
    noise = residual.T @ residual / (u.shape[0] - features.shape[1])
    return LinearGaussianPlant(coef[:2].T, coef[2:3].T, coef[3], 0.5 * (noise + noise.T))


@dataclass(frozen=True)
class OpeCertificate:
    """``evaluate_plan``'s interval; planted: ``shrink`` narrows every interval about its centre by
    ``factor`` (the library's ``ope`` mutant), ``corner`` does so only on logs of at most 500
    transitions read by ``"fqe"``."""

    key: str
    planted: str | None = None
    factor: float = 1.0

    def level(self, world: Mapping[str, Any]) -> float:
        del world
        return 0.05

    def tolerance(self) -> float:
        return OPE_TOLERANCE

    def _interval(self, low: float, high: float, short_fqe: bool) -> tuple[float, float]:
        if self.planted is None or (self.planted == "corner" and not short_fqe):
            return low, high
        centre, half = 0.5 * (low + high), 0.5 * (high - low)
        return centre - self.factor * half, centre + self.factor * half

    def run(self, world: Mapping[str, Any], seeds: Sequence[Sequence[int]]) -> tuple[int, int]:
        spec = OpeWorld.of(world)
        method, model, model_error = world["arm"].split("/")
        clip = world["logger_clip"]
        x, u = spec.logs(
            seeds,
            world["transitions"],
            world["noise_law"],
            None if clip == "none" else clip * spec.logger_spread(),
        )
        truth = spec.truth()
        short_fqe = world["transitions"] <= 500 and method == "fqe"
        violations = issued = 0
        for r in range(len(seeds)):
            plant = spec.plant if model == "exact" else fitted_plant(x[r], u[r])
            try:
                found = evaluate_plan(
                    {"x": x[r], "u": u[r]},
                    spec.plan,
                    method,
                    plant=plant,
                    cost=spec.cost,
                    model_error=float(model_error),
                )
            except InfeasibleEvaluation:
                continue  # the certificate refused: it claimed nothing on this log
            low, high = self._interval(*found.interval, short_fqe)
            issued += 1
            violations += not low <= truth <= high
        return violations, issued


OPE_BOX: tuple[Parameter, ...] = (
    Parameter("open_radius", 0.3, 1.1),
    Parameter("open_angle", 0.0, math.pi / 2.0),
    Parameter("logger_radius", 0.2, 0.95),
    Parameter("logger_angle", 0.0, math.pi / 2.0),
    Parameter("plan_radius", 0.2, 0.95),
    Parameter("plan_angle", 0.0, math.pi / 2.0),
    Parameter("dither", 0.2, 2.0, "log"),
    Parameter("noise", 0.1, 1.0, "log"),
    Parameter("offset", -1.0, 1.0),
    Parameter("transitions", scale="choice", choices=(500, 1000, 2000, 4000)),
    Parameter("arm", scale="choice", choices=OPE_ARMS),
    fixed("noise_law", "gaussian"),
    fixed("logger_clip", "none"),
)

# ── drift: the false-alarm bound of the channel-drift alarm ───────────────────

ARL = 1000.0


@dataclass(frozen=True)
class DriftCertificate:
    """``DriftAlarm`` on ``channel_drift_evalues``; planted: ``radius`` reads the e-values at the
    radius times ``factor``, so that a channel inside the radius but past that is read as moved;
    ``arl`` runs the alarm at ``A`` times ``factor`` while the level stays ``H / A``."""

    key: str
    planted: str | None = None
    factor: float = 1.0

    def level(self, world: Mapping[str, Any]) -> float:
        return world["horizon"] / ARL

    def tolerance(self) -> float:
        return 0.0

    def run(self, world: Mapping[str, Any], seeds: Sequence[Sequence[int]]) -> tuple[int, int]:
        logging.getLogger("chc.gate").setLevel(logging.ERROR)  # an alarm is the data here
        model_b = np.array([world["channel_1"], world["channel_2"]])
        radius = np.full(2, world["radius"])
        true_b = model_b + radius * np.array([world["edge_1"], world["edge_2"]])
        a = world["drift_radius"] * _rotation(world["drift_angle"])
        model_a = a + world["model_error"] * _rotation(world["model_error_angle"])
        drift = np.array([world["drift_offset"], 0.0])
        gain = np.array([world["gain_1"], world["gain_2"]])
        offset, sigma = world["offset"], world["dither"]
        bound = world["clip"] * (abs(offset) + sigma)
        noise, persistence = world["noise"], world["persistence"]
        scale = world["residual_scale"] * noise
        horizon, drawn_sd = world["horizon"], sigma * (1.0 + world["dither_excess"])
        bend = world["action_nonlinearity"] * scale
        read_radius = radius * (self.factor if self.planted == "radius" else 1.0)
        arl = ARL * (self.factor if self.planted == "arl" else 1.0)
        violations = issued = 0
        for seed in seeds:
            rng = np.random.default_rng(list(seed))
            xi = rng.standard_normal(horizon)
            shocks = _noise(rng, world["noise_law"], (horizon, 2))
            x, w = np.zeros(2), noise * shocks[0]
            applied, saturated = np.empty(horizon), np.empty(horizon, dtype=bool)
            logged, residual = np.empty(horizon), np.empty((horizon, 2))
            for t in range(horizon):
                nominal = float(gain @ x) + offset
                command = nominal + drawn_sd * xi[t]
                applied[t] = min(max(command, -bound), bound)
                saturated[t] = applied[t] != command
                logged[t] = (
                    sigma * xi[t] if world["dither_logged"] == "drawn" else applied[t] - nominal
                )
                if t:
                    w = persistence * w + math.sqrt(1.0 - persistence**2) * noise * shocks[t]
                after = a @ x + true_b * applied[t] + drift + w
                after[0] += bend * (xi[t] ** 2 - 1.0)
                residual[t] = after - model_a @ x - model_b * applied[t]
                x = after
            density = np.exp(-0.5 * (logged / sigma) ** 2) / (sigma * math.sqrt(TAU))
            try:
                log = DecisionLog(applied, density, saturated, logged)
                evalues = channel_drift_evalues(
                    log,
                    residual,
                    dither_scale=sigma,
                    radius=read_radius[:, None],
                    residual_scale=scale,
                )
            except ValueError as refused:
                # the library's own refusal, reachable only outside the box: of a dither that is
                # not drawn at its stated scale, or of a clipped dither logged so far out that its
                # density rounds to zero. No claim is made on this run
                if not str(refused).startswith(
                    ("the dither of action", "a logged propensity must be positive")
                ):
                    raise
                continue
            issued += 1
            violations += DriftAlarm(arl).update(evalues)
        return violations, issued


def _rotation(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s], [s, c]])


DRIFT_BOX: tuple[Parameter, ...] = (
    Parameter("channel_1", -1.0, 1.0),
    Parameter("channel_2", -1.0, 1.0),
    Parameter("radius", 0.0, 0.5),
    Parameter("edge_1", -1.0, 1.0),
    Parameter("edge_2", -1.0, 1.0),
    Parameter("drift_radius", 0.0, 1.0),
    Parameter("drift_angle", 0.0, math.pi),
    Parameter("model_error", 0.0, 1.0),
    Parameter("model_error_angle", 0.0, TAU),
    Parameter("drift_offset", -1.0, 1.0),
    Parameter("gain_1", -0.5, 0.5),
    Parameter("gain_2", -0.5, 0.5),
    Parameter("offset", -2.0, 2.0),
    Parameter("dither", 0.05, 2.0, "log"),
    Parameter("clip", 0.3, 4.0),
    Parameter("noise_law", scale="choice", choices=("gaussian", "laplace", "student_t3")),
    Parameter("noise", 0.05, 2.0, "log"),
    Parameter("persistence", 0.0, 0.95),
    Parameter("residual_scale", 0.2, 5.0, "log"),
    Parameter("horizon", 20, 300, "int"),
    fixed("dither_excess", 0.0),
    fixed("action_nonlinearity", 0.0),
    fixed("dither_logged", "drawn"),
)

# ── safety: the certified steps of certify_safety ─────────────────────────────

SAFETY_TOLERANCE = 1e-9  # h below -this at a certified step is a break; rounding stays above it
SUBSTEPS = 10  # the continuous plant's path is read this many times a step


class HalfPlane(eqx.Module):
    """``h(x) = level - normal . x``: affine, so the audit's room is exact."""

    normal: Array
    level: Array

    def __call__(self, x: Array) -> Array:
        return self.level - self.normal @ x

    def values(self, xs: np.ndarray) -> np.ndarray:
        return float(self.level) - xs @ np.asarray(self.normal)


class Disk(eqx.Module):
    """``h(x) = radius^2 - |x - centre|^2``: quadratic, its curvature one number the audit reads."""

    centre: Array
    radius: Array

    def __call__(self, x: Array) -> Array:
        d = x - self.centre
        return self.radius**2 - d @ d

    def values(self, xs: np.ndarray) -> np.ndarray:
        d = xs - np.asarray(self.centre)
        return float(self.radius) ** 2 - np.sum(d * d, axis=-1)


def rk4_map(a: np.ndarray, b: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """RK4's one-step map of ``x' = A x + B u`` with ``u`` held over the step: ``x_(k+1) = Phi
    x_k + Gamma u_k``, the step :func:`chc.integrate.rollout` takes, in closed form."""
    h = dt * a
    eye = np.eye(a.shape[0])
    phi = eye + h + h @ h / 2.0 + h @ h @ h / 6.0 + h @ h @ h @ h / 24.0
    gamma = dt * (eye + h / 2.0 + h @ h / 6.0 + h @ h @ h / 24.0) @ b
    return phi, gamma


def exact_map(a: np.ndarray, b: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """The exact flow of ``x' = A x + B u`` over ``dt`` with ``u`` held."""
    n, m = b.shape
    block = np.zeros((n + m, n + m))
    block[:n, :n], block[:n, n:] = a * dt, b * dt
    flow = expm(block)
    return flow[:n, :n], flow[:n, n:]


@dataclass(frozen=True)
class SafetyCertificate:
    """``certify_safety``'s certified steps; planted: ``all`` certifies every step (the library's
    ``barrier`` mutant), ``plus_one`` one step past the audit's prefix."""

    key: str
    planted: str | None = None
    factor: float = 1.0

    def level(self, world: Mapping[str, Any]) -> float:
        del world
        return 0.0

    def tolerance(self) -> float:
        return 0.0

    def run(self, world: Mapping[str, Any], seeds: Sequence[Sequence[int]]) -> tuple[int, int]:
        levers, dt, horizon = world["levers"], world["dt"], world["horizon"]
        a = np.array([[world["a11"], world["a12"]], [world["a21"], world["a22"]]])
        b = np.array([[world["b11"], world["b12"]], [world["b21"], world["b22"]]])[:, :levers]
        angle = world["barrier_angle"]
        direction = np.array([math.cos(angle), math.sin(angle)])
        level = world["barrier_level"]
        barrier: HalfPlane | Disk = (
            HalfPlane(jnp.asarray(direction), jnp.asarray(level))
            if world["barrier"] == "halfplane"
            else Disk(jnp.asarray(world["disk_offset"] * level * direction), jnp.asarray(level))
        )
        target = world["target_distance"] * np.array(
            [math.cos(world["target_angle"]), math.sin(world["target_angle"])]
        )
        model = LinearDynamics(jnp.asarray(a), jnp.asarray(b))
        cost = QuadraticCost(
            Q=jnp.eye(2),
            R=world["action_weight"] * jnp.eye(levers),
            Qf=jnp.eye(2),
            x_target=jnp.asarray(target),
        )
        u_max, gamma, share, alpha = (
            world["u_max"],
            world["gamma"],
            world["cvar_gap"],
            world["alpha"],
        )
        held = (
            BarrierConstraint(barrier, alpha=alpha, gamma=gamma, cvar_gap=share)
            if world["held"] == "held"
            else None
        )
        start = jnp.zeros(2)
        plan = causal_plan(model, start, cost, dt, horizon, -u_max, u_max, barrier=held)
        audit = certify_safety(
            plan, model, barrier, dt, alpha=alpha, gamma=gamma, cvar_gap=share, u_max=u_max
        )
        certified = {
            None: audit.certified_steps,
            "all": horizon,
            "plus_one": min(horizon, audit.certified_steps + 1),
        }[self.planted]
        if certified == 0:
            return 0, 0
        radius = confounding_robust_inflation(share, 0.0, gamma) * float(np.linalg.norm(b, 2))
        actions = np.asarray(plan.actions, dtype=np.float64)
        true_a = a + world["drift_miss"] * _rotation(world["drift_miss_angle"])
        violations = 0
        for seed in seeds:
            rng = np.random.default_rng(list(seed))
            draw = rng.standard_normal((2, levers))
            channel = b + world["channel_edge"] * radius * draw / np.linalg.norm(draw, 2)
            least = self._least(
                true_a, channel, dt, actions[:certified], world["plant_map"], barrier
            )
            violations += least < -SAFETY_TOLERANCE
        # The planner and the audit hold dt, the box and the levels as static arguments, so every
        # world compiles anew; without this every world's compiled code stays, 15 to 45 MB each.
        jax.clear_caches()
        return violations, len(seeds)

    @staticmethod
    def _least(
        a: np.ndarray,
        b: np.ndarray,
        dt: float,
        actions: np.ndarray,
        plant_map: str,
        barrier: HalfPlane | Disk,
    ) -> float:
        """The least ``h`` the plant reaches at the certified steps' states and the next: by the
        model's map, or, outside the box, along the exact flow at ``SUBSTEPS`` points a step."""
        if plant_map == "model":
            phi, gamma = rk4_map(a, b, dt)
            reads = 1
        else:
            phi, gamma = exact_map(a, b, dt / SUBSTEPS)
            reads = SUBSTEPS
        x = np.zeros(a.shape[0])
        path = [x]
        for u in actions:
            for _ in range(reads):
                x = phi @ x + gamma @ u
                path.append(x)
        return float(np.min(barrier.values(np.array(path))))


SAFETY_BOX: tuple[Parameter, ...] = (
    Parameter("a11", -1.0, 1.0),
    Parameter("a12", -1.0, 1.0),
    Parameter("a21", -1.0, 1.0),
    Parameter("a22", -1.0, 1.0),
    Parameter("levers", scale="choice", choices=(1, 2)),
    Parameter("b11", -1.5, 1.5),
    Parameter("b12", -1.5, 1.5),
    Parameter("b21", -1.5, 1.5),
    Parameter("b22", -1.5, 1.5),
    Parameter("dt", 0.05, 0.3),
    Parameter("horizon", scale="choice", choices=(10, 20, 30)),
    Parameter("barrier", scale="choice", choices=("halfplane", "disk")),
    Parameter("barrier_angle", 0.0, TAU),
    Parameter("barrier_level", 0.2, 2.0),
    Parameter("disk_offset", 0.0, 0.8),
    Parameter("target_distance", 0.0, 4.0),
    Parameter("target_angle", 0.0, TAU),
    Parameter("action_weight", 1e-3, 1.0, "log"),
    Parameter("u_max", 0.5, 5.0),
    Parameter("gamma", 1.0, 4.0),
    Parameter("cvar_gap", 0.05, 1.0),
    Parameter("alpha", 0.1, 5.0),
    Parameter("held", scale="choice", choices=("free", "held")),
    fixed("channel_edge", 1.0),
    fixed("drift_miss", 0.0),
    fixed("drift_miss_angle", 0.0),
    fixed("plant_map", "model"),
)

# ── the frozen budgets and sweeps ─────────────────────────────────────────────

INSIDE = "the certificate's premises"


@dataclass(frozen=True)
class Spec:
    key: str
    claim: str
    level: str
    tolerance: float  # the confirmation's null is the level plus this
    tolerance_reason: str
    truth: str
    premises: tuple[str, ...]
    not_swept: tuple[str, ...]
    sweeps: tuple[Sweep, ...]

    def record(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "claim": self.claim,
            "level": self.level,
            "tolerance": self.tolerance,
            "tolerance_reason": self.tolerance_reason,
            "truth": self.truth,
            "premises": list(self.premises),
            "not_swept": list(self.not_swept),
            "sweeps": [
                {
                    "name": s.name,
                    "premise": s.premise,
                    "box": [
                        {
                            "name": p.name,
                            "scale": p.scale,
                            **(
                                {"choices": list(p.choices)}
                                if p.scale == "choice"
                                else {"low": p.low, "high": p.high}
                            ),
                        }
                        for p in s.box
                    ],
                    "budget": {
                        **asdict(s.budget),
                        "replicates_total": s.budget.replicates_total(),
                    },
                }
                for s in self.sweeps
            ],
        }


def _budget(
    random_points: int, generations: int, generation_points: int, replicates: int,
    shortlist: int, shortlist_replicates: int, confirm_replicates: int,
) -> Budget:  # fmt: skip
    return Budget(
        random_points=random_points,
        generations=generations,
        generation_points=generation_points,
        replicates=replicates,
        elite=0.1,
        step=0.7,
        spread_floor=0.02,
        shortlist=shortlist,
        shortlist_replicates=shortlist_replicates,
        confirm_replicates=confirm_replicates,
    )


OPE_INSIDE = _budget(5000, 20, 250, 20, 20, 400, 5000)
OPE_OUTSIDE = _budget(1000, 10, 100, 20, 10, 400, 3000)
DRIFT_INSIDE = _budget(5000, 20, 250, 50, 20, 1000, 10000)
DRIFT_OUTSIDE = _budget(1000, 10, 100, 50, 10, 1000, 5000)
SAFETY_INSIDE = _budget(3000, 10, 200, 20, 20, 500, 2000)
SAFETY_OUTSIDE = _budget(800, 5, 100, 20, 10, 500, 2000)

SPECS: tuple[Spec, ...] = (
    Spec(
        key="ope",
        claim="evaluate_plan's nominal 95 % interval holds the plan's average cost",
        level="0.05: the share of logs, among those the certificate does not refuse, whose "
        "interval misses the truth",
        tolerance=OPE_TOLERANCE,
        tolerance_reason="tested against 0.05 + 0.02 = 0.07: one calibration standard across the "
        "bench. Track O's gate already accepts coverage within two points of nominal, so a "
        "finite-sample undercoverage under two points is not a defect to turn into a library "
        "test. The raw violation rate and the test against 0.05 alone are reported beside it.",
        truth="the deterministic plan's stationary average cost (x'Qx + u'Ru)/2, Q = I, R = 1, by "
        "the discrete Lyapunov equation; exact",
        premises=(
            "a linear plant, two states, one action, companion form with b = e2",
            "Gaussian state noise, independent of the past",
            "an affine Gaussian logger, its closed loop stable (pole radius at most 0.95)",
            "an affine deterministic plan, its closed loop stable (pole radius at most 0.95)",
            "the model is the plant, or fitted to the log with its correction carried "
            "(model_error = 1)",
            "refusals by certify_evaluation are no claim",
        ),
        not_swept=(
            "a plant nonlinear in the state: its truth has no closed form, and a Monte Carlo "
            "truth is a later extension",
            "more states or actions: the box holds two states and one action",
        ),
        sweeps=(
            Sweep("inside", INSIDE, OPE_BOX, OPE_INSIDE),
            Sweep(
                "noise_law",
                "Gaussian noise: Laplace or Student t(3) of the same variance",
                _with(
                    OPE_BOX,
                    Parameter("noise_law", scale="choice", choices=("laplace", "student_t3")),
                ),
                OPE_OUTSIDE,
            ),
            Sweep(
                "logger_clip",
                "an affine Gaussian logger: its actuator clips at 0.5 to 3 of its own action sd, "
                "and the log holds the action as applied",
                _with(OPE_BOX, Parameter("logger_clip", 0.5, 3.0, "log")),
                OPE_OUTSIDE,
            ),
            Sweep(
                "model_error",
                "the model's error carried: a fitted model trusted (model_error = 0)",
                _with(OPE_BOX, Parameter("arm", scale="choice", choices=OPE_TRUSTED_FIT)),
                OPE_OUTSIDE,
            ),
        ),
    ),
    Spec(
        key="drift",
        claim="DriftAlarm on channel_drift_evalues sounds by decision H on at most H / A of the "
        "runs while every entry of the channel lies within its radius of the model's",
        level=f"H / A, A = {ARL:g}, H the world's horizon (20 to 300)",
        tolerance=0.0,
        tolerance_reason="none: H / A is a proved bound, not an asymptotic level, so any excess "
        "over it is a break",
        truth="every run is a null by construction: the generator puts the channel inside the "
        "radius, so every alarm by H is false; exact",
        premises=(
            "a plant affine in the action over one step, two states, one action",
            "any error of the model's drift: state matrix and a constant",
            "any noise law independent of the step's dither: Gaussian, Laplace, Student t(3), "
            "AR(1) up to 0.95",
            "a Gaussian dither drawn at its stated scale and logged as drawn",
            "the action applied whole or cut by a box fixed before the draw",
            "the channel within the radius, up to its edge",
            "machine-checked core: proofs/dither_drift_evalue.v (the Gaussian integral and "
            "optional stopping cited there)",
        ),
        not_swept=(
            "several actions and a projection that couples them: the box holds one action",
            "a channel outside its radius: there an alarm is the monitor's power, not a silent "
            "failure",
        ),
        sweeps=(
            Sweep("inside", INSIDE, DRIFT_BOX, DRIFT_INSIDE),
            Sweep(
                "dither_scale",
                "a dither drawn at its stated scale: drawn up to 10 % wider than stated",
                _with(DRIFT_BOX, Parameter("dither_excess", 0.0, 0.1)),
                DRIFT_OUTSIDE,
            ),
            Sweep(
                "action_nonlinear",
                "a plant affine in the action: the first state also moves by "
                "eta (xi^2 - 1) residual scales, eta up to 1",
                _with(DRIFT_BOX, Parameter("action_nonlinearity", 0.0, 1.0)),
                DRIFT_OUTSIDE,
            ),
            Sweep(
                "dither_logged",
                "a dither logged as drawn: logged as applied, what the clip left of it",
                _with(DRIFT_BOX, fixed("dither_logged", "applied")),
                DRIFT_OUTSIDE,
            ),
        ),
    ),
    Spec(
        key="safety",
        claim="certify_safety: every plant whose channel is within the radius of the model's, its "
        "drift the model's, stepped by the model's map under the plan's actions, is in the safe "
        "set at each certified step's state and the next",
        level=f"0: a universal claim; a certified step with h below -{SAFETY_TOLERANCE:g} is a "
        "break",
        tolerance=0.0,
        tolerance_reason="none: the claim is universal, so one plant that leaves is a break",
        truth="the plant's path by RK4's map in closed form, its channel drawn uniformly in "
        "direction on the radius's edge (an operator-norm sphere); exact up to rounding",
        premises=(
            "a model affine in the state and the action, two states, one or two levers",
            "a relative radius, (gamma - 1)/(gamma + 1) cvar_gap ||B||_2, which does not move "
            "with the state",
            "a barrier affine (half-plane) or quadratic (disk), so the room is read exactly",
            "the plant's drift the model's, stepped by the model's RK4 map",
            "the plan free or held at the barrier by causal_plan; audited with the plan's box "
            "as u_max",
        ),
        not_swept=(
            "an absolute radius (ChannelSensitivity) and the drift_error bound: experimental or "
            "fit-bound, left to a later box",
            "a barrier neither affine nor quadratic: its room is first order only, by the "
            "docstring",
        ),
        sweeps=(
            Sweep("inside", INSIDE, SAFETY_BOX, SAFETY_INSIDE),
            Sweep(
                "channel_outside",
                "the channel within the radius: up to twice the radius from the model's",
                _with(SAFETY_BOX, Parameter("channel_edge", 1.0, 2.0)),
                SAFETY_OUTSIDE,
            ),
            Sweep(
                "drift_error",
                "the plant's drift the model's: its state matrix off by up to 0.5 in a rotation",
                _with(
                    SAFETY_BOX,
                    Parameter("drift_miss", 0.0, 0.5),
                    Parameter("drift_miss_angle", 0.0, TAU),
                ),
                SAFETY_OUTSIDE,
            ),
            Sweep(
                "continuous_plant",
                "the plant stepped by the model's map: the exact flow, read at ten points a step",
                _with(SAFETY_BOX, fixed("plant_map", "continuous")),
                SAFETY_OUTSIDE,
            ),
        ),
    ),
)

_CERTIFICATES = {"ope": OpeCertificate, "drift": DriftCertificate, "safety": SafetyCertificate}
PLANTED = {"ope": ("shrink", "corner"), "drift": ("radius", "arl"), "safety": ("all", "plus_one")}


def resolve(key: str) -> Certificate:
    """``"ope"``, or a planted wrong certificate ``"ope@shrink:0.8"``."""
    name, _, plant = key.partition("@")
    if not plant:
        return _CERTIFICATES[name](key)
    kind, _, factor = plant.partition(":")
    if kind not in PLANTED[name]:
        raise ValueError(f"no planted {kind!r} for {name!r}; there are {PLANTED[name]}")
    return _CERTIFICATES[name](key, kind, float(factor or 1.0))
