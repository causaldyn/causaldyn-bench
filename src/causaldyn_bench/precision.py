"""Float32 against x64 on one pinned instance per track: what JAX's default precision costs each
track's decision metric, and which arms change rank.

A seed names a dataset only at a fixed dtype: ``jax.random`` spends 64 threefry bits on a float64
draw and 32 on a float32 one, so under ``JAX_ENABLE_X64=1`` the same seed draws another Monte-Carlo
instance, not a rounder copy of the same one (``.github/workflows/ci.yml``). A float32 run and an
x64 run of a seed therefore differ by the instance and the precision at once. :func:`pin_draws`
takes the instance out: every ``jax.random`` draw is made at 64 bits and, in a float32 process,
cast to 32, eagerly or, under a trace, through a host callback. The float32 instance is then the
cast of the x64 one, and a gap is the precision's alone. A draw from numpy is float64 at both
precisions and is cast where it enters JAX; Gymnasium's pendulum steps in numpy at both. Every
pinned draw is logged by its sampler, its shape and the SHA-256 of its 32-bit cast, and
:func:`compare` refuses runs whose instances' logs differ. A draw scaled by a float input, a bound
or a mean computed at the process's precision, carries that precision's rounding, and is logged
by the SHA-256 of its key and integer inputs instead: its stream is pinned, its values are not.

JAX reads its precision once per process, so each precision is a process of its own. ::

    python -m causaldyn_bench.precision run                   # results/precision_runs/float32.json
    JAX_ENABLE_X64=1 python -m causaldyn_bench.precision run  # results/precision_runs/x64.json
    python -m causaldyn_bench.precision render                # results/precision.{md,json}

The instance is seed 1, the first of the frozen board's seeds (``results/leaderboard_seeds.json``),
for every seeded track of :data:`~causaldyn_bench.leaderboard.SEEDED`; seed 1 of their own seeds
for Track L and Track J; and the adaptive-CV task's one instance, which draws nothing. x64 is the
reference. C, G and J are scored against an exact truth, so each prints its error against it at
both precisions. What cannot be pinned is :data:`NOT_PINNED`, with the reason.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import hashlib
import importlib.metadata
import inspect
import json
import time
from collections.abc import Callable, Generator, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from causaldyn_bench.adaptive_cv import track_adaptive_cv
from causaldyn_bench.dcbo_track import track_dcbo_by_seed
from causaldyn_bench.leaderboard import RUNS, SEEDED, Design
from causaldyn_bench.tracks import TrackResult, fit_dynamics_models

PRECISION_RUNS = "results/precision_runs"
DYNAMICS = "dynamics models"  # Tracks A, B and D-planner read the models fitted on this instance
# Tracks scored against an exact truth: their metric is the error against it.
EXACT_TRUTH = (
    "C-effect",
    "G-effect",
    "G-payoff",
    "J-causal-identification-pendulum",
)
# Tracks the table leaves out, each with the reason its instance cannot be pinned.
NOT_PINNED: tuple[tuple[str, str], ...] = (
    (
        "E-systems",
        "a latency, not a draw: the precision changes the compiled kernels being timed, and a "
        "timing needs a quiet machine, so the board keeps its old latencies",
    ),
    (
        "D-causal and the BOPTEST tracks",
        "the instance is a live emulator's trajectory served by BOPTEST-Service: no seed draws "
        "it, the service is outside this process, and its float32 run was retracted (README)",
    ),
    (
        "M v2's external arms (Meridian, PyMC-Marketing, Robyn, Orbit)",
        "each is fitted in an environment of its own at its own precision; the bench's JAX flag "
        "reaches neither the arm's sampler nor its arithmetic",
    ),
    (
        "Tracks O, P, Q, M v2 and the paper tables",
        "pinnable, not pinned here: each is a report of its own, 64-bit by its recipe, over "
        "hundreds of replicates rather than one instance",
    ),
)
_WIDEST = {"f": np.dtype(np.float64), "i": np.dtype(np.int64), "c": np.dtype(np.complex128)}
_WIDE = {
    np.dtype(np.float64): np.dtype(np.float32),
    np.dtype(np.int64): np.dtype(np.int32),
    np.dtype(np.uint64): np.dtype(np.uint32),
    np.dtype(np.complex128): np.dtype(np.complex64),
}
SAMPLERS = (
    "ball",
    "bernoulli",
    "beta",
    "binomial",
    "bits",
    "categorical",
    "cauchy",
    "chisquare",
    "choice",
    "dirichlet",
    "double_sided_maxwell",
    "exponential",
    "f",
    "gamma",
    "generalized_normal",
    "geometric",
    "gumbel",
    "laplace",
    "loggamma",
    "logistic",
    "lognormal",
    "maxwell",
    "multinomial",
    "multivariate_normal",
    "normal",
    "orthogonal",
    "pareto",
    "permutation",
    "poisson",
    "rademacher",
    "randint",
    "rayleigh",
    "t",
    "triangular",
    "truncated_normal",
    "uniform",
    "wald",
    "weibull_min",
)


def x64() -> bool:
    """Whether this process runs JAX at 64 bits."""
    return bool(jnp.zeros(()).dtype == jnp.float64)


def _pinned(name: str, sampler: Callable[..., Any], log: list[str]) -> Callable[..., Any]:
    """``sampler`` drawing at 64 bits and returning this process's precision, logging each draw.

    Every input that sets the width of a draw is widened, since each takes the process's precision
    somewhere: an explicit float or signed-integer ``dtype`` (equinox asks for its default float, so
    a layer's initialisation would otherwise be another draw at each precision) and every float
    array argument (``bernoulli`` draws at its ``p``'s dtype). The result is cast to the dtype the
    caller would have got. A key travels as its data, since a host callback takes arrays only, and
    is wrapped again on the host.
    """
    signature = inspect.signature(sampler)

    @functools.wraps(sampler)
    def draw(*args: Any, **kwargs: Any) -> Any:
        arguments = signature.bind(*args, **kwargs).arguments
        requested = arguments.get("dtype")
        if requested is not None:
            requested = np.dtype(requested)
            arguments["dtype"] = _WIDEST.get(requested.kind, requested)
        leaves, tree = jax.tree_util.tree_flatten(arguments)
        held = [isinstance(leaf, (jax.Array, np.ndarray)) for leaf in leaves]
        arrays = [leaf for leaf, is_array in zip(leaves, held, strict=True) if is_array]
        impls = [
            jax.random.key_impl(a) if jnp.issubdtype(a.dtype, jax.dtypes.prng_key) else None
            for a in arrays
        ]
        floats = [
            impl is None and np.dtype(a.dtype).kind == "f"
            for a, impl in zip(arrays, impls, strict=True)
        ]
        wide_in = [
            np.dtype(np.float64) if is_float else a.dtype
            for a, is_float in zip(arrays, floats, strict=True)
        ]

        def call(*values: Any) -> Any:
            it = iter(values)
            return sampler(
                **jax.tree_util.tree_unflatten(
                    tree,
                    [
                        next(it) if is_array else leaf
                        for leaf, is_array in zip(leaves, held, strict=True)
                    ],
                )
            )

        with jax.enable_x64(True):
            wide = jax.eval_shape(
                call,
                *(jax.ShapeDtypeStruct(a.shape, d) for a, d in zip(arrays, wide_in, strict=True)),
            )
        target = np.dtype(wide.dtype) if requested is None else requested
        out = jax.ShapeDtypeStruct(wide.shape, target if x64() else _WIDE.get(target, target))
        data = [
            a if impl is None else jax.random.key_data(a)
            for a, impl in zip(arrays, impls, strict=True)
        ]

        def host(*values: Any) -> np.ndarray:
            inputs = [
                jax.random.wrap_key_data(jnp.asarray(v), impl=impl)
                if impl is not None
                else np.asarray(v).astype(d)
                for v, impl, d in zip(values, impls, wide_in, strict=True)
            ]
            with jax.enable_x64(True):
                drawn = np.asarray(call(*inputs))
            if any(floats):
                # A bound or a mean computed at the process's precision moves the values by its
                # rounding; the stream is the same where the key and every other input are.
                seen = b"".join(
                    np.asarray(v).tobytes()
                    for v, is_float in zip(values, floats, strict=True)
                    if not is_float
                )
                line = f"{name} {drawn.shape} inputs {hashlib.sha256(seen).hexdigest()}"
            else:
                narrow = drawn.astype(_WIDE.get(drawn.dtype, drawn.dtype))
                line = f"{name} {drawn.shape} {hashlib.sha256(narrow.tobytes()).hexdigest()}"
            log.append(line)
            return drawn.astype(out.dtype)

        if any(isinstance(d, Tracer) for d in data):
            return jax.pure_callback(host, out, *data, vmap_method="sequential")
        return jnp.asarray(host(*(np.asarray(d) for d in data)))

    return draw


@contextlib.contextmanager
def pin_draws() -> Generator[list[str]]:
    """Make every ``jax.random`` draw of :data:`SAMPLERS` at float64, cast to this process's
    precision, for the duration; yield the log the draws append to."""
    log: list[str] = []
    originals = {name: getattr(jax.random, name) for name in SAMPLERS}
    try:
        for name, sampler in originals.items():
            setattr(jax.random, name, _pinned(name, sampler, log))
        yield log
    finally:
        for name, sampler in originals.items():
            setattr(jax.random, name, sampler)


def instances(seed: int) -> list[tuple[str, Callable[[dict[str, Any]], Any]]]:
    """The pinned instances by name, each a call on the dynamics models fitted at ``seed``: the
    board's seeded tracks at ``seed``, Track L and Track J at ``seed`` of their own, and the
    adaptive-CV task. Track J needs the ``gym`` extra."""
    from causaldyn_bench.pendulum_causal import track_pendulum_causal

    def bound(run: Callable[[dict[str, Any], int], list[TrackResult]]) -> Callable[..., Any]:
        return lambda models: run(models, seed)

    return [
        *((name, bound(run)) for name, run in SEEDED),
        ("D-adaptive-cv", lambda models: track_adaptive_cv()),
        ("L", lambda models: [r for _, r in track_dcbo_by_seed(seeds=(seed,))]),
        ("J", lambda models: track_pendulum_causal(seeds=(seed,))),
    ]


def _summary(log: Sequence[str], seconds: float) -> dict[str, Any]:
    """An instance's draws: how many, and one digest over their sorted lines, which a host
    callback may append in another order than the eager run would."""
    joined = "\n".join(sorted(log)).encode()
    return {"draws": len(log), "digest": hashlib.sha256(joined).hexdigest(), "seconds": seconds}


def run(seed: int, steps: int = 1500) -> dict[str, Any]:
    """Every instance at ``seed`` under :func:`pin_draws`, at this process's precision: its rows,
    and each instance's draw summary and wall-clock (recorded, not quoted: no run here is on a
    quiet machine)."""
    start = time.perf_counter()
    summaries: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    with pin_draws() as log:
        t0 = time.perf_counter()
        models = fit_dynamics_models(seed, steps)
        summaries[DYNAMICS] = _summary(log, time.perf_counter() - t0)
        for name, call in instances(seed):
            log.clear()
            t0 = time.perf_counter()
            results = call(models)
            summaries[name] = _summary(log, time.perf_counter() - t0)
            rows += [{"instance": name, **asdict(r)} for r in results]
    return {
        "seed": seed,
        "x64": x64(),
        "chc": importlib.metadata.version("causal-hybrid-control"),
        "jax": jax.__version__,
        "seconds": time.perf_counter() - start,
        "instances": summaries,
        "rows": rows,
    }


def write_run(seed: int, runs: Path = Path(PRECISION_RUNS)) -> Path:
    """Write :func:`run` at ``seed`` to ``runs``, named by this process's precision."""
    payload = run(seed)
    runs.mkdir(parents=True, exist_ok=True)
    out = runs / ("x64.json" if payload["x64"] else "float32.json")
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return out


def _ranks(values: dict[str, float], lower_is_better: bool) -> dict[str, int]:
    """Each arm's rank, 1 plus the number of arms strictly better, so a tie shares its rank."""
    sign = 1.0 if lower_is_better else -1.0
    return {m: 1 + sum(sign * w < sign * v for w in values.values()) for m, v in values.items()}


def _board_rows(board: Path, seed: int) -> dict[tuple[str, str], float]:
    """The frozen board's float32 rows at ``seed``, drawn there without the pin; none when the
    run is not there."""
    path = board / f"seed-{seed}.json"
    if not path.exists():
        return {}
    return {(r["track"], r["method"]): r["value"] for r in json.loads(path.read_text())["rows"]}


def compare(
    reference: dict[str, Any], narrow: dict[str, Any], board: Path = Path(RUNS)
) -> dict[str, Any]:
    """The precision table: per track and arm the x64 value, the float32 value, the gap
    (float32 less x64) and the rank at each, each rank change, the board's unpinned seed-1 row
    beside, and the error against the truth at both precisions on :data:`EXACT_TRUTH`.

    Raises:
        ValueError: the runs are not one x64 and one float32 run of one seed on one library, an
            instance's draws differ between them (the pin failed), or their rows differ.
    """
    if not reference["x64"] or narrow["x64"]:
        msg = "compare takes the x64 run first and the float32 run second"
        raise ValueError(msg)
    for key in ("seed", "chc", "jax"):
        if reference[key] != narrow[key]:
            msg = f"the runs differ in {key}: {reference[key]!r} and {narrow[key]!r}"
            raise ValueError(msg)
    for name, summary in reference["instances"].items():
        other = narrow["instances"].get(name)
        if other is None or (other["draws"], other["digest"]) != (
            summary["draws"],
            summary["digest"],
        ):
            msg = f"instance {name!r} drew differently at the two precisions: not pinned"
            raise ValueError(msg)
    wide = {(r["track"], r["method"]): r for r in reference["rows"]}
    cast = {(r["track"], r["method"]): r for r in narrow["rows"]}
    if set(wide) != set(cast):
        msg = f"the runs' rows differ: {sorted(set(wide) ^ set(cast))}"
        raise ValueError(msg)
    unpinned = _board_rows(board, reference["seed"])
    tracks: dict[str, list[tuple[str, str]]] = {}
    for key in wide:
        tracks.setdefault(key[0], []).append(key)
    out: list[dict[str, Any]] = []
    for track, keys in tracks.items():
        first = wide[keys[0]]
        lower = first["lower_is_better"]
        at64 = {m: wide[t, m]["value"] for t, m in keys}
        at32 = {m: cast[t, m]["value"] for t, m in keys}
        rank64, rank32 = _ranks(at64, lower), _ranks(at32, lower)
        arms = [
            {
                "method": m,
                "x64": at64[m],
                "float32": at32[m],
                "gap": at32[m] - at64[m],
                "rank_x64": rank64[m],
                "rank_float32": rank32[m],
                "board_float32": unpinned.get((track, m)),
            }
            for m in sorted(at64, key=lambda m: (rank64[m], m))
        ]
        gaps = {m: abs(at32[m] - at64[m]) for m in at64}
        out.append(
            {
                "track": track,
                "instance": first["instance"],
                "metric": first["metric"],
                "lower_is_better": lower,
                "exact_truth": track in EXACT_TRUTH,
                "draws": reference["instances"][first["instance"]]["draws"],
                "max_gap": max(gaps.values()),
                "rank_changes": [
                    f"{a['method']}: {a['rank_x64']} -> {a['rank_float32']}"
                    for a in arms
                    if a["rank_x64"] != a["rank_float32"]
                ],
                "arms": arms,
            }
        )
    return {
        "seed": reference["seed"],
        "chc": reference["chc"],
        "jax": reference["jax"],
        "dynamics_draws": reference["instances"][DYNAMICS]["draws"],
        "tracks": out,
        "not_pinned": [{"what": what, "reason": why} for what, why in NOT_PINNED],
    }


def _cell(value: float | None) -> str:
    return "" if value is None else f"{value:.6g}"


def _gap(value: float | None) -> str:
    return "" if value is None else f"{value:.2e}"


def to_markdown(table: dict[str, Any]) -> str:
    """The precision table as markdown: a summary line per track, the exact-truth tracks' errors,
    each track's arms, and what is not pinned."""
    lines = [
        "# Float32 against x64 on one pinned instance",
        "",
        f"causaldyn-bench `causaldyn_bench.precision` (`just precision`), causal-hybrid-control "
        f"{table['chc']}, jax {table['jax']}, CPU. Seed {table['seed']}, the first frozen seed of "
        "`results/leaderboard_seeds.json`, for every seeded track of the board, seed "
        f"{table['seed']} of their own seeds for Track L and Track J, and the adaptive-CV task's "
        "one instance. Each instance is drawn once at float64; the float32 run reads its cast "
        "(`pin_draws`), and each instance's draws hash alike at the two precisions, so a gap is "
        "the precision's, not another draw's. x64 is the reference: gap is float32 less x64. "
        "Fit and plan run at each precision in a process of its own "
        "(`results/precision_runs/`). The board's own seed-1 row, float32 on its own float32 "
        "draw, is beside for scale where the board has the arm. A rank is 1 plus the arms "
        "strictly better, so a tie shares it.",
        "",
        "## Per track",
        "",
        "| track | metric | draws pinned | max abs gap | rank changes |",
        "|---|---|---|---|---|",
    ]
    for t in table["tracks"]:
        draws = t["draws"] + (
            table["dynamics_draws"] if t["instance"] in ("A", "B", "D-planner") else 0
        )
        changes = "; ".join(t["rank_changes"]) or "none"
        metric = t["metric"].replace("|", r"\|")
        lines.append(f"| {t['track']} | {metric} | {draws} | {_gap(t['max_gap'])} | {changes} |")
    lines += [
        "",
        "Draws pinned counts the instance's `jax.random` draws; A, B and D-planner add the "
        f"{table['dynamics_draws']} of the dynamics fit they share. Zero means the instance is "
        "drawn in numpy, float64 at both precisions, or draws nothing.",
        "",
        "## Error against the exact truth",
        "",
        "| track | method | x64 | float32 |",
        "|---|---|---|---|",
    ]
    for t in table["tracks"]:
        if t["exact_truth"]:
            lines += [
                f"| {t['track']} | {a['method']} | {a['x64']:.3e} | {a['float32']:.3e} |"
                for a in t["arms"]
            ]
    lines += ["", "## Arms", ""]
    for t in table["tracks"]:
        direction = "lower" if t["lower_is_better"] else "higher"
        lines += [
            f"### {t['track']}  (metric: {t['metric']}, {direction} is better)",
            "",
            "| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += [
            f"| {a['method']} | {_cell(a['x64'])} | {_cell(a['float32'])} | {_gap(a['gap'])} | "
            f"{a['rank_x64']} | {a['rank_float32']} | {_cell(a['board_float32'])} |"
            for a in t["arms"]
        ]
        lines.append("")
    lines += ["## Not pinned", ""]
    lines += [f"- **{n['what']}**: {n['reason']}." for n in table["not_pinned"]]
    return "\n".join(lines) + "\n"


def render(runs: Path = Path(PRECISION_RUNS), out_dir: str = "results") -> Path:
    """Read the two runs in ``runs`` into ``out_dir``'s precision.{md,json}."""
    reference = json.loads((runs / "x64.json").read_text())
    narrow = json.loads((runs / "float32.json").read_text())
    table = compare(reference, narrow, Path(out_dir) / "leaderboard_runs")
    out = Path(out_dir)
    (out / "precision.json").write_text(json.dumps(table, indent=2) + "\n")
    (out / "precision.md").write_text(to_markdown(table))
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Float32 against x64 on one pinned instance.")
    parser.add_argument("--runs", type=Path, default=Path(PRECISION_RUNS))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("run", help="run every instance at this process's precision")
    render_parser = commands.add_parser("render", help="read both runs into precision.{md,json}")
    render_parser.add_argument("--out", default="results")
    args = parser.parse_args(argv)
    if args.command == "run":
        print(write_run(Design.load().seeds[0], args.runs))
    else:
        print(render(args.runs, args.out))


if __name__ == "__main__":
    main()
