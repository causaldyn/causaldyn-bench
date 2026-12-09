"""The precision table: a pinned draw is the cast of the draw an x64 process makes, eagerly and
under a trace; the committed runs drew every instance alike at the two precisions; and
``results/precision.{md,json}`` are what the committed runs render to."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from causaldyn_bench.precision import (
    DYNAMICS,
    EXACT_TRUTH,
    PRECISION_RUNS,
    _ranks,
    compare,
    pin_draws,
    to_markdown,
    x64,
)

ROOT = Path(__file__).resolve().parents[1]

# Raw draws, eager and under scan, jit and vmap, so the cast is not blurred by arithmetic after it;
# one asks for the process's float explicitly, as equinox's initialisers do, and one draws at the
# dtype of its argument.
DRAWS = """
import jax
import jax.numpy as jnp

def draws():
    key = jax.random.key
    split = jax.random.split
    _, scanned = jax.lax.scan(
        lambda c, k: (c, jax.random.normal(k, (4,))), None, split(key(4), 8)
    )
    return {
        "normal": jax.random.normal(key(1), (1000,)),
        "uniform": jax.random.uniform(key(2), (1000,), minval=-1.0, maxval=3.0),
        "randint": jax.random.randint(key(3), (100,), 0, 10**6),
        "scan": scanned,
        "jit": jax.jit(lambda k: jax.random.uniform(k, (16,)))(key(5)),
        "vmap": jax.vmap(lambda k: jax.random.randint(k, (3,), 0, 1000))(split(key(6), 5)),
        "explicit": jax.random.normal(key(7), (8,), dtype=jnp.zeros(()).dtype),
        "bernoulli": jax.random.bernoulli(key(8), jnp.full((256,), 0.3)),
    }
"""


def _draws() -> dict[str, Any]:
    scope: dict[str, Any] = {}
    exec(DRAWS, scope)
    return {name: np.asarray(v) for name, v in scope["draws"]().items()}


@pytest.fixture(scope="module")
def at_x64(tmp_path_factory: pytest.TempPathFactory) -> dict[str, np.ndarray]:
    """The draws as a process at ``JAX_ENABLE_X64=1`` makes them, unpinned."""
    out = tmp_path_factory.mktemp("x64") / "draws.npz"
    code = DRAWS + "\nimport sys, numpy as np\nnp.savez(sys.argv[1], **draws())\n"
    env = {**os.environ, "JAX_ENABLE_X64": "1", "JAX_PLATFORMS": "cpu"}
    subprocess.run([sys.executable, "-c", code, str(out)], env=env, check=True, timeout=300)
    with np.load(out) as loaded:
        return dict(loaded)


def test_a_pinned_draw_is_the_cast_of_the_x64_draw(at_x64: dict[str, np.ndarray]) -> None:
    with pin_draws() as log:
        pinned = _draws()
    assert len(log) == 1 + 1 + 1 + 8 + 1 + 5 + 1 + 1
    for name, value in pinned.items():
        wide = at_x64[name]
        if name != "bernoulli":
            assert wide.dtype.itemsize == 8, name
            assert value.dtype.itemsize == (8 if x64() else 4), name
        np.testing.assert_array_equal(value, wide.astype(value.dtype), err_msg=name)


@pytest.mark.skipif(x64(), reason="at x64 the unpinned draw is the x64 draw")
def test_without_the_pin_a_float32_draw_is_another_instance(at_x64: dict[str, np.ndarray]) -> None:
    unpinned = _draws()
    for name in ("normal", "uniform", "randint", "scan", "explicit", "bernoulli"):
        assert not np.array_equal(unpinned[name], at_x64[name].astype(unpinned[name].dtype)), name


def _runs() -> tuple[dict[str, Any], dict[str, Any]]:
    runs = ROOT / PRECISION_RUNS
    return (
        json.loads((runs / "x64.json").read_text()),
        json.loads((runs / "float32.json").read_text()),
    )


def test_the_committed_runs_drew_every_instance_alike() -> None:
    wide, narrow = _runs()
    assert (wide["x64"], narrow["x64"]) == (True, False)
    assert wide["instances"].keys() == narrow["instances"].keys()
    for name, summary in wide["instances"].items():
        other = narrow["instances"][name]
        assert (summary["draws"], summary["digest"]) == (other["draws"], other["digest"]), name
    for name in (DYNAMICS, "B", "C", "D", "D-planner", "D-interference", "H", "N"):
        assert wide["instances"][name]["draws"] > 0, name


def test_the_table_is_what_the_committed_runs_render_to() -> None:
    table = compare(*_runs(), ROOT / "results" / "leaderboard_runs")
    assert table == json.loads((ROOT / "results" / "precision.json").read_text())
    assert to_markdown(table) == (ROOT / "results" / "precision.md").read_text()


def test_the_exact_truth_tracks_print_both_precisions() -> None:
    table = json.loads((ROOT / "results" / "precision.json").read_text())
    exact = {t["track"]: t for t in table["tracks"] if t["exact_truth"]}
    assert sorted(exact) == sorted(EXACT_TRUTH)
    for track in exact.values():
        for arm in track["arms"]:
            assert arm["x64"] >= 0.0 and arm["float32"] >= 0.0
            assert arm["gap"] == arm["float32"] - arm["x64"]


def test_a_run_that_drew_another_instance_is_refused() -> None:
    wide, narrow = _runs()
    other = copy.deepcopy(narrow)
    other["instances"]["C"]["digest"] = "0" * 64
    with pytest.raises(ValueError, match="'C' drew differently"):
        compare(wide, other)
    with pytest.raises(ValueError, match="x64 run first"):
        compare(narrow, wide)


def test_a_tie_shares_its_rank() -> None:
    assert _ranks({"a": 1.0, "b": 1.0, "c": 0.5}, lower_is_better=True) == {"a": 2, "b": 2, "c": 1}
    assert _ranks({"a": 1.0, "b": 2.0}, lower_is_better=False) == {"a": 2, "b": 1}
