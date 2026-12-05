"""Track L's failure table: what ``scripts/track_l_failure.py`` hands ``prescribe`` when it lifts a
limit is the SCM's, checked against :mod:`causaldyn_bench.dcbo_scm`'s equations."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from causaldyn_bench.dcbo_scm import DOMAIN, HORIZON, SCMS, Slice

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "track_l_failure.py"
_SPEC = importlib.util.spec_from_file_location("track_l_failure", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
track_l_failure = importlib.util.module_from_spec(_SPEC)
# dataclasses resolve a module's annotations through sys.modules
sys.modules[_SPEC.name] = track_l_failure
_SPEC.loader.exec_module(track_l_failure)


@pytest.mark.parametrize("scm", SCMS, ids=lambda scm: scm.name)
def test_the_known_rate_steps_as_the_scm_does(scm) -> None:
    """The model-class lift plans on ``x + rate(t, x, u)``; under ``do(X, Z)`` that must be the
    SCM's own ``Y_t``, and on ``nonstat`` the lag state must carry ``Z_t`` to the next step. At
    64-bit, the precision ``just track-l-failure`` plans at."""
    rng = np.random.default_rng(0)
    rate = track_l_failure._rate(scm)
    with jax.enable_x64(True):
        for t in range(HORIZON):
            for _ in range(20):
                y, lag = rng.normal(size=2)
                x, z = (rng.uniform(*DOMAIN[name]) for name in ("X", "Z"))
                prev = Slice(np.asarray(rng.normal()), np.asarray(lag), np.asarray(y))
                truth = scm.step(t, prev, do_x=np.asarray(x), do_z=np.asarray(z))
                state = jnp.array([y, lag]) if scm.name == "nonstat" else jnp.array([y])
                stepped = np.asarray(state + rate(float(t), state, jnp.array([x, z])))
                assert stepped[0] == pytest.approx(float(truth.y), abs=1e-12)
                if scm.name == "nonstat":
                    assert stepped[1] == pytest.approx(z, abs=1e-12)


@pytest.mark.parametrize("scm", SCMS, ids=lambda scm: scm.name)
def test_the_experiments_are_noise_free_runs_under_do_inside_the_box(scm) -> None:
    runs = track_l_failure.experiments(scm, seed=3, series=10)
    assert runs["Y"].shape == runs["X"].shape == runs["Z"].shape == (10, HORIZON)
    for name in ("X", "Z"):
        lo, hi = DOMAIN[name]
        assert np.all((lo <= runs[name]) & (runs[name] <= hi))
    zero = np.zeros(())
    for i in range(10):
        prev = Slice(zero, zero, zero)
        for t in range(HORIZON):
            prev = scm.step(t, prev, do_x=runs["X"][i, t], do_z=runs["Z"][i, t])
            assert runs["Y"][i, t] == float(prev.y)
    again = track_l_failure.experiments(scm, seed=3, series=10)
    for name, values in runs.items():
        np.testing.assert_array_equal(again[name], values)
