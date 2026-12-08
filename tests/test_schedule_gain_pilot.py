"""The schedule gain pilot: what ``scripts/schedule_gain_pilot.py`` hands chc is the world's own
channels, read against the generator's curves and media."""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from causaldyn_bench.endogenous_mmm import CURVES
from causaldyn_bench.mmm_decision import drawn

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "schedule_gain_pilot.py"
_SPEC = importlib.util.spec_from_file_location("schedule_gain_pilot", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
schedule_gain_pilot = importlib.util.module_from_spec(_SPEC)
# dataclasses resolve a module's annotations through sys.modules
sys.modules[_SPEC.name] = schedule_gain_pilot
_SPEC.loader.exec_module(schedule_gain_pilot)


@pytest.mark.parametrize("curve", ["tanh", "hill-2", "weibull-2", "logistic-4"])
def test_chc_s_curve_is_the_bench_s(curve) -> None:
    adstock = np.linspace(0.0, 400.0, 801)
    with jax.enable_x64(True):
        for lam in (0.005, 0.02, 0.08):
            chc_curve = schedule_gain_pilot.library(curve, lam)
            np.testing.assert_allclose(
                np.asarray(chc_curve(adstock)),
                CURVES[curve].value(adstock, lam),
                rtol=1e-12,
                atol=1e-15,
            )


@pytest.mark.parametrize("curve", ["tanh", "logistic-4"])
def test_the_channels_return_the_world_s_media(curve) -> None:
    """Each channel chc plans on, run over the history's spend, is the world's own media."""
    world = dataclasses.replace(drawn(901), curve=curve).simulate(901)
    with jax.enable_x64(True):
        for c, channel in enumerate(schedule_gain_pilot.channels(world)):
            np.testing.assert_allclose(
                np.asarray(channel(world.spend[:, c])), world.media[:, c], rtol=1e-12
            )
