"""Track R's reading of a run: Hall's interval against the gate's statistic, the hypotheses'
sequence, the guardrail's rule and the losses."""

import numpy as np
import pytest
from scipy.stats import norm

from causaldyn_bench.scorecard.gate import ALPHA, hall_statistic
from causaldyn_bench.track_r import verdicts
from causaldyn_bench.track_r.arms import ARMS
from causaldyn_bench.track_r.score import Outcome

Z = float(norm.isf(ALPHA))


def test_halls_interval_ends_where_the_gates_statistic_meets_its_boundary() -> None:
    values = np.random.default_rng(3).lognormal(0.0, 0.8, 40)  # skewed to the right
    low, high = verdicts.interval(values)
    assert hall_statistic(values - low) == pytest.approx(Z, abs=1e-9)
    assert hall_statistic(high - values) == pytest.approx(Z, abs=1e-9)
    # skewed to the right: the upper end sits further from the mean than the lower
    assert high - values.mean() > values.mean() - low
    flat = np.full(5, 2.5)
    assert verdicts.interval(flat) == (2.5, 2.5)


def _outcomes(revenue: dict[str, list[float]], share: dict[str, float]) -> dict:
    """Two days in each of len(list) worlds: an arm's revenue in world w on both days."""
    out = {}
    for world in range(len(revenue["status_quo"])):
        for day in (16, 17):
            noise = 1.0 if day == 16 else -1.0
            out[(world, day)] = {
                arm: Outcome(revenue[arm][world] + noise, round(1000 * share[arm]), 1000)
                for arm in ARMS
            }
    return out


BASE = [10_000.0, 10_400.0, 9_800.0, 10_200.0, 9_900.0, 10_100.0]
SHARES = dict.fromkeys(ARMS, 0.4) | {"status_quo": 0.3}


def test_a_hypothesis_is_read_only_where_each_before_it_is_confirmed() -> None:
    revenue = {
        "status_quo": BASE,
        "list_fare": [b - 500 for b in BASE],
        "chc": [b + 2000 + 37 * i for i, b in enumerate(BASE)],  # far above the status quo
        "predictive": [b + 2500 + 41 * i for i, b in enumerate(BASE)],  # above CHC
        "naive_causal": [b + 1000 for b in BASE],
        "reference": [b + 4000 for b in BASE],
    }
    reading = verdicts.read(_outcomes(revenue, SHARES), {})
    first, second, third = reading["hypotheses"]
    assert first["verdict"] == "CONFIRMED"
    assert first["margin_cents"] == pytest.approx(0.01 * np.mean(BASE))
    assert second["verdict"] == "REFUTED"
    assert third["verdict"] == "NOT REACHED"  # CHC is above naive-causal, but unread
    assert third["interval_cents"][0] > 0.0
    assert [row["loss_shown"] for row in reading["hypotheses"]] == [False, True, False]
    assert reading["gain_share"] == pytest.approx((2000 + 37 * 2.5) / 4000)
    assert "| chc - naive_causal | 0 |" in verdicts.markdown(reading)


def test_a_day_that_breaks_the_guardrail_earns_nothing_by_it() -> None:
    revenue = dict.fromkeys(ARMS, BASE) | {"chc": [b + 3000 for b in BASE]}
    honest = verdicts.read(_outcomes(revenue, SHARES), {})
    assert honest["guardrail_failures"]["chc"] == 0
    assert honest["hypotheses"][0]["mean_cents"] == pytest.approx(3000.0)
    # CHC's share falls two points under the status quo's: each day counts the status quo's revenue
    broken = verdicts.read(_outcomes(revenue, SHARES | {"chc": 0.28}), {})
    assert broken["guardrail_failures"]["chc"] == 12
    assert broken["hypotheses"][0]["mean_cents"] == pytest.approx(0.0)
    # a plan that only ever plays the status quo: no spread, no loss, within the margin
    assert broken["hypotheses"][0]["interval_cents"] == [0.0, 0.0]
    assert broken["hypotheses"][0]["verdict"] == "CONFIRMED"
    assert broken["hypotheses"][1]["verdict"] == "INCONCLUSIVE"  # level with predictive
