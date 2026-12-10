"""Track R's CHC arm: its fit on the logger's draws, its response, and when it plays a plan."""

import numpy as np
import pytest
from chc.economic import AffineResponse
from chc.estimators import IV2SLS

from causaldyn_bench.track_r import arms, chc_arm
from causaldyn_bench.track_r.policies import BOX, PERIODS
from causaldyn_bench.track_r.synthetic import synthetic_log

DAY_FILE = "2018-11-12_sample_5_3.csv"


def test_two_stage_least_squares_is_the_librarys_on_one_regressor() -> None:
    rng = np.random.default_rng(3)
    w, hidden = rng.standard_normal(4000), rng.standard_normal(4000)
    u = 0.8 * w + hidden + 0.3 * rng.standard_normal(4000)
    y = 1.0 - 2.0 * u + 3.0 * hidden + rng.standard_normal(4000)
    ones = np.ones(4000)
    ours = chc_arm.two_stage(np.stack([ones, u], 1), np.stack([ones, w], 1), y)[1]
    theirs = IV2SLS(instrument="w").estimate({"u": u, "x_next": y, "w": w}, covariates=())
    assert ours == pytest.approx(theirs.effect, rel=1e-5)
    assert theirs.std_error is not None and abs(ours + 2.0) < 4 * theirs.std_error


def test_the_fit_reads_the_response_the_world_drew() -> None:
    # 40 seeds of 16 days: slope -0.501 (sd 0.017), spill 0.105 (0.052) and 0.050 (0.050)
    fitted = chc_arm.fit(synthetic_log(days=64, slope=-0.5, spill=(0.1, 0.05)))
    assert fitted.slope == pytest.approx(-0.5, abs=0.035)
    np.testing.assert_allclose(fitted.spill, (0.1, 0.05), atol=0.1)


def test_the_response_is_the_fitted_model_on_the_requests_expected() -> None:
    rng = np.random.default_rng(5)
    fitted = chc_arm.Fit(rng.uniform(0.4, 0.6, 3), -0.4, np.array([0.07, 0.03]))
    requests = rng.poisson(2.0, (PERIODS, 3)).astype(float)
    requests[10] = 0.0  # a period expecting no request
    expected = arms.Forecast(requests, np.full((PERIODS, 3), 700.0), 0.4)
    factors = rng.uniform(*BOX, (PERIODS, 3))
    weights = requests / np.maximum(requests.sum(axis=1, keepdims=True), 1.0)
    moved = (weights * (factors - 1.0)).sum(axis=1)
    before = np.concatenate([[0.0], moved[:-1]])
    model = requests * (
        fitted.levels
        + fitted.slope * (factors - 1.0)
        + fitted.spill[0] * moved[:, None]
        + fitted.spill[1] * before[:, None]
    )
    np.testing.assert_allclose(chc_arm.response(fitted, expected).at(factors), model, atol=1e-12)


def test_the_most_riders_are_at_the_corner_the_response_pulls_toward() -> None:
    rng = np.random.default_rng(7)
    response = AffineResponse(rng.normal(size=(4, 2)), rng.normal(size=(4, 2, 4, 2)))
    pull = response.matrix.sum(axis=(0, 1))
    corner = np.where(pull > 0, BOX[1], BOX[0])
    most = chc_arm.most_riders(response)
    assert most == pytest.approx(response.at(corner).sum())
    assert all(response.at(rng.uniform(*BOX, (4, 2))).sum() <= most for _ in range(100))


def test_the_arm_plays_a_certified_plan_on_a_concave_fit() -> None:
    log = synthetic_log(zones=3)
    plan = chc_arm.decide(log, DAY_FILE)
    assert plan.status == "planned" and plan.detail["certificate"] == "certified"
    assert plan.schedule is not None and plan.schedule.shape == (PERIODS, 3)
    expected = arms.forecast(log, DAY_FILE)
    riders = chc_arm.response(chc_arm.fit(log), expected).at(plan.schedule).sum()
    assert riders >= expected.lower - 1e-6 * expected.lower
    assert plan.detail["lower"] == pytest.approx(expected.lower)


def test_a_fit_whose_revenue_rises_in_the_price_is_refused_for_the_status_quo() -> None:
    plan = chc_arm.decide(synthetic_log(zones=3, slope=0.3), DAY_FILE)
    assert plan.status == "refused" and plan.rule == arms.SURGE and plan.schedule is None
    assert plan.detail["max_eigenvalue"] > plan.detail["concavity_tolerance"]
    assert plan.detail["slope"] > 0


def test_a_guardrail_out_of_the_fits_reach_plays_the_status_quo(monkeypatch) -> None:
    monkeypatch.setattr(arms, "MARGIN", -0.9)  # a share 90 points above the log's
    plan = chc_arm.decide(synthetic_log(zones=3), DAY_FILE)
    assert plan.status == "infeasible" and plan.rule == arms.SURGE
    assert plan.detail["most_riders"] < plan.detail["lower"]
