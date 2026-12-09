"""Track R's frozen arms, on logs whose response is known
(``causaldyn_bench.track_r.synthetic``)."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from causaldyn_bench.track_r import arms
from causaldyn_bench.track_r.panel import Day
from causaldyn_bench.track_r.policies import BOX, PERIODS
from causaldyn_bench.track_r.synthetic import synthetic_log

ROOT = Path(__file__).resolve().parents[1]
DAY_FILE = "2018-11-12_sample_5_3.csv"
MAXIMA_RATIO = 0.74788938935283158244  # scripts/track_r_peak.mac: f*/m at sd = 2/5


def test_the_reference_prices_each_zone_at_the_peak_maxima_solves() -> None:
    assert arms.peak_ratio(0.4) == pytest.approx(MAXIMA_RATIO, abs=1e-13)
    log = synthetic_log(days=2)
    plan = arms.reference(log)
    assert plan.schedule is not None
    np.testing.assert_allclose(plan.schedule, np.tile(log.medians * MAXIMA_RATIO, (PERIODS, 1)))


def test_least_squares_reads_the_demand_the_rule_met_and_the_draw_does_not() -> None:
    # The world's slope is -0.5 a request; its shock raises the rule's factor and the riders' share.
    log = synthetic_log(slope=-0.5)
    requests = log.requests.mean(axis=0).sum()
    _, squares, _, _ = arms._cell_lines(log.factors, log, np.ones(log.factors.shape, bool))
    _, drawn, _, _ = arms._cell_lines(log.dither, log, ~log.clipped)
    # 20 seeds: -0.304 (sd 0.007) and -0.478 (sd 0.021)
    assert squares.sum() / requests > -0.4
    assert drawn.sum() / requests == pytest.approx(-0.5, abs=0.08)


def test_a_cell_alone_peaks_inside_the_box_where_its_line_falls() -> None:
    level = np.array([[10.0, 10.0, 10.0]])
    slope = np.array([[-5.0, -1.0, 2.0]])
    planned = arms.plan_cells(level, slope, np.full((1, 3), 700.0), -np.inf)
    assert planned is not None
    factors, multiplier = planned
    # 700 f (10 - 5 f) peaks at 1; 700 f (10 - f) at 5, past the box; a rising line at the top
    np.testing.assert_allclose(factors, [[1.0, BOX[1], BOX[1]]])
    assert multiplier == 0.0


def test_the_guardrail_buys_its_riders_with_one_multiplier() -> None:
    # Four cells at 10 - 5 f riders peak at f = 1, 5 riders each; 26 riders need 6.5 each, f = 0.7,
    # where 700 (10 - 10 f) + lam (-5) = 0 gives lam = 420.
    level, slope = np.full((1, 4), 10.0), np.full((1, 4), -5.0)
    planned = arms.plan_cells(level, slope, np.full((1, 4), 700.0), 26.0)
    assert planned is not None
    factors, multiplier = planned
    np.testing.assert_allclose(factors, 0.7, atol=1e-9)
    assert multiplier == pytest.approx(420.0, rel=1e-9)
    assert arms.plan_cells(level, slope, np.full((1, 4), 700.0), 1000.0) is None


def test_a_cell_without_a_slope_stays_where_it_was_logged() -> None:
    planned = arms.plan_cells(
        np.full((1, 2), 10.0),
        np.array([[-5.0, 0.0]]),
        np.full((1, 2), 700.0),
        -np.inf,
        held=np.array([[np.nan, 1.37]]),
    )
    assert planned is not None
    np.testing.assert_allclose(planned[0], [[1.0, 1.37]])


@pytest.mark.parametrize("arm", [arms.predictive, arms.naive_causal])
def test_the_cellwise_arms_plan_in_the_box_and_meet_the_guardrail_on_their_lines(arm) -> None:
    log = synthetic_log(zones=3)
    plan = arm(log, DAY_FILE)
    assert plan.status == "planned"
    assert plan.schedule is not None and plan.schedule.shape == (PERIODS, 3)
    assert plan.detail["lower"] == pytest.approx(arms.forecast(log, DAY_FILE).lower)


def test_the_forecast_reads_the_scored_days_date_or_every_day() -> None:
    log = synthetic_log(days=16)
    same = [i for i, name in enumerate(log.day_files) if name.startswith("2018-11-12")]
    assert len(same) == 2
    np.testing.assert_allclose(
        arms.forecast(log, DAY_FILE).requests, log.requests[same].mean(axis=0)
    )
    np.testing.assert_allclose(
        arms.forecast(log, "2018-12-01_sample_5_3.csv").requests, log.requests.mean(axis=0)
    )
    share = arms.forecast(log, DAY_FILE).share
    assert share == pytest.approx(log.accepted.sum() / log.requests.sum())


def test_a_plan_is_a_rule_or_a_schedule_in_the_box() -> None:
    with pytest.raises(ValueError, match="not both"):
        arms.Plan("chc", "planned")
    with pytest.raises(ValueError, match="leaves the box"):
        arms.Plan("chc", "planned", schedule=np.full((PERIODS, 2), 2.5))
    with pytest.raises(ValueError, match="no arm"):
        arms.Plan("oracle", "rule", rule=arms.SURGE)


def _day(world: int = 0, day: int = 0, logged: bool = True) -> Day:
    log = synthetic_log(days=2, zones=2)
    arrays = {
        "factors": log.factors[0],
        "accepted": log.accepted[0],
        "requests": log.requests[0],
        "list_fares": log.accepted_list_fares[0] + 100.0,
        "lost_list_fares": np.full((PERIODS, 2), 100.0),
    }
    if logged:
        arrays |= {"base": log.factors[0] - log.dither[0], "clipped": log.clipped[0] * 1.0}
    meta = {
        "world": world,
        "day": day,
        "day_file": "2018-11-11_sample_5_1.csv",
        "vehicles": 80,
        "sd": 0.4,
        "fleetpy_commit": "c8137",
        "medians": log.medians.tolist(),
    }
    return Day(meta, arrays)


@pytest.mark.parametrize(
    ("days", "match"),
    [
        ([_day()], "two days or more"),
        ([_day(), _day(world=1, day=1)], "world"),
        ([_day(), _day(day=1, logged=False)], "no instrument"),
    ],
)
def test_a_log_is_two_or_more_of_one_worlds_logged_days(days: list[Day], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        arms.Log.from_days(days)


def test_a_log_reads_the_list_fares_of_the_riders_who_took_an_offer() -> None:
    log = arms.Log.from_days([_day(), _day(day=1)])
    synthetic = synthetic_log(days=2, zones=2)
    np.testing.assert_allclose(log.accepted_list_fares[0], synthetic.accepted_list_fares[0])
    np.testing.assert_allclose(log.dither[0], synthetic.dither[0], atol=1e-12)


def test_the_frozen_arms_are_the_recorded_ones() -> None:
    record = json.loads((ROOT / "results" / "track_r" / "arms_frozen.json").read_text())
    for entry in record["files"]:
        digest = hashlib.sha256((ROOT / entry["path"]).read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{entry['path']} changed after its freeze"
    assert set(record["arms"]) == set(arms.ARMS) - {"chc"}
