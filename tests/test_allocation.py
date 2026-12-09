"""Track M: the two axes of the media-planning problem, and which one the plant decides; and the
best schedule its regret is read against, which the audit's concavity certifies."""

from fractions import Fraction

import numpy as np
import pytest
from chc.research.mmm import MarketingMixSystem, MmmReport, run_marketing_mix

from causaldyn_bench.allocation import (
    CARRYOVER_DOMINANT,
    GAP,
    MixAudit,
    _rk4_linear,
    _rk4_sales,
    allocation_rows,
    best_schedule,
    start_state,
)


@pytest.fixture(scope="module")
def shipped() -> MmmReport:
    return run_marketing_mix(seed=0)


@pytest.fixture(scope="module")
def carryover_dominant() -> MmmReport:
    return run_marketing_mix(CARRYOVER_DOMINANT, seed=0)


def test_identification_is_what_pays_on_the_shipped_plant(shipped: MmmReport) -> None:
    """Both rules that adjust for the season beat the equal split, and the one that does not loses
    to it. Over eight seeds in ``allocation_report`` all three hold at 8 of 8; seed 0 is the
    regression pin."""
    assert shipped.lift("adjusted") > shipped.lift("flat")
    assert shipped.lift("myopic") > shipped.lift("flat")
    assert shipped.lift("confounded") < shipped.lift("flat")


def test_the_horizon_buys_nothing_when_the_two_orderings_agree_on_what_to_drop(
    shipped: MmmReport,
) -> None:
    """The finding the track was not built to show. ``myopic`` reads the same identified fit and
    spends it on this week alone, and on the shipped plant the two are within 3.3% of each other at
    every one of eight seeds, the whole-horizon plan ahead by 0.25-1.54. Asserted as a bound on the
    gap rather than an order: the gain is too small for an order to be the finding."""
    gap = abs(shipped.lift("adjusted") - shipped.lift("myopic"))
    assert gap < 0.1 * shipped.lift("adjusted")


def test_the_horizon_pays_once_the_carryover_ordering_contradicts_the_immediate_one(
    carryover_dominant: MmmReport,
) -> None:
    """The falsification arm, and what makes the null above a measurement rather than an absence.
    Same ``gamma``, so the myopic rule's ordering is untouched; only ``beta/theta`` moves, and moves
    until the best immediate channel is the worst carryover channel. 8 of 8 seeds."""
    assert carryover_dominant.lift("adjusted") > carryover_dominant.lift("myopic")
    gap = carryover_dominant.lift("adjusted") - carryover_dominant.lift("myopic")
    assert gap > 0.05 * carryover_dominant.lift("myopic")


def test_one_rk4_step_has_maximas_coefficients() -> None:
    """``scripts/mmm_rk4_weights.mac``: at ``theta dt = 7/10`` the stages' adstock and the step,
    and at ``decay dt = 1/2`` the sales step's ``rho``, stage weights and constant, every one
    positive."""
    a_stage, u_stage, a_next, u_next = _rk4_linear(np.array([-0.7]), 1.0)
    expected = [Fraction(1), Fraction(13, 20), Fraction(309, 400), Fraction(1837, 4000)]
    np.testing.assert_allclose(a_stage[0], [float(f) for f in expected], rtol=1e-15)
    expected = [Fraction(0), Fraction(1, 2), Fraction(13, 40), Fraction(309, 400)]
    np.testing.assert_allclose(u_stage[0], [float(f) for f in expected], rtol=1e-15)
    assert a_next[0] == pytest.approx(39827 / 80000, rel=1e-15)
    assert u_next[0] == pytest.approx(5739 / 8000, rel=1e-15)
    rho, forcing, constant = _rk4_sales(-0.5, 1.0)
    assert rho == pytest.approx(233 / 384, rel=1e-15)
    np.testing.assert_allclose(forcing, [19 / 192, 13 / 48, 1 / 4, 1 / 6], rtol=1e-15)
    assert constant == pytest.approx(151 / 192, rel=1e-15)


def test_the_audit_written_here_is_the_librarys_and_concave(shipped: MmmReport) -> None:
    """Every arm's summed sales, read here in float64, are the library's float32 audit; and the
    worth lies above its chords and below its tangents between two of the arms."""
    system = MarketingMixSystem()
    audit = MixAudit(system, start_state(system, 0), 12)
    assert audit.start[0] == pytest.approx(float(shipped.arm("none").audited_sales[0]), rel=1e-6)
    for arm in shipped.arms:
        spend = np.asarray(arm.spend, dtype=np.float64)
        assert audit.worth(spend) == pytest.approx(arm.cumulative_sales, rel=1e-5), arm.name
    left, right = (np.asarray(shipped.arm(n).spend, dtype=np.float64) for n in ("flat", "myopic"))
    for t in (0.25, 0.5, 0.75):
        mixed = audit.worth((1 - t) * left + t * right)
        assert mixed >= (1 - t) * audit.worth(left) + t * audit.worth(right) - 1e-12
    tangent = audit.worth(left) + float(np.sum(audit.slopes(left) * (right - left)))
    assert audit.worth(right) <= tangent + 1e-12


def test_no_schedule_at_the_spend_beats_the_best_one_past_its_gap(shipped: MmmReport) -> None:
    """The best schedule's gap is certified below ``GAP`` of its worth, and none of 2000 random
    schedules in the box at the same spend, nor any arm at its own, passes its worth and gap."""
    system = MarketingMixSystem()
    audit = MixAudit(system, start_state(system, 0), 12)
    spend = np.asarray(shipped.arm("adjusted").spend, dtype=np.float64)
    total = float(spend.sum())
    best = best_schedule(audit, total)
    assert 0.0 <= best.gap <= GAP * best.worth
    assert best.schedule.sum() == pytest.approx(total, rel=1e-12)
    assert audit.worth(spend) <= best.worth + best.gap
    rng = np.random.default_rng(20261209)
    lo, hi = system.spend_floor, system.spend_ceiling
    for _ in range(2000):
        draw = rng.dirichlet(np.ones(spend.size)) * (total - lo * spend.size) + lo
        if draw.max() <= hi:
            assert audit.worth(draw.reshape(spend.shape)) <= best.worth + best.gap


def test_the_track_scores_four_rules_on_one_axis_read_downward(shipped: MmmReport) -> None:
    """The regrets at matched budget order the arms as their lifts did, by the same differences."""
    system = MarketingMixSystem()
    audit = MixAudit(system, start_state(system, 0), 12)
    best = best_schedule(audit, shipped.arm("adjusted").total_spend)
    regrets = {
        method: (best.worth - shipped.arm(arm).cumulative_sales, best.gap)
        for arm, method in (("adjusted", "CHC-adjusted"), ("myopic", "myopic-greedy"))
    }
    results = allocation_rows(regrets)
    assert all(r.track == "M-allocation" and r.lower_is_better for r in results)
    scores = {r.method: r.value for r in results}
    assert 0.0 < scores["CHC-adjusted"] < scores["myopic-greedy"]
    assert scores["myopic-greedy"] - scores["CHC-adjusted"] == pytest.approx(
        shipped.lift("adjusted") - shipped.lift("myopic"), abs=1e-4
    )
