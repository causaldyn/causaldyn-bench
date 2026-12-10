"""Track R's sizing: worlds from the pilot's spread of world means, Hall's reader on draws, and K2
at the cap."""

import math

import pytest

from causaldyn_bench.track_r import power

# (z_0.975 + z_0.8)^2 in Maxima, bfloat to 30 digits: 7.84887973434908660020455046893
K = 7.84887973434908660020455046893


def test_worlds_needed_is_the_normal_laws_closed_form() -> None:
    assert power.worlds_needed(10.0, 1.0) == 785  # ceil(784.888), Maxima's too
    assert power.worlds_needed(6.3634, 1.0) == 318  # Maxima: ceiling(K 6.3634^2)
    assert power.worlds_needed(2.0, 2.0) == 8  # only sd / distance counts
    assert power.normal_power(785, 10.0, 1.0) == pytest.approx(0.8, abs=2e-4)
    edge = math.sqrt(785 / K)  # K edge^2 = 785: the constant to nine digits decides the ceiling
    assert power.worlds_needed(edge * (1 - 1e-9), 1.0) == 785
    assert power.worlds_needed(edge * (1 + 1e-9), 1.0) == 786


def test_hall_reader_shows_a_claim_as_often_as_the_normal_law_says() -> None:
    # 20 000 runs: the share's standard error at 0.8 is 0.003
    assert power.reader_power(785, 10.0, 1.0, 20_000, 0) == pytest.approx(0.8, abs=0.012)
    # at the margin, the reader's size is alpha
    assert power.reader_power(400, 5.0, 0.0, 20_000, 1) == pytest.approx(0.025, abs=0.005)


def _summary(sds: tuple[float, float, float]) -> dict:
    """Four pilot worlds, delta 100 cents, the three comparisons' SDs of world means in cents."""
    seconds = ("status_quo", "predictive", "naive_causal")
    return {
        "days": [[world, day] for world in range(900, 904) for day in (16, 17)],
        "delta_cents": 100.0,
        "comparisons": [
            {"first": "chc", "second": s, "worlds": 4, "sd_world_means_cents": sd}
            for s, sd in zip(seconds, sds, strict=True)
        ],
    }


def test_the_largest_spread_sizes_the_run_and_k2_reads_the_cap() -> None:
    # 4 worlds at 3600 CPU seconds: a core-hour a world
    sized = power.size(_summary((1000.0, 500.0, 300.0)), [7200.0, 7200.0], cap=800, draws=2000)
    assert sized["core_hours_per_world"] == pytest.approx(1.0)
    assert sized["worlds_at_cap"] == 800
    assert [h["worlds_needed"] for h in sized["hypotheses"]] == [785, 197, 71]
    assert [h["margin_in_delta"] for h in sized["hypotheses"]] == [1.0, 0.0, 0.0]
    assert sized["worlds"] == 785
    assert not sized["k2_fires"]
    assert sized["hypotheses"][0]["power_table"]["1.0"] == pytest.approx(0.8, abs=2e-4)
    # 3 degrees of freedom: the 80 % upper bound is sqrt(3 / 1.00517) times the sd, by Maxima
    assert sized["hypotheses"][0]["sd_upper_in_delta"] == pytest.approx(10.0 * 1.7275873, rel=1e-6)
    tight = power.size(_summary((1000.0, 500.0, 300.0)), [7200.0, 7200.0], cap=700, draws=2000)
    assert tight["k2_fires"]
    assert tight["hypotheses"][0]["power_at_cap"] < 0.8
    assert "K2 (a hypothesis needs more worlds than the cap buys): fires" in power.markdown(tight)
