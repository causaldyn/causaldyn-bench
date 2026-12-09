"""Track R's score over the arms' days: the guardrail, the paired differences and both
references."""

import json
from pathlib import Path

import pytest

from causaldyn_bench.track_r import score
from causaldyn_bench.track_r.arms import ARMS

# revenue (cents) and accepted riders of 1000 requests, by arm, on two scored days of world 3
DAYS = {
    16: {
        "status_quo": (400_000, 340),
        "list_fare": (380_000, 480),
        "predictive": (450_000, 300),  # 4 points under the status quo's share: fails the guardrail
        "naive_causal": (420_000, 400),
        "chc": (430_000, 420),
        "reference": (425_000, 430),
    },
    17: {
        "status_quo": (410_000, 350),
        "list_fare": (390_000, 470),
        "predictive": (405_000, 345),
        "naive_causal": (415_000, 390),
        "chc": (436_000, 410),
        "reference": (433_000, 425),
    },
}


def _write(root: Path) -> None:
    for day, outcomes in DAYS.items():
        for arm, (revenue, accepted) in outcomes.items():
            folder = root / "days" / f"w3_d{day}_{arm}"
            folder.mkdir(parents=True)
            meta = {"fares_cents": revenue, "accepted": accepted, "requests": 1000}
            (folder / "meta.json").write_text(json.dumps(meta))
        plans = root / "plans" / f"w3_d{day}"
        plans.mkdir(parents=True)
        statuses = {arm: "planned" for arm in ARMS} | {"chc": "refused" if day == 17 else "planned"}
        record = {"world": 3, "day": day, "arms": {a: {"status": s} for a, s in statuses.items()}}
        (plans / "plans.json").write_text(json.dumps(record))
    logger = root / "days" / "w3_d0_log"
    logger.mkdir()
    (logger / "meta.json").write_text(json.dumps({"fares_cents": 1, "accepted": 1, "requests": 1}))


def test_the_score_pairs_the_arms_day_by_day(tmp_path: Path) -> None:
    _write(tmp_path)
    summary = score.summarise(
        score.read_days(tmp_path / "days"), score.read_statuses(tmp_path / "plans")
    )
    assert summary["days"] == [[3, 16], [3, 17]]
    assert summary["delta_cents"] == pytest.approx(0.01 * 405_000)
    (versus_quo, versus_predictive, _) = summary["comparisons"]
    assert (versus_quo["first"], versus_quo["second"]) == ("chc", "status_quo")
    assert versus_quo["mean_cents"] == pytest.approx(28_000.0)
    assert versus_quo["sd_cents"] == pytest.approx(2828.427, rel=1e-6)  # 30 000 and 26 000
    assert versus_quo["mean_in_delta"] == pytest.approx(28_000 / 4050)
    assert versus_predictive["mean_cents"] == pytest.approx(5_500.0)
    assert summary["arms"]["chc"]["statuses"] == {"planned": 1, "refused": 1}


def test_a_day_under_the_guardrail_is_counted_and_is_no_best_of_arms(tmp_path: Path) -> None:
    _write(tmp_path)
    summary = score.summarise(score.read_days(tmp_path / "days"), {})
    predictive = summary["arms"]["predictive"]
    assert predictive["guardrail_failures"] == 1
    # day 16's best of the arms meeting the guardrail is the CHC arm's 430 000, not 450 000
    assert summary["arms"]["chc"]["best_of_arms_days"] == 2
    assert predictive["below_best_of_arms_cents"] == pytest.approx((-20_000 + 31_000) / 2)
    assert summary["arms"]["status_quo"]["guardrail_failures"] == 0


def test_the_report_labels_both_references(tmp_path: Path) -> None:
    _write(tmp_path)
    text = score.markdown(score.summarise(score.read_days(tmp_path / "days"), {}))
    assert "| reference (reference) |" in text
    assert "best-of-arms" in text and "| chc - naive_causal | 2 | 1 |" in text
