"""Track R's days read into the library's panel, from folders laid out as ``day.py`` lays them."""

import json
from pathlib import Path

import chc
import numpy as np
import pytest

from causaldyn_bench.track_r import panel as track_r
from causaldyn_bench.track_r.policies import PERIODS

ZONES = 3
COUNTS = ("requests", "offered", "accepted", "fares", "list_fares", "lost_list_fares", "idle")


def _write_day(
    folder: Path,
    *,
    world: int = 0,
    day: int = 0,
    vehicles: int = 80,
    log: str = "full",
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """A day's folder with every cell distinct, so a row read from the wrong cell shows."""
    rng = np.random.default_rng(seed)
    arrays = {name: rng.integers(0, 50, (PERIODS, ZONES)).astype(float) for name in COUNTS}
    arrays["factors"] = rng.uniform(0.6, 2.0, (PERIODS, ZONES))
    if log != "none":
        arrays["base"] = np.clip(arrays["factors"] - rng.normal(0.0, 0.1, (PERIODS, ZONES)), 1, 1.7)
        arrays["clipped"] = np.zeros((PERIODS, ZONES))
        arrays["clipped"][7, 1] = 1.0
        if log == "partial":  # a switchback whose other arm set the odd periods
            arrays["base"][1::2] = np.nan
            arrays["clipped"][1::2] = np.nan
    folder.mkdir(parents=True)
    np.savez(folder / "periods.npz", allow_pickle=False, **arrays)
    meta = {"world": world, "day": day, "vehicles": vehicles, "sd": 0.4, "fleetpy_commit": "c8137"}
    (folder / "meta.json").write_text(json.dumps(meta))
    return arrays


def test_a_row_holds_its_own_zone_and_period(tmp_path: Path) -> None:
    first = _write_day(tmp_path / "a", day=0, seed=1)
    second = _write_day(tmp_path / "b", day=1, seed=2)
    days = [track_r.read_day(tmp_path / "a"), track_r.read_day(tmp_path / "b")]
    columns = track_r.columns(days)
    assert len(columns["unit"]) == 2 * ZONES * PERIODS
    for arrays, day in ((first, 0), (second, 1)):
        for zone, period in ((0, 0), (2, 5), (1, 95)):
            (row,) = np.flatnonzero(
                (columns["unit"] == f"w0:d{day}:z{zone}") & (columns["period"] == period)
            )
            assert columns["factor"][row] == arrays["factors"][period, zone]
            assert columns["revenue"][row] == arrays["fares"][period, zone]
            assert columns["idle"][row] == arrays["idle"][period, zone]
            assert columns["cluster"][row] == f"w0:d{day}"
            assert columns["zone"][row] == zone and columns["day"][row] == day


def test_the_logger_days_carry_the_dither_and_where_the_box_cut_it(tmp_path: Path) -> None:
    arrays = _write_day(tmp_path / "a")
    columns = track_r.columns([track_r.read_day(tmp_path / "a")])
    np.testing.assert_array_equal(columns["dither"], (arrays["factors"] - arrays["base"]).T.ravel())
    assert columns["clipped"].dtype == bool
    assert np.flatnonzero(columns["clipped"]).tolist() == [1 * PERIODS + 7]


def test_a_day_without_the_logger_has_no_instrument_column(tmp_path: Path) -> None:
    _write_day(tmp_path / "a", log="none")
    columns = track_r.columns([track_r.read_day(tmp_path / "a")])
    assert not {"base", "dither", "clipped"} & set(columns)


def test_the_panel_is_the_librarys_with_the_day_as_cluster(tmp_path: Path) -> None:
    _write_day(tmp_path / "a")
    _write_day(tmp_path / "b", day=1, seed=3)
    days = [track_r.read_day(tmp_path / "a"), track_r.read_day(tmp_path / "b")]
    read = track_r.panel(days)
    assert isinstance(read, chc.Panel)
    assert (read.unit, read.time, read.cluster) == ("unit", "period", "cluster")
    assert read.provenance.n_rows == 2 * ZONES * PERIODS


@pytest.mark.parametrize(
    ("second", "match"),
    [
        ({"vehicles": 200}, "vehicles"),
        ({"log": "none"}, "some days and not others"),
        ({"log": "partial"}, "in part"),
    ],
)
def test_days_that_do_not_make_one_log_are_refused(
    tmp_path: Path, second: dict, match: str
) -> None:
    _write_day(tmp_path / "a")
    _write_day(tmp_path / "b", day=1, **second)
    days = [track_r.read_day(tmp_path / "a"), track_r.read_day(tmp_path / "b")]
    with pytest.raises(ValueError, match=match):
        track_r.columns(days)


def test_factors_outside_the_box_are_refused(tmp_path: Path) -> None:
    arrays = _write_day(tmp_path / "a")
    arrays["factors"][3, 0] = 2.5
    np.savez(tmp_path / "a" / "periods.npz", allow_pickle=False, **arrays)
    with pytest.raises(ValueError, match="leave the box"):
        track_r.read_day(tmp_path / "a")
