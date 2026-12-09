"""Track R's days read into the library's panel: one row per zone, day and 15-minute period.

A day is the folder ``scripts/fleetpy/day.py`` writes: ``periods.npz``, each array ``(96, zones)``,
and ``meta.json``, the run's settings. :func:`panel` stacks days into a :class:`chc.Panel` whose
unit is a zone on one day, ``"w<world>:d<day>:z<zone>"``, whose time is the period, 0 to 95, a step
of 1, and whose cluster is the day, ``"w<world>:d<day>"``: a day's zones share one fleet, so their
errors move together.

The columns, each a period's and a zone's:

* ``factor``, the lever: the fare factor the day's policy set, on the box ``[0.6, 2]``;
* ``requests``, ``offered`` and ``accepted``, the riders who asked, were offered a ride and took
  it; ``revenue``, the fares they paid, and ``list_fares`` and ``lost_list_fares``, the list fares
  of every request and of those not taken, all in cents;
* ``idle``, the vehicles idle in the zone at the period's start, when the factor is set;
* on the logger's days, ``base``, the status quo's rule under the logger, ``dither``, the factor
  less ``base``, and ``clipped``, where the logger's draw left the box. ``dither`` is the logger's
  draw wherever ``clipped`` is False; where it is True, the box cut the draw, and the deviation
  depends on ``base`` as well.

A share is left to the reader: a zone with no request in a period has none, and a panel holds no
missing number.

:func:`panel` refuses days that do not belong in one log: days of different FleetPy commits,
fleets or rider spreads, and days of which some were logged by the dithered logger and some not, or
in part.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import chc
import numpy as np

from causaldyn_bench.track_r.policies import BOX, PERIODS

COUNTS = ("requests", "offered", "accepted", "fares", "list_fares", "lost_list_fares", "idle")
LOGGED = ("base", "clipped")
SHARED = ("fleetpy_commit", "vehicles", "sd")  # what every day of one log has in common


@dataclass(frozen=True)
class Day:
    """One simulated day: its ``meta.json`` and its ``periods.npz``, each array ``(96, zones)``."""

    meta: dict[str, Any]
    arrays: dict[str, np.ndarray]

    @property
    def zones(self) -> int:
        return self.arrays["factors"].shape[1]

    @property
    def log(self) -> Literal["full", "none", "partial"]:
        """Whether the dithered logger set every period's factors, none or some."""
        if not all(name in self.arrays for name in LOGGED):
            return "none"
        missing = np.isnan(self.arrays["base"])
        return "none" if missing.all() else "partial" if missing.any() else "full"


def read_day(folder: Path) -> Day:
    """The day ``day.py`` wrote into ``folder``.

    Raises:
        ValueError: on an array that is not ``(96, zones)`` like the factors, or factors outside
            the box.
    """
    meta = json.loads((folder / "meta.json").read_text())
    with np.load(folder / "periods.npz", allow_pickle=False) as stored:
        arrays = {name: np.asarray(stored[name], dtype=np.float64) for name in stored.files}
    factors = arrays["factors"]
    if factors.ndim != 2 or factors.shape[0] != PERIODS:
        raise ValueError(f"{folder}: factors are {factors.shape}, not ({PERIODS}, zones)")
    for name, array in arrays.items():
        if array.shape != factors.shape:
            raise ValueError(f"{folder}: {name} is {array.shape}, the factors {factors.shape}")
    if np.any(factors < BOX[0]) or np.any(factors > BOX[1]):
        raise ValueError(f"{folder}: factors leave the box {BOX}")
    return Day(meta, arrays)


def columns(days: Sequence[Day]) -> dict[str, np.ndarray]:
    """The days' rows, unit by unit and period by period within a unit.

    Raises:
        ValueError: on no day, days that differ in a setting of :data:`SHARED` or in their zones,
            a day the dithered logger set in part, or days of which it set some and not others.
    """
    if not days:
        raise ValueError("a panel needs a day")
    first = days[0]
    for day in days[1:]:
        for key in SHARED:
            if day.meta[key] != first.meta[key]:
                raise ValueError(
                    f"world {day.meta['world']} day {day.meta['day']} has {key} "
                    f"{day.meta[key]!r}, world {first.meta['world']} day {first.meta['day']} "
                    f"{first.meta[key]!r}: one log runs one plant"
                )
        if day.zones != first.zones:
            raise ValueError(f"days of {first.zones} and of {day.zones} zones")
    logs = {day.log for day in days}
    if "partial" in logs:
        raise ValueError("a day the dithered logger set in part has no instrument in the rest")
    if len(logs) > 1:
        raise ValueError("the dithered logger set some days and not others")
    zones = np.arange(first.zones)
    periods = np.arange(PERIODS)
    out: dict[str, list[np.ndarray]] = {}

    def add(name: str, values: np.ndarray) -> None:
        out.setdefault(name, []).append(values)

    for day in days:
        world, index = int(day.meta["world"]), int(day.meta["day"])
        # rows run unit by unit: the transposed (zones, 96) arrays, flattened
        add("unit", np.array([f"w{world}:d{index}:z{z}" for z in zones]).repeat(PERIODS))
        add("cluster", np.full(first.zones * PERIODS, f"w{world}:d{index}"))
        add("period", np.tile(periods, first.zones))
        add("world", np.full(first.zones * PERIODS, world))
        add("day", np.full(first.zones * PERIODS, index))
        add("zone", zones.repeat(PERIODS))
        add("factor", day.arrays["factors"].T.ravel())
        for name in COUNTS:
            add("revenue" if name == "fares" else name, day.arrays[name].T.ravel())
        if day.log == "full":
            add("base", day.arrays["base"].T.ravel())
            add("dither", (day.arrays["factors"] - day.arrays["base"]).T.ravel())
            add("clipped", day.arrays["clipped"].T.ravel() > 0.5)
    return {name: np.concatenate(parts) for name, parts in out.items()}


def panel(days: Sequence[Day]) -> chc.Panel:
    """The days as one :class:`chc.Panel` (the module says which columns it holds).

    Raises:
        ValueError: as :func:`columns` does.
    """
    return chc.Panel.from_frame(
        columns(days), unit="unit", time="period", frequency=1, cluster="cluster"
    )
