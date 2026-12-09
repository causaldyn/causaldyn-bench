"""A log of Track R's shape whose response is known, for the arms' tests: no fleet, no FleetPy.

Each zone's requests a period are Poisson around a day's profile. A demand shock, one a zone,
period and day, does what the status quo's rule meets on the plant: it raises the rule's factor,
``1.2 + confound shock`` held to the rule's ``[1, 1.7]``, and it raises the share of riders who
take an offer, by ``lift shock``. The logger adds ``0.1`` N(0, 1) to the rule, held to the box. The
riders who take an offer are binomial on the share

    levels_z + slope (f - 1) + spill[0] (P_k - 1) + spill[1] (P_(k-1) - 1) + lift shock,

held to ``[0, 1]``, with ``P_k`` the fleet's price level the CHC arm reads, the day's factors
weighted by its requests (:func:`causaldyn_bench.track_r.chc_arm.price_weights`). Least squares of
the riders on the factor reads ``slope`` plus the shock's pull; the logger's draw reads ``slope``.
"""

from __future__ import annotations

import numpy as np

from causaldyn_bench.track_r.arms import Log
from causaldyn_bench.track_r.chc_arm import price_weights
from causaldyn_bench.track_r.policies import BOX, PERIODS

SCALE = 0.1  # the logger's dither


def synthetic_log(
    *,
    days: int = 16,
    zones: int = 8,
    slope: float = -0.5,
    spill: tuple[float, float] = (0.1, 0.05),
    confound: float = 0.3,
    lift: float = 0.05,
    seed: int = 0,
) -> Log:
    """``days`` logging days of a world with ``zones`` zones, the day files of the case study's
    eight dates, samples 1 and 2."""
    rng = np.random.default_rng(seed)
    profile = 0.3 + np.sin(np.pi * np.arange(PERIODS) / PERIODS) ** 2
    sizes = rng.uniform(2.0, 30.0, zones)
    levels = rng.uniform(0.5, 0.6, zones)
    requests = rng.poisson(profile[:, None] * sizes, (days, PERIODS, zones)).astype(np.float64)
    shock = rng.standard_normal((days, PERIODS, zones))
    base = np.clip(1.2 + confound * shock, 1.0, 1.7)
    wanted = base + SCALE * rng.standard_normal((days, PERIODS, zones))
    clipped = (wanted < BOX[0]) | (wanted > BOX[1])
    factors = np.clip(wanted, *BOX)
    moved = np.einsum("dkz,dkz->dk", price_weights(requests), factors - 1.0)
    before = np.concatenate([np.zeros((days, 1)), moved[:, :-1]], axis=1)
    share = (
        levels
        + slope * (factors - 1.0)
        + spill[0] * moved[:, :, None]
        + spill[1] * before[:, :, None]
        + lift * shock
    )
    accepted = rng.binomial(requests.astype(np.int64), np.clip(share, 0.0, 1.0)).astype(np.float64)
    fares = rng.uniform(500.0, 900.0, (PERIODS, zones))
    dates = [f"2018-11-{day:02d}" for day in range(11, 19)]
    return Log(
        world=0,
        day_files=tuple(f"{dates[i % 8]}_sample_5_{1 + (i // 8) % 2}.csv" for i in range(days)),
        factors=factors,
        accepted=accepted,
        requests=requests,
        accepted_list_fares=accepted * fares,
        dither=np.where(clipped, 0.0, factors - base),
        clipped=clipped,
        medians=rng.uniform(1.1, 1.6, zones),
        sd=0.4,
    )
