"""Track R: a fare factor per origin zone and 15-minute period on FleetPy's Manhattan case study.

**The plant** is FleetPy (Engelhardt et al., TUM-VT, MIT licence) at a pinned commit, with its
Manhattan case study's network and demand (Zenodo 10.5281/zenodo.15187906, CC BY 4.0), neither
copied into this repository. Its label is "third-party fleet, network and demand; bench-written
price response": the case study's demand files hold no price response, so the riders' law is the
bench's (``scripts/fleetpy/day.py``). FleetPy has no driver-supply model, and this plant prices and
does not rebalance, so the track scores a price lever, not a driver incentive.

**Two environments.** FleetPy runs in the environment ``scripts/fleetpy.txt`` pins, never in this
lock: ``scripts/fleetpy/`` holds its side, the day runner, the plug-in checks and the fetch, each
run as a script there, one simulated day per process. This package is the bench's side, run here:
:mod:`~causaldyn_bench.track_r.policies`, which the day runner also loads by its file's path, and
:mod:`~causaldyn_bench.track_r.panel`, which reads the days' records into the library's panel. The
two sides exchange files only: a policy's JSON or a ``(96, zones)`` schedule in, a day's
``periods.npz`` and ``meta.json`` out.

**The arms** are :mod:`~causaldyn_bench.track_r.arms`, the five frozen ones, and
:mod:`~causaldyn_bench.track_r.chc_arm`; :mod:`~causaldyn_bench.track_r.score` reads their scored
days side by side, and :mod:`~causaldyn_bench.track_r.campaign` runs a set of worlds end to end.
"""
