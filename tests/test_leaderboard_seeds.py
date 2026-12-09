"""The frozen-seed leaderboard: its reader reproduces Track L's committed intervals, its seed file
names a baseline the previous snapshot ran for every track, a seeded track's interval and paired
difference are the bootstrap the seed file fixes, a single instance prints no interval, and a run
that misses a seed or a baseline is refused."""

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from causaldyn_bench import leaderboard
from causaldyn_bench.dcbo_track import ARMS, CHC
from causaldyn_bench.leaderboard import (
    DESIGN,
    EXPLORATORY,
    FLOAT32_ROUNDING,
    PREVIOUS,
    SINGLE,
    Design,
    _versions,
    check_baselines,
    frozen_markdown,
    frozen_snapshot,
    load_records,
    preregistration_line,
    rank_flips,
    rescore,
    save_frozen,
    summarise,
)
from causaldyn_bench.oracles import LEADERBOARD, ORACLES, oracle_line
from causaldyn_bench.tracks import TrackResult

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def design(monkeypatch: pytest.MonkeyPatch) -> Design:
    monkeypatch.chdir(ROOT)
    return Design.load(DESIGN)


def _row(seed: int | None, track: str, method: str, value: float, **extra: Any) -> dict[str, Any]:
    return {
        "seed": seed,
        "track": track,
        "method": method,
        "metric": extra.get("metric", "ate_error"),
        "value": value,
        "lower_is_better": True,
        "in_sample": extra.get("in_sample"),
    }


def _track_l_cells() -> dict[str, dict[str, str]]:
    """``results/track_l.md``'s total-regret cells, arm -> SCM -> cell, and CHC less DCBO's."""
    page = (ROOT / "results" / "track_l.md").read_text()
    names = ("stat", "ind", "nonstat")
    cells: dict[str, dict[str, str]] = {}
    for line in page.splitlines():
        parts = [p.strip() for p in line.strip("|").split("|")]
        if len(parts) == 4 and re.match(r"-?\d+\.\d{4} \[", parts[1]):
            arm = "difference" if parts[0].startswith("total regret, CHC minus") else parts[0]
            cells.setdefault(arm, dict(zip(names, parts[1:], strict=True)))
    return cells


def test_the_reader_reproduces_track_l_s_committed_intervals(design: Design) -> None:
    """The oracle of the reader: the seed file's reader, fed Track L's committed per-seed regrets
    on its own ten seeds, prints every interval ``results/track_l.md`` prints, to its digits."""
    report = json.loads((ROOT / "results" / "track_l.json").read_text())
    records = [
        _row(run["seed"], f"L-dcbo-{scm}", arm, float(sum(run["regret"])), metric="regret")
        for scm, block in report["scms"].items()
        for arm in ARMS
        for run in block["runs"][arm]
    ]
    assert report["boot"] == design.resamples
    scored = {(s.track, s.method): s for s in summarise(records, design, x64=False)}
    cells = _track_l_cells()
    assert set(cells) == {*ARMS, "difference"}
    for scm in ("stat", "ind", "nonstat"):
        track = f"L-dcbo-{scm}"
        assert design.expected_seeds(track) == tuple(report["seeds"])
        for arm in ARMS:
            assert scored[track, arm].score.cell() == cells[arm][scm], (scm, arm)
        assert scored[track, CHC].difference.cell() == cells["difference"][scm], scm
        assert scored[track, "DCBO"].difference.cell() == "0.0000 [0.0000, 0.0000]"


def test_the_seed_file_names_a_run_baseline_for_every_track_on_the_board(design: Design) -> None:
    assert design.seeds == tuple(range(1, 21)) and design.seen == (0,)
    assert design.resamples == 10_000 and design.level == 0.95
    previous = json.loads((ROOT / PREVIOUS).read_text())
    methods: dict[str, set[str]] = {}
    for row in previous:
        methods.setdefault(row["track"], set()).add(row["method"])
    board = {track for track, entry in ORACLES.items() if entry.report == LEADERBOARD}
    assert set(design.baselines) == board == set(methods)
    for track, names in methods.items():
        for method in names:
            assert design.comparator(track, method) in names, (track, method)
    check_baselines(design, previous)


def test_a_seeded_track_reads_the_paired_bootstrap_the_seed_file_fixes(design: Design) -> None:
    rng = np.random.default_rng(7)
    naive = 1.0 + rng.standard_normal(20)
    adjusted = 0.1 * rng.standard_normal(20) ** 2
    records = [
        r
        for i, seed in enumerate(design.seeds)
        for r in (
            _row(seed, "C-effect", "naive", float(naive[i])),
            _row(seed, "C-effect", "backdoor-CHC", float(adjusted[i])),
        )
    ]
    scored = {s.method: s for s in summarise(records, design, x64=False)}
    idx = np.random.default_rng(0).integers(0, 20, size=(10_000, 20))
    for method, values in (("naive", naive), ("backdoor-CHC", adjusted)):
        lo, hi = np.quantile(values[idx].mean(axis=1), [0.025, 0.975])
        assert (scored[method].score.lo, scored[method].score.hi) == (lo, hi)
        assert scored[method].score.mean == values.mean()
    gap = adjusted - naive
    lo, hi = np.quantile(gap[idx].mean(axis=1), [0.025, 0.975])
    difference = scored["backdoor-CHC"].difference
    assert (difference.mean, difference.lo, difference.hi) == (gap.mean(), lo, hi)
    assert scored["naive"].seed0 == pytest.approx(1.1998, abs=5e-5)

    page = frozen_markdown(list(scored.values()), design)
    section = page.split("## C-effect", 1)[1]
    assert "seeds 1..20 (20); baseline naive" in section
    assert "| 2 | naive | " in section and " | baseline | 1.1998 |" in section
    assert SINGLE not in section


def test_a_single_instance_prints_no_interval(design: Design) -> None:
    records = [
        _row(None, "D-adaptive-cv", method, value, metric="regret")
        for method, value in (("uniform", 330.4), ("myopic", 166.0), ("CHC-MPC", 0.0))
    ]
    scored = summarise(records, design, x64=False)
    assert all(s.score.lo is None and s.difference.lo is None for s in scored)
    page = frozen_markdown(scored, design)
    assert f"{SINGLE}; baseline myopic" in page
    assert "| 1 | CHC-MPC **(best)** | 0.0000 | -166.0000 | 0.0000 |" in page
    assert "[" not in page.split("## D-adaptive-cv", 1)[1]
    assert [row["interval"] for row in frozen_snapshot(scored)] == [None] * 3


def test_track_a_prints_its_held_out_and_in_sample_scores_side_by_side(design: Design) -> None:
    records = [
        _row(seed, "A-onestep", method, held, metric="rmse", in_sample=fit)
        for seed in design.seeds
        for method, held, fit in (
            ("dlm", 0.05 + seed * 1e-4, 0.03),
            ("hybrid-CHC", 0.002 + seed * 1e-5, 0.002),
        )
    ]
    scored = summarise(records, design, x64=False)
    page = frozen_markdown(scored, design)
    assert "| rank | method | mean [95%] | minus baseline [95%] | in-sample mean [95%] |" in page
    rows = {row["method"]: row for row in frozen_snapshot(scored)}
    assert rows["dlm"]["in_sample"]["mean"] == pytest.approx(0.03)
    assert rows["hybrid-CHC"]["seed0"] == pytest.approx(0.0021, abs=5e-5)


def test_a_run_that_misses_a_seed_or_a_baseline_is_refused(design: Design) -> None:
    records = [_row(seed, "C-effect", "naive", 1.0) for seed in design.seeds[:-1]]
    with pytest.raises(ValueError, match="ran at seeds"):
        summarise(records, design, x64=False)
    twice = [_row(seed, "C-effect", "naive", 1.0) for seed in (*design.seeds, 1)]
    with pytest.raises(ValueError, match="ran at seeds"):
        summarise(twice, design, x64=False)
    with pytest.raises(ValueError, match="'dlm' did not run"):
        check_baselines(design, [_row(1, "A-onestep", "hybrid-CHC", 0.1)])
    with pytest.raises(ValueError, match="no baseline for Z-new"):
        check_baselines(design, [_row(1, "Z-new", "m", 0.1)])
    with pytest.raises(ValueError, match="below a exact oracle"):
        summarise(
            [_row(1, "K-payoff", "oracle", -1e-3, metric="closed-loop regret")], design, x64=False
        )


def test_a_float32_regret_a_few_ulps_below_its_oracle_is_rounding(design: Design) -> None:
    """The frozen run's worst: Track H's expected planner on the exact oracle's plan, 1.9e-6
    below it in float32. Past :data:`FLOAT32_ROUNDING` the oracle is broken."""
    records = [
        r
        for seed in design.seeds
        for r in (
            _row(seed, "H-marketplace", "naive-causal", 3.0, metric="regret"),
            _row(
                seed,
                "H-marketplace",
                "equilibrium-CHC expected",
                -1.9073486328125e-06,
                metric="regret",
            ),
        )
    ]
    assert summarise(records, design, x64=False)[1].score.mean < 0.0
    # the runs' precision decides, not the reading process's: an x64 run has no rounding to spend
    with pytest.raises(ValueError, match="below a exact oracle"):
        summarise(records, design, x64=True)
    records[1]["value"] = -2 * FLOAT32_ROUNDING
    with pytest.raises(ValueError, match="below a exact oracle"):
        summarise(records, design, x64=False)


def test_a_seed_file_that_reuses_a_seen_seed_is_refused(tmp_path: Path) -> None:
    raw = json.loads((ROOT / DESIGN).read_text())
    raw["seeds"] = [0, 1]
    path = tmp_path / "seeds.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="include a seen one"):
        Design.load(str(path))


def test_the_frozen_board_reads_its_runs_and_carries_track_e(
    design: Design, tmp_path: Path
) -> None:
    """End to end on made-up runs: every frozen seed's file and the once-run read into a page whose
    every section states its pre-registration and oracle label before its table, with Track E's
    latencies carried from the previous snapshot, not re-timed."""
    runs = tmp_path / "runs"
    runs.mkdir()
    versions = _versions()
    for seed in design.seeds:
        rows = [_row(seed, "C-effect", m, v) for m, v in (("naive", 1.2), ("backdoor-CHC", 0.0))]
        (runs / f"seed-{seed}.json").write_text(json.dumps({**versions, "rows": rows}))
    once = [_row(None, "D-adaptive-cv", m, v, metric="regret") for m, v in (("myopic", 1.0),)]
    (runs / "once.json").write_text(json.dumps({**versions, "rows": once}))

    records = load_records(design, runs)
    assert {(r["track"], r["seed"]) for r in records if r["track"] == "E-systems"} == {
        ("E-systems", None)
    }
    scored = summarise(records, design, x64=False)
    out = save_frozen(scored, design, str(tmp_path / "results"))
    page = (out / "leaderboard.md").read_text()
    for track in ("C-effect", "D-adaptive-cv", "E-systems"):
        head = page.split(f"## {track}", 1)[1].split("\n| rank |", 1)[0].splitlines()
        assert preregistration_line(track) in head and oracle_line(track) in head, track
    assert EXPLORATORY in page.split("## E-systems", 1)[1].splitlines()  # old latencies
    assert "signed in tag `leaderboard-seeds-v1`" in page
    assert "| 1 | known-only **(best)** | 0.6366 | baseline | 0.6366 |" in page
    assert rank_flips(scored) == []

    (runs / "seed-20.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"seed-20\.json"):
        load_records(design, runs)


def test_a_rank_that_flips_since_seed_0_is_named(design: Design) -> None:
    records = [
        r
        for seed in design.seeds
        for r in (_row(seed, "C-effect", "naive", 0.0), _row(seed, "C-effect", "backdoor-CHC", 1.0))
    ]
    assert rank_flips(summarise(records, design, x64=False)) == [
        "C-effect: backdoor-CHC > naive -> naive > backdoor-CHC"
    ]


def test_a_rescored_run_prints_the_replaced_oracle_beside_the_new_one(
    design: Design, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``rescore`` swaps a run's rows of a replaced oracle for new ones and keeps the old beside
    them; the board reads the old under the same resample in a column of its own, unchecked
    (a superseded regret may be negative), and a run is rescored once only."""
    runs = tmp_path / "runs"
    runs.mkdir()
    versions = _versions()
    old = {"no-incentive": 1.0, "equilibrium-CHC": -2e-7}
    for seed in design.seeds:
        rows = [_row(seed, "D-interference", m, v, metric="regret") for m, v in old.items()]
        rows.append(_row(seed, "C-effect", "naive", 1.0))
        (runs / f"seed-{seed}.json").write_text(json.dumps({**versions, "rows": rows}))
    once = [_row(None, "D-adaptive-cv", "myopic", 1.0, metric="regret")]
    (runs / "once.json").write_text(json.dumps({**versions, "rows": once}))

    def fake(seed: int | None) -> tuple[list[TrackResult], dict[str, Any]]:
        if seed is None:
            check = {"optimum": 2.0, "bound": 2.0, "relaxed": 2.0, "early": 0.0}
            return [TrackResult("D-adaptive-cv", "myopic", "regret", 1.5)], {"D-adaptive-cv": check}
        rows = [
            TrackResult("D-interference", "no-incentive", "regret", 1.2),
            TrackResult("D-interference", "equilibrium-CHC", "regret", 0.1),
        ]
        return rows, {"D-interference": {"exact": 8.0, "multistart": 8.0 - 1e-3 * (seed == 3)}}

    monkeypatch.setattr(leaderboard, "oracle_rows", fake)
    for seed in (*design.seeds, None):
        rescore(seed, design, runs)
    with pytest.raises(ValueError, match="rescored already"):
        rescore(1, design, runs)
    payload = json.loads((runs / "seed-1.json").read_text())
    assert [r["method"] for r in payload["rows"]] == ["naive", "no-incentive", "equilibrium-CHC"]
    assert [r["value"] for r in payload["superseded"]] == list(old.values())

    scored = {
        (s.track, s.method): s for s in summarise(load_records(design, runs), design, x64=False)
    }
    chc = scored["D-interference", "equilibrium-CHC"]
    assert chc.score.mean == pytest.approx(0.1)
    assert chc.superseded is not None and chc.superseded.mean == pytest.approx(-2e-7)
    assert scored["C-effect", "naive"].superseded is None
    out = save_frozen(list(scored.values()), design, str(tmp_path / "results"), runs)
    page = (out / "leaderboard.md").read_text()
    section = page.split("## D-interference", 1)[1].split("## ", 1)[0]
    assert "| previous oracle [95%] | seed 0, previous snapshot |" in section
    assert "reaches it to 1e-6 at 19, falls short by at most 1.0e-03" in section
    assert "previous oracle" not in page.split("## C-effect", 1)[1].split("## ", 1)[0]
    cv = page.split("## D-adaptive-cv", 1)[1]
    assert "| 1 | myopic **(best)** | 1.5000 | baseline | 1.0000 | 166.0176 |" in cv
