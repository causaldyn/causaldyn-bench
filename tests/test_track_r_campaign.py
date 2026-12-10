"""Track R's runs: the design's days and worlds, the day commands, resuming, and the plans'
record."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from causaldyn_bench.track_r import campaign
from causaldyn_bench.track_r.arms import ARMS
from causaldyn_bench.track_r.synthetic import synthetic_log


def test_the_scored_days_are_other_samples_and_riders_than_the_logged() -> None:
    logged = campaign.logging_days(900)
    scored = campaign.scored_days()
    assert len(logged) == len(scored) == 16
    assert {job.day for job in logged}.isdisjoint(day for day, _ in scored)
    assert {job.day_file for job in logged}.isdisjoint(name for _, name in scored)
    dates = {name.split("_sample")[0] for _, name in scored}
    assert dates == {job.day_file.split("_sample")[0] for job in logged} == set(campaign.DATES)
    assert all(job.policy == {"kind": "dithered", "scale": 0.1} for job in logged)
    # sample 3 alone keeps each day's index and riders: the pilot's days are that design's pilot
    third = campaign.scored_days(8, (3,))
    assert [day for day, _ in third] == list(range(16, 32, 2))
    assert set(third) <= set(scored)
    assert all(name.endswith("_sample_5_3.csv") for _, name in third)


def test_no_scored_world_is_a_pilot_or_the_development_world() -> None:
    pilot = set(campaign.PILOT_WORLDS) | set(campaign.DEVELOPMENT_WORLDS)
    assert pilot.isdisjoint(campaign.SCORED_WORLDS)
    assert campaign.worlds_of("900-907") == list(campaign.PILOT_WORLDS)
    assert campaign.worlds_of("0,5-6") == [0, 5, 6]


def test_a_day_runs_day_py_in_fleetpys_environment_behind_its_wrap() -> None:
    job = campaign.logging_days(900)[3]
    line = campaign.command(job, Path("/runs/w900_d3_log"), ["systemd-run", "--scope"])
    assert line[:2] == ["systemd-run", "--scope"]
    assert line[line.index("python") + 1 : line.index("python") + 3] == ["-I", str(campaign.DAY)]
    assert json.loads(line[line.index("--policy") + 1]) == job.policy
    assert line[line.index("--out") + 1] == "/runs/w900_d3_log"
    assert line[line.index("--vehicles") + 1] == "80"


def test_a_finished_day_is_not_run_again_and_a_failed_one_is_named(tmp_path: Path) -> None:
    jobs = campaign.logging_days(900, 3)
    done = tmp_path / "days" / jobs[0].name
    done.mkdir(parents=True)
    (done / "meta.json").write_text("{}")
    ran = []

    def runner(line, **kwargs) -> subprocess.CompletedProcess:
        out = line[line.index("--out") + 1]
        ran.append(Path(out).name)
        return subprocess.CompletedProcess(line, 1 if out.endswith("d2_log") else 0)

    failed = campaign.run_days(jobs, tmp_path, tmp_path, parallel=2, runner=runner)
    assert sorted(ran) == [jobs[1].name, jobs[2].name]
    assert failed == [jobs[2].name]


def _logger_days(root: Path, world: int, count: int) -> list[campaign.DayJob]:
    """``count`` logging days written as day.py writes them, from one synthetic log."""
    jobs = campaign.logging_days(world, count)
    log = synthetic_log(days=count, zones=3)
    for i, job in enumerate(jobs):
        folder = root / "days" / job.name
        folder.mkdir(parents=True)
        accepted = log.accepted[i]
        np.savez(
            folder / "periods.npz",
            factors=log.factors[i],
            accepted=accepted,
            requests=log.requests[i],
            offered=log.requests[i],
            fares=log.factors[i] * log.accepted_list_fares[i],
            list_fares=log.accepted_list_fares[i] + 500.0 * (log.requests[i] - accepted),
            lost_list_fares=500.0 * (log.requests[i] - accepted),
            idle=np.zeros_like(accepted),
            base=log.factors[i] - log.dither[i],
            clipped=log.clipped[i] * 1.0,
        )
        meta = {
            "world": world,
            "day": job.day,
            "day_file": job.day_file,
            "vehicles": 80,
            "sd": 0.4,
            "fleetpy_commit": "c8137",
            "medians": log.medians.tolist(),
        }
        (folder / "meta.json").write_text(json.dumps(meta))
    return jobs


def test_every_arm_plans_each_scored_day_from_the_worlds_logging_days(tmp_path: Path) -> None:
    logging = _logger_days(tmp_path, 900, 4)
    scored = campaign.scored_days(2)
    jobs = campaign.plan_world(tmp_path, logging, scored)
    assert [(job.day, job.arm) for job in jobs] == [(day, arm) for day, _ in scored for arm in ARMS]
    record = json.loads((tmp_path / "plans" / "w900_d16" / "plans.json").read_text())
    assert record["logging_days"] == [job.day_file for job in logging]
    assert record["arms"]["status_quo"]["policy"] == {"kind": "surge"}
    for arm in ("predictive", "naive_causal", "reference"):
        policy = record["arms"][arm]["policy"]
        assert policy["kind"] == "schedule" and np.load(policy["path"]).shape == (96, 3)
    assert record["arms"]["chc"]["status"] in {"planned", "refused", "uncertified", "infeasible"}
    # planned once: a second call reads the record, it does not plan again
    written = (tmp_path / "plans" / "w900_d16" / "plans.json").stat().st_mtime_ns
    assert campaign.plan_world(tmp_path, logging, scored) == jobs
    assert (tmp_path / "plans" / "w900_d16" / "plans.json").stat().st_mtime_ns == written
    with pytest.raises(ValueError, match="other logging days"):
        campaign.plan_world(tmp_path, logging[:3], scored)


def test_a_run_appends_its_cpu_seconds_to_the_campaigns_compute(tmp_path: Path) -> None:
    (tmp_path / "compute.jsonl").write_text('{"worlds": [900], "cpu_seconds": 5.0}\n')
    campaign.record_compute(tmp_path, [901, 902], "2026-12-10T00:00:00+00:00")
    lines = [json.loads(line) for line in (tmp_path / "compute.jsonl").read_text().splitlines()]
    assert [line["worlds"] for line in lines] == [[900], [901, 902]]  # a resumed run's own line
    assert lines[1]["started"] == "2026-12-10T00:00:00+00:00"
    assert lines[1]["cpu_seconds"] > 0.0
    assert lines[1]["bench_commit"] == campaign.commit(campaign.REPO)
    assert campaign.commit(tmp_path) is None  # not a checkout


def test_a_scored_run_writes_no_score_until_it_is_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(campaign, "run_days", lambda *args, **kwargs: [])
    monkeypatch.setattr(campaign, "plan_world", lambda *args, **kwargs: [])
    root = tmp_path / "run"
    campaign.main([str(root), "--fleetpy", str(tmp_path), "--worlds", "1-2", "--no-score"])
    assert not (root / "score.json").exists()
    assert [
        json.loads(line)["worlds"] for line in (root / "compute.jsonl").read_text().splitlines()
    ] == [[1, 2]]
