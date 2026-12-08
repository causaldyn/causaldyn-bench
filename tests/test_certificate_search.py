"""BN5's search, tested before any of its results is read (R23).

The oracle: on every certificate it targets, the search must find a wrong certificate planted in the
bench's harness, the library's own mutant or one that is wrong only in a corner of the box, and
confirm it by the frozen test; and on the drift alarm, whose bound has a machine-checked core, it
must confirm nothing inside the proof's premises. The budgets here are the oracle's, far below the
frozen design's, so that the gate runs in minutes.
"""

from __future__ import annotations

import dataclasses
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chc.dynamics import LinearDynamics
from chc.integrate import rollout

from causaldyn_bench.certificate_search import (
    ALPHA,
    DESIGN_PATH,
    Budget,
    Parameter,
    Progress,
    Sweep,
    binomial_p,
    decode,
    design_record,
    design_text,
    holm,
    search,
)
from causaldyn_bench.certificate_worlds import SPECS, OpeWorld, resolve, rk4_map

SPEC = {spec.key: spec for spec in SPECS}
INDEX = {spec.key: c for c, spec in enumerate(SPECS)}


def _oracle_budget(
    replicates: int, shortlist_replicates: int, random_points: int = 60, generations: int = 3
) -> Budget:
    return Budget(
        random_points=random_points,
        generations=generations,
        generation_points=random_points // 2,
        replicates=replicates,
        elite=0.1,
        step=0.7,
        spread_floor=0.02,
        shortlist=5,
        shortlist_replicates=shortlist_replicates,
        confirm_replicates=400,
    )


# A safety world compiles its plan and its audit anew, seconds each, so its search is the smallest.
ORACLE_BUDGET = {
    "ope": _oracle_budget(10, 100),
    "drift": _oracle_budget(20, 100),
    "safety": _oracle_budget(10, 50, random_points=30, generations=2),
}


def _search(key: str, tmp_path) -> dict:
    name = key.partition("@")[0]
    inside = SPEC[name].sweeps[0]
    sweep = dataclasses.replace(inside, budget=ORACLE_BUDGET[name])
    with jax.enable_x64(True):
        result = search(INDEX[name], 0, key, sweep, Progress(tmp_path / "progress.jsonl"))
    return dataclasses.asdict(result)


def test_a_choice_of_one_value_is_fixed_and_the_scales_cover_their_ends():
    assert Parameter("x", scale="choice", choices=("a",)).decode(0.99) == "a"
    assert Parameter("x", scale="choice", choices=(1, 2, 3)).decode(1.0) == 3
    assert Parameter("x", 20, 300, "int").decode(0.5) == 160
    log = Parameter("x", 0.1, 10.0, "log")
    assert math.isclose(log.decode(0.5), 1.0)
    assert math.isclose(log.decode(1.0), 10.0)


def test_the_binomial_test_is_exact_and_a_universal_claim_falls_to_one_violation():
    # Maxima, exactly: 1 - sum(binomial(100, k) (1/20)^k (19/20)^(100 - k), k, 0, 9)
    assert math.isclose(binomial_p(10, 100, 0.05), 0.028188294163416, rel_tol=1e-9)
    assert binomial_p(0, 100, 0.05) == 1.0
    assert binomial_p(1, 5, 0.0) == 0.0
    assert binomial_p(0, 5, 0.0) == 1.0


def test_holm_steps_down_and_stops_at_the_first_acceptance():
    assert holm({"a": 0.001, "b": 0.004, "c": 0.02}) == {"a": True, "b": True, "c": False}
    assert holm({"a": 0.006, "b": 0.006, "c": 0.0}) == {"c": True, "a": False, "b": False}


def test_the_committed_design_is_the_one_the_code_runs():
    assert DESIGN_PATH.read_text() == design_text(design_record())


def test_each_sweep_outside_the_box_relaxes_its_premise_and_keeps_the_rest():
    for spec in SPECS:
        inside = {p.name: p for p in spec.sweeps[0].box}
        assert spec.sweeps[0].name == "inside"
        for sweep in spec.sweeps[1:]:
            assert [p.name for p in sweep.box] == list(inside), sweep.name
            moved = [p.name for p in sweep.box if p != inside[p.name]]
            assert 1 <= len(moved) <= 2, (spec.key, sweep.name, moved)


def test_a_clipped_dither_whose_logged_density_rounds_to_zero_is_refused_not_a_crash():
    # Noise 1.8 drives the state, so the clip leaves the action ~40 dithers of 0.05 from nominal.
    sweep = next(s for s in SPEC["drift"].sweeps if s.name == "dither_logged")
    units = np.random.default_rng(0).random((29, len(sweep.box)))[28]
    world = {p.name: p.decode(u) for p, u in zip(sweep.box, units, strict=True)}
    assert world["dither"] < 0.06 and world["noise"] > 1.7
    certificate = resolve("drift")
    assert certificate.run(world, [[7, 28]]) == (0, 0)


def test_the_planted_safety_plant_steps_by_the_map_the_library_rolls_out():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (2, 2))
    actions = rng.uniform(-2, 2, (12, 2))
    with jax.enable_x64(True):
        expected = np.asarray(
            rollout(
                LinearDynamics(jnp.asarray(a), jnp.asarray(b)),
                jnp.zeros(2),
                jnp.asarray(actions),
                0.2,
            )
        )
    phi, gamma = rk4_map(a, b, 0.2)
    x, path = np.zeros(2), [np.zeros(2)]
    for u in actions:
        x = phi @ x + gamma @ u
        path.append(x)
    np.testing.assert_allclose(np.array(path), expected, rtol=0, atol=1e-12)


def test_the_ope_truth_is_the_plans_long_run_cost():
    box = SPEC["ope"].sweeps[0].box
    world = decode(box, [0.5] * len(box))
    spec = OpeWorld.of(world)
    rng = np.random.default_rng(1)
    steps, k, offset = 400_000, spec.plan.gain[0], float(spec.plan.offset[0])
    shocks = spec.noise * rng.standard_normal((steps, 2))
    x, costs = np.zeros(2), np.empty(steps)
    for t in range(steps):
        u = float(k @ x) + offset
        costs[t] = 0.5 * (x @ x + u * u)
        x = spec.a @ x + spec.b[:, 0] * u + shocks[t]
    batches = costs[1000:].reshape(399, -1).mean(axis=1)
    se = batches.std(ddof=1) / math.sqrt(batches.size)
    assert abs(costs[1000:].mean() - spec.truth()) < 4.0 * se


def test_a_stopped_search_resumes_to_the_result_of_one_that_ran_through(tmp_path):
    inside = SPEC["drift"].sweeps[0]
    budget = Budget(8, 1, 4, 5, 0.25, 0.7, 0.02, 2, 10, 20)
    sweep = Sweep("inside", inside.premise, inside.box, budget)
    whole, cut = tmp_path / "whole.jsonl", tmp_path / "cut.jsonl"
    with jax.enable_x64(True):
        through = search(INDEX["drift"], 0, "drift", sweep, Progress(whole))
        lines = whole.read_text().splitlines()
        cut.write_text("\n".join(lines[:10]) + "\n")
        resumed = search(INDEX["drift"], 0, "drift", sweep, Progress(cut))
    assert dataclasses.replace(resumed, seconds=0.0) == dataclasses.replace(through, seconds=0.0)
    records = [json.loads(line) for line in lines[:10]]
    first = {r["index"]: r for r in records if r["stage"] == "random"}
    again = Progress(cut).stage("random", 0)
    assert all(again[i].violations == first[i]["violations"] for i in first)


@pytest.mark.parametrize(
    ("key", "where"),
    [
        ("ope@shrink:0.8", None),
        ("ope@corner:0.5", lambda w: w["transitions"] == 500 and w["arm"].startswith("fqe")),
        ("drift@arl:0.1", None),
        ("drift@radius:0.5", lambda w: max(abs(w["edge_1"]), abs(w["edge_2"])) > 0.5),
        ("safety@all", None),
        ("safety@plus_one", None),
    ],
)
def test_the_search_finds_and_confirms_each_planted_break(key, where, tmp_path):
    """Confirmed below ``ALPHA / 3``, the threshold the first of three certificates meets under
    Holm, and where the planted error lives when it lives in a corner."""
    result = _search(key, tmp_path)
    confirmation = result["confirmation"]
    assert confirmation["p_value"] <= ALPHA / 3, (key, result["candidate"], confirmation)
    # the interval is tested against Track O's two points over nominal, the alarm and the audit
    # against their stated levels alone
    tolerance = 0.02 if key.startswith("ope") else 0.0
    assert math.isclose(confirmation["null"], result["level"] + tolerance)
    assert confirmation["p_value_nominal"] <= confirmation["p_value"]
    if where is not None:
        assert where(result["candidate"]["world"]), result["candidate"]["world"]


def test_the_search_confirms_no_break_of_the_drift_bound_inside_its_proofs_premises(tmp_path):
    result = _search("drift", tmp_path)
    assert result["confirmation"]["p_value"] > ALPHA, result


def test_a_planted_key_names_a_known_error():
    assert resolve("drift@arl:0.1").key == "drift@arl:0.1"
    with pytest.raises(ValueError, match="no planted"):
        resolve("drift@tube:0.5")
