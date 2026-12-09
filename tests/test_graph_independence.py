"""Track Q, the graph's own independences: the d-separation oracle, the lists, the generator's
graph against the draw, Holm, and version 3's stop table rebuilt from its record."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from causaldyn_bench.graph_errors import PERIODS, WORLDS, draw
from causaldyn_bench.graph_independence import (
    ALPHA,
    LIST_NAMES,
    gate_reading,
    holm,
    lists,
    oracle_check,
    replicate,
)

RESULTS = Path(__file__).resolve().parent.parent / "results"


def test_d_separated_agrees_with_brute_force_on_random_graphs():
    check = oracle_check(graphs=200, seed=1)
    assert check.queries > 1000
    assert check.disagreements == 0


@pytest.mark.parametrize("name", list(WORLDS))
def test_the_lists_do_not_move_when_unrolled_further(name):
    near, far = lists(WORLDS[name]), lists(WORLDS[name], lags=6)
    for list_name in LIST_NAMES:
        assert set(getattr(near, list_name)) == set(getattr(far, list_name))


def test_the_control_world_declares_what_its_generator_asserts():
    found = lists(WORLDS["none"])
    assert found.attributed == []
    assert set(found.wrong) == set(found.oracle) == set(found.null)


def test_denying_the_channel_asserts_what_the_world_breaks():
    texts = {str(s) for s in lists(WORLDS["non-ancestor"]).attributed}
    assert any("incentive[t-1] _||_ supply[t]" in text for text in texts)


def test_the_generator_moves_supply_by_wait_and_not_wait_by_supply():
    columns = draw(WORLDS["none"], (11, 0, 0, 0), units=4000).columns

    def at(name, lag):
        by_period = columns[name].reshape(PERIODS, -1)
        return (by_period[:-1] if lag else by_period[1:]).ravel()

    design = np.column_stack(
        [np.ones(at("supply", 1).size), *(at(n, 1) for n in ("supply", "wait", "incentive"))]
    )
    supply = np.linalg.lstsq(design, at("supply", 0), rcond=None)[0]
    wait = np.linalg.lstsq(design, at("wait", 0), rcond=None)[0]
    assert supply[2] == pytest.approx(0.03, abs=0.01)
    assert wait[1] == pytest.approx(0.0, abs=0.002)


def test_holm_steps_down_and_stops_at_the_first_acceptance():
    assert holm([0.001, 0.03, 0.5]).rejected == 1  # 0.03 passes 0.05 / 2
    assert holm([0.001, 0.02, 0.024]).rejected == 3
    assert holm([ALPHA / 2 + 1e-9, 0.9]).rejected == 0
    assert holm([]).rejected == 0


@pytest.mark.parametrize("name", list(WORLDS))
def test_version_three_stop_table_is_rebuilt_from_its_record(name):
    record = json.loads((RESULTS / "track_q_v3.json").read_text())
    committed = next(w for w in record["worlds"] if w["world"]["name"] == name)["stop"]
    assert asdict(gate_reading(record, name)) == pytest.approx(committed)


def test_a_replicate_stops_the_denied_channel():
    result = replicate(("non-ancestor", 0))
    assert result["attributed"].verdict.stopped
    assert result["wrong"].verdict.stopped
    assert set(result) == set(LIST_NAMES)
