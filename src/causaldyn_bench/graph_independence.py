"""Track Q, the graph's own independences: does testing what the wrong graph asserts stop it?

Track Q's two stops read little of the analyst's graph. The logger check (ADR 0028) tests one
implication, the levers' local Markov condition; read as a stop it beat a random one in one world
of eight (``results/track_q.md``). The dither contrast reads the logger's own draw; it beat one in
three, confounder AR, mediator and collider latent (``results/track_q_v3.md``). This track joins
the library's three primitives instead: :meth:`chc.CausalGraph.d_separated` lists the conditional
independences among the panel's columns a graph asserts, and :func:`chc.independence.gcm_test`
tests each on the panel, Holm-corrected over the graph's list.

**The graph over a panel.** A declared graph is read as ``prescribe`` reads it: an edge into a
state moves the state's next value, every other edge acts within the period, and each state's next
value follows from its own. It is unrolled ``LAGS`` periods (:meth:`chc.CausalGraph.unrolled`), and
its statements are over the columns it names at two adjacent periods, ``t-1`` and ``t``, with a
period after them; the periods before are latent. A column of the panel the graph does not name
is a column it makes no claim about. The world's own graph is read off the generator,
:func:`causaldyn_bench.graph_errors.draw`, edge by edge: it differs from Track Q's true graph
where no graph over the columns states the world (a logger that keeps half its last incentive, a
promotion that persists) and in one edge of the base every world shares. The generator moves
supply by last period's wait (``STEP[0, 1]``, 0.03) and wait not by supply; the base declares
``supply -> wait``.

**The statements.** For each pair of the declared graph's nodes in the window that no edge joins,
the conditioning set is their parents in the window, and the pair enters if the graph d-separates
it given them. That list is the procedure a caller could run, the **full** list. The plan's step
asks the narrower one, the **attributed** list: of the wrong graph's full list, the statements the
world breaks (d-connected in its generator's graph), less those the base edge alone breaks, which
Track Q's true graph shares and which are no world's error (d-separated in the generator's graph
with the base's ``supply -> wait`` in place of ``wait -> supply``). The attributed list needs the
truth, so it bounds what a caller's test can do; the full one is what it does.

**The test.** Each statement is one :func:`chc.independence.gcm_test` at degree 2, its rows a
unit's adjacent periods, its clusters the units: the units of these worlds are independent draws,
and twelve periods would give eleven clusters, whose sign changes reach no p below 2/2048, short of
Holm's threshold over a list of more than 25. A panel's graph is rejected where Holm rejects any
statement at ``ALPHA`` familywise, so where its least p is at most ``ALPHA`` over the list's length.

**The size** is the full list's rejection rate on each world's own generator graph, declared: the
null worlds, on the same panels.

The panels are Track Q version 3's, the ones its plans were fitted on: the same seed, worlds and
draws, so a panel here is the one a plan there was scored on (the logged draw is not read).

By construction, the worlds are CHC's: the track measures whether these tests see what these
graph errors leave in a panel, not how common the errors are.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import multiprocessing
import os
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from chc import CausalGraph
from chc.independence import gcm_test
from numpy.typing import NDArray

from causaldyn_bench import graph_errors_v2 as v2
from causaldyn_bench import graph_errors_v3 as v3
from causaldyn_bench.graph_errors import (
    DIRECT,
    PERIODS,
    STATES,
    WORLDS,
    Rate,
    Stop,
    World,
    draw,
    rate,
    stop_effect,
)

TRACK = "Q-graph-independences"
ARMS = ("oracle", "wrong")  # version 3's arms the analyst's graph is read on
SEED = v3.SEED  # version 3's panels
REPLICATES = 200
ALPHA = 0.05  # familywise, Holm over a graph's list
SIZE_LIMIT = 0.07
DEGREE = 2  # gcm_test's default, the nuisance class prescribe regresses the levers on
DRAWS = 9999  # p resolves to 1e-4, under Holm's least threshold over any list here
LAGS = 4  # the unrolled periods; the lists are the same at 6 (tests)
# the unrolled graph's slices the statements are over, read as t-1 and t: the slice t-1 has its
# next period in the graph, so every column has a node at both, those that only act a period on
# included, which have none at the unrolled graph's last slice
WINDOW = (2, 1)

Triple = tuple[str, str, int]  # (parent, child, lag)


@dataclass(frozen=True)
class Statement:
    """``first`` independent of ``second`` given ``given``, nodes named ``column[t]`` or
    ``column[t-1]``."""

    first: str
    second: str
    given: tuple[str, ...]

    def __str__(self) -> str:
        given = ", ".join(_shown(node) for node in self.given)
        text = f"{_shown(self.first)} _||_ {_shown(self.second)}"
        return text + (f" | {given}" if given else "")


def _shown(node: str) -> str:
    """A window node by the period it is read at: the slice ``WINDOW[1]`` is ``t``."""
    name, lag = node[:-1].split("[t-")
    return CausalGraph.lagged_name(name, int(lag) - WINDOW[1])


# ------------------------------------------------------------------------------------- the graphs


def declared(edges: Iterable[tuple[str, str]], states: Sequence[str] = STATES) -> list[Triple]:
    """A graph over the columns as ``prescribe`` reads it: an edge into a state moves the state's
    next value, every other edge acts within the period, and each state follows from its own."""
    triples = [(parent, child, 1 if child in states else 0) for parent, child in edges]
    return [*triples, *((state, state, 1) for state in states)]


def generator(world: World, cross: tuple[str, str] = ("wait", "supply")) -> list[Triple]:
    """The world's graph as :func:`causaldyn_bench.graph_errors.draw` makes it, read edge by edge.
    ``cross`` is the base's edge between the states, ``STEP``'s off-diagonal; the other way round,
    it is the base Track Q's graphs declare."""
    edges: list[Triple] = [
        ("supply", "supply", 1),
        ("wait", "wait", 1),
        (*cross, 1),
        ("incentive", "wait", 1),
        ("demand", "supply", 1),
    ]
    if DIRECT[0] - (0.0 if world.mediator is None else world.mediator.through):
        edges.append(("incentive", "supply", 1))  # the direct push, what the mediator leaves
    if world.chase:
        edges.append(("demand", "incentive", 0))
    if world.sticky:
        edges.append(("incentive", "incentive", 1))
    if (confounder := world.confounder) is not None:
        edges += [(confounder.column, "incentive", 0), (confounder.column, "supply", 1)]
        if confounder.persistence:
            edges.append((confounder.column, confounder.column, 1))
    if (mediator := world.mediator) is not None:
        edges += [
            ("incentive", mediator.column, 0),
            ("h", mediator.column, 0),
            (mediator.column, "supply", 1),
            ("h", "supply", 1),
        ]
    if (collider := world.collider) is not None:
        other = "demand" if collider.other == "demand" else "v"
        edges += [("incentive", collider.column, 0), (other, collider.column, 0)]
        if collider.other != "demand":
            edges.append((other, "supply", 1))
    return edges


def unroll(triples: Sequence[Triple], latent: Iterable[str] = (), lags: int = LAGS) -> CausalGraph:
    return CausalGraph.unrolled(triples, lags=lags, latent=latent)


def window(graph: CausalGraph) -> tuple[str, ...]:
    """The graph's observed nodes at the two periods the statements are over."""
    names = {CausalGraph.lagged_name(name, lag) for name in _columns(graph) for lag in WINDOW}
    return tuple(node for node in graph.observed if node in names)


def _columns(graph: CausalGraph) -> set[str]:
    return {node.split("[", 1)[0] for node in graph.observed}


def statements(graph: CausalGraph) -> list[Statement]:
    """The full list: each pair of window nodes no edge joins, given their parents in the window,
    where the graph d-separates them."""
    nodes = window(graph)
    inside = set(nodes)
    joined = {frozenset(edge) for edge in graph.edges}
    found = []
    for first, second in itertools.combinations(nodes, 2):
        if frozenset((first, second)) in joined:
            continue
        parents = (set(graph.parents(first)) | set(graph.parents(second))) & inside
        given = tuple(node for node in nodes if node in parents - {first, second})
        if graph.d_separated(first, second, given):
            found.append(Statement(*sorted((first, second)), tuple(sorted(given))))
    return found


def broken(graph: CausalGraph, statement: Statement) -> bool:
    """Whether ``graph`` d-connects the statement's pair given its set."""
    return not graph.d_separated(statement.first, statement.second, statement.given)


@dataclass(frozen=True)
class Lists:
    """One world's lists: the generator's (the null), Track Q's true graph's, the wrong graph's,
    and the wrong graph's statements the world breaks, attributed to its error or to the base;
    and Track Q's two graphs again with the base's edge between the states turned the way the
    generator has it."""

    null: list[Statement]
    oracle: list[Statement]
    wrong: list[Statement]
    attributed: list[Statement]
    base_only: list[Statement]
    oracle_fixed: list[Statement]
    wrong_fixed: list[Statement]


def fixed(edges: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Track Q's edges with the base's ``supply -> wait`` turned to the generator's
    ``wait -> supply``."""
    return [("wait", "supply") if edge == ("supply", "wait") else edge for edge in edges]


def lists(world: World, lags: int = LAGS) -> Lists:
    latent = (*(("h",) if world.mediator else ()), *(("v",) if _latent_collider(world) else ()))
    truth = unroll(generator(world), latent, lags)
    shared_base = unroll(generator(world, cross=("supply", "wait")), latent, lags)
    wrong = statements(unroll(declared(world.wrong_edges), lags=lags))
    broken_by_world = [s for s in wrong if broken(truth, s)]
    return Lists(
        null=statements(truth),
        oracle=statements(unroll(declared(world.true_edges), latent=world.true_latent, lags=lags)),
        wrong=wrong,
        attributed=[s for s in broken_by_world if broken(shared_base, s)],
        base_only=[s for s in broken_by_world if not broken(shared_base, s)],
        oracle_fixed=statements(
            unroll(declared(fixed(world.true_edges)), latent=world.true_latent, lags=lags)
        ),
        wrong_fixed=statements(unroll(declared(fixed(world.wrong_edges)), lags=lags)),
    )


def _latent_collider(world: World) -> bool:
    return world.collider is not None and world.collider.other != "demand"


# ------------------------------------------------------------------- brute force, the d-sep oracle


def brute_force_separated(
    edges: set[tuple[str, str]], first: str, second: str, given: set[str]
) -> bool:
    """d-separation by enumerating the skeleton's simple paths and blocking each by the rule:
    a conditioned non-collider, or a collider with no conditioned descendant, itself included.
    The oracle of the library's ``fuzz/fuzz_graph.py``, restated; it shares no code with
    :mod:`chc.graph`."""
    linked = edges | {(child, parent) for parent, child in edges}

    def descendants(node: str) -> set[str]:
        found, frontier = {node}, [node]
        while frontier:
            current = frontier.pop()
            for parent, child in edges:
                if parent == current and child not in found:
                    found.add(child)
                    frontier.append(child)
        return found

    def blocked(path: tuple[str, ...]) -> bool:
        for before, node, after in zip(path, path[1:], path[2:], strict=False):
            if (before, node) in edges and (after, node) in edges:
                if not descendants(node) & given:
                    return True
            elif node in given:
                return True
        return False

    def paths(path: tuple[str, ...]) -> Iterable[tuple[str, ...]]:
        if path[-1] == second:
            yield path
            return
        for a, b in linked:
            if a == path[-1] and b not in path:
                yield from paths((*path, b))

    return all(blocked(path) for path in paths((first,)))


@dataclass(frozen=True)
class OracleCheck:
    """``d_separated`` against :func:`brute_force_separated` on random graphs."""

    graphs: int
    queries: int
    disagreements: int


def oracle_check(graphs: int = 400, nodes: int = 7, seed: int = 0) -> OracleCheck:
    """Random DAGs over at most ``nodes`` nodes, each edge of a random order kept with a random
    probability, and per graph every pair against three random conditioning sets."""
    rng = np.random.default_rng(seed)
    queries = disagreements = 0
    for _ in range(graphs):
        names = [f"v{i}" for i in range(int(rng.integers(2, nodes + 1)))]
        order = list(rng.permutation(names))
        density = rng.uniform(0.15, 0.7)
        edges = {
            (order[i], order[j])
            for i, j in itertools.combinations(range(len(order)), 2)
            if rng.random() < density
        }
        if not edges:
            continue
        graph = CausalGraph.from_edges(sorted(edges))
        present = list(graph.nodes)
        for first, second in itertools.combinations(present, 2):
            rest = [n for n in present if n not in (first, second)]
            for _ in range(3):
                given = {n for n in rest if rng.random() < 0.4}
                queries += 1
                disagreements += graph.d_separated(first, second, given) != (
                    brute_force_separated(edges, first, second, given)
                )
    return OracleCheck(graphs, queries, disagreements)


# ------------------------------------------------------------------------------------ the tests


def _window_values(columns: dict[str, NDArray[np.float64]]) -> dict[str, NDArray[np.float64]]:
    """Every column at ``t-1`` and at ``t``, one row per unit and pair of adjacent periods."""
    values = {}
    for name, column in columns.items():
        if name in ("unit", "time"):
            continue
        by_period = column.reshape(PERIODS, -1)
        values[CausalGraph.lagged_name(name, WINDOW[0])] = by_period[:-1].ravel()
        values[CausalGraph.lagged_name(name, WINDOW[1])] = by_period[1:].ravel()
    return values


def p_value(
    values: dict[str, NDArray[np.float64]], clusters: NDArray[np.int64], statement: Statement
) -> float:
    given = np.column_stack([values[node] for node in statement.given]) if statement.given else None
    return gcm_test(
        values[statement.first],
        values[statement.second],
        given,
        clusters=clusters,
        degree=DEGREE,
        draws=DRAWS,
        seed=0,
    ).p_value


@dataclass(frozen=True)
class Verdict:
    """Holm over one list on one panel."""

    statements: int
    rejected: int  # statements Holm rejects at ALPHA familywise
    least_p: float | None

    @property
    def stopped(self) -> bool:
        return self.rejected > 0


def holm(p_values: Sequence[float]) -> Verdict:
    ordered = sorted(p_values)
    m = len(ordered)
    rejected = 0
    for k, p in enumerate(ordered):
        if p > ALPHA / (m - k):
            break
        rejected += 1
    return Verdict(m, rejected, ordered[0] if ordered else None)


LIST_NAMES = ("null", "oracle", "wrong", "attributed", "base_only", "oracle_fixed", "wrong_fixed")


@dataclass(frozen=True)
class ListResult:
    """One list on one panel: Holm's verdict and each statement's p-value, by its text."""

    verdict: Verdict
    p: dict[str, float]


Replicate = dict[str, ListResult]  # by list name


def replicate(job: tuple[str, int], seed: int = SEED) -> Replicate:
    """Every list of ``world`` on replicate ``index``'s fitted panel, as version 3 drew it: each
    list's verdict and its statements' p-values, by the statement's text."""
    name, index = job
    world = WORLDS[name]
    number = list(WORLDS).index(name)
    columns = draw(world, (seed, number, index, 0)).columns
    values = _window_values(columns)
    units = columns["unit"].reshape(PERIODS, -1)[1:].ravel().astype(np.int64)
    found = lists(world)
    cache: dict[Statement, float] = {}
    out: Replicate = {}
    for list_name in LIST_NAMES:
        chosen = getattr(found, list_name)
        for statement in chosen:
            if statement not in cache:
                cache[statement] = p_value(values, units, statement)
        out[list_name] = ListResult(
            holm([cache[s] for s in chosen]), {str(s): cache[s] for s in chosen}
        )
    return out


# ---------------------------------------------------------------------------------- the readings


def stopped_rate(results: Sequence[Replicate], list_name: str) -> Rate:
    """The share of panels on which Holm rejects any statement of ``list_name``."""
    return rate(sum(result[list_name].verdict.stopped for result in results), len(results))


def statement_rates(results: Sequence[Replicate], list_name: str) -> dict[str, float]:
    """Per statement, the share of panels on which Holm rejects it within the list."""
    counts: dict[str, int] = {}
    for result in results:
        p = result[list_name].p
        ordered = sorted(p.items(), key=lambda item: item[1])
        m = len(ordered)
        for k, (text, value) in enumerate(ordered):
            if value > ALPHA / (m - k):
                break
            counts[text] = counts.get(text, 0) + 1
        for text in p:
            counts.setdefault(text, 0)
    return {text: count / len(results) for text, count in sorted(counts.items())}


def stops(share: Rate) -> bool:
    """A world is stopped where its rejection rate is above the size limit beyond chance: the
    Clopper-Pearson interval's lower end is above ``SIZE_LIMIT``."""
    return share.interval is not None and share.interval[0] > SIZE_LIMIT


@dataclass(frozen=True)
class WorldReading:
    name: str
    error: str
    lists: dict[str, int]  # each list's length
    stopped: dict[str, Rate]  # each list's rejection rate over the panels
    attributed: dict[str, float]  # the attributed statements' rejection rates
    base_only: dict[str, float]
    # the null list's statements, each alone: the share of panels where its p is at most ALPHA,
    # which a calibrated test holds near ALPHA
    calibration: dict[str, float]
    gate: Stop | None  # the full list's test as version 3's stop, the analyst's graph's own list
    gate_fixed: Stop | None  # the same, the two graphs' base edge turned as the generator has it
    seconds: float


def _v3_runs(record: dict[str, Any], name: str, arm: str) -> list[dict[str, Any]]:
    """Version 3's replicates of one arm in one world, rebuilt from its record as version 2's
    claims read them. The regret is recorded as its excess over the bound in shares of the
    stakes, so the bound reads 0 and the stakes 1."""
    world = next(w for w in record["worlds"] if w["world"]["name"] == name)
    columns = world["replicates"][arm]
    runs = []
    for index in range(len(columns["evaluation"])):
        run = {key: values[index] for key, values in columns.items()}
        excess = run["excess"]
        run |= {
            "identified": run["evaluation"] != "no plan",
            "regret": excess,
            "regret_bound": None if excess is None else 0.0,
            "stakes": None if excess is None else 1.0,
        }
        runs.append(run)
    return runs


def gate_reading(
    record: dict[str, Any], name: str, flags: dict[str, list[bool]] | None = None
) -> Stop:
    """Version 3's stop table for one world with each arm's flag replaced by ``flags[arm]``, or
    version 3's own flag where ``flags`` is None, over the true and the wrong graph's replicates,
    or the wrong one's where they agree."""
    world = WORLDS[name]
    arms = (
        ("oracle", "wrong")
        if world.true_edges != world.wrong_edges and world.oracle
        else ("wrong",)
    )
    runs = []
    for arm in arms:
        for index, run in enumerate(_v3_runs(record, name, arm)):
            runs.append(run if flags is None else {**run, "fit_flag": flags[arm][index]})
    return stop_effect(runs, v2.claims)


def run_world(
    name: str,
    replicates: int,
    pool: Executor,
    record: dict[str, Any] | None,
    seed: int = SEED,
) -> tuple[WorldReading, list[Replicate]]:
    started = time.perf_counter()
    results = list(pool.map(partial(replicate, seed=seed), [(name, i) for i in range(replicates)]))
    found = lists(WORLDS[name])
    gates: list[Stop | None] = [None, None]
    if record is not None and seed == record["seed"] and replicates == record["replicates"]:
        for which, suffix in enumerate(("", "_fixed")):
            flags = {arm: [r[arm + suffix].verdict.stopped for r in results] for arm in ARMS}
            gates[which] = gate_reading(record, name, flags)
    reading = WorldReading(
        name=name,
        error=WORLDS[name].error,
        lists={list_name: len(getattr(found, list_name)) for list_name in LIST_NAMES},
        stopped={list_name: stopped_rate(results, list_name) for list_name in LIST_NAMES},
        attributed=statement_rates(results, "attributed"),
        base_only=statement_rates(results, "base_only"),
        calibration={
            text: float(np.mean([r["null"].p[text] <= ALPHA for r in results]))
            for text in results[0]["null"].p
        },
        gate=gates[0],
        gate_fixed=gates[1],
        seconds=time.perf_counter() - started,
    )
    return reading, results


@dataclass(frozen=True)
class Size:
    """The full list's rejection rate on the worlds' own graphs, pooled, with its binomial SE."""

    rejected: Rate
    se: float
    within: bool  # at most SIZE_LIMIT


def size(readings: Sequence[WorldReading]) -> Size:
    count = sum(r.stopped["null"].count for r in readings)
    n = sum(r.stopped["null"].n for r in readings)
    share = rate(count, n)
    p = share.share or 0.0
    return Size(share, math.sqrt(p * (1.0 - p) / n) if n else math.nan, p <= SIZE_LIMIT)


@dataclass(frozen=True)
class Verdicts:
    logger_check: tuple[str, ...]  # version 1's gate, from results/track_q.json
    dither_contrast: tuple[str, ...]  # version 3's, from results/track_q_v3.json
    attributed: tuple[str, ...]  # the worlds the attributed list stops
    full: tuple[str, ...]  # the worlds the wrong graph's full list stops
    beyond: tuple[str, ...]  # attributed, and neither earlier stop's
    # where the full list's rejection, read as version 3's stop, removes failures more often than
    # it refuses sound claims at 5% (one-sided Fisher), Track Q's criterion for the two above; with
    # Track Q's graphs, and with their base edge turned as the generator has it
    lowered: tuple[str, ...]
    lowered_fixed: tuple[str, ...]
    size: Size
    passed: bool  # the plan's reading: a world is stopped where the attributed list rejects
    # Track Q's reading: a world is stopped where the full list, read as the stop, beats a random
    # one, with either base edge
    passed_as_stop: bool


def verdicts(readings: Sequence[WorldReading], results_dir: Path) -> Verdicts:
    logger = tuple(json.loads((results_dir / "track_q.json").read_text())["gate"]["lowered_in"])
    dither = tuple(json.loads((results_dir / "track_q_v3.json").read_text())["gate"]["lowered_in"])
    errors = [
        r
        for r in readings
        if WORLDS[r.name].true_edges != WORLDS[r.name].wrong_edges or not WORLDS[r.name].oracle
    ]
    attributed = tuple(r.name for r in errors if stops(r.stopped["attributed"]))
    beyond = tuple(name for name in attributed if name not in (*logger, *dither))
    measured = size(readings)
    return Verdicts(
        logger_check=logger,
        dither_contrast=dither,
        attributed=attributed,
        full=tuple(r.name for r in errors if stops(r.stopped["wrong"])),
        beyond=beyond,
        lowered=_lowered(readings, "gate"),
        lowered_fixed=_lowered(readings, "gate_fixed"),
        size=measured,
        passed=bool(beyond) and measured.within,
        passed_as_stop=bool(
            (set(_lowered(readings, "gate")) | set(_lowered(readings, "gate_fixed")))
            - {*logger, *dither}
        )
        and measured.within,
    )


def _lowered(readings: Sequence[WorldReading], field: str) -> tuple[str, ...]:
    found = []
    for r in readings:
        stop: Stop | None = getattr(r, field)
        if stop is not None and stop.p_value is not None and stop.p_value <= 0.05:
            found.append(r.name)
    return tuple(found)


# ------------------------------------------------------------------------------------ the record


def _share(value: Rate) -> str:
    if value.share is None or value.interval is None:
        return "—"
    return f"{value.share:.3f} [{value.interval[0]:.3f}, {value.interval[1]:.3f}]"


def _p(stop: Stop | None) -> str:
    if stop is None:
        return "—"
    p = "—" if stop.p_value is None else f"{stop.p_value:.2g}"
    return f"{stop.failed}, {stop.removed} / {stop.sound}, {stop.refused_sound} / {p}"


def _failed(reading: WorldReading) -> str:
    """Version 3's failed replicates over the arms its stop table reads, as ``k/n``."""
    stop = reading.gate
    return "—" if stop is None else f"{stop.failed}/{stop.failed + stop.sound}"


def _markdown(
    readings: Sequence[WorldReading], found: Verdicts, check: OracleCheck, replicates: int
) -> str:
    measured = found.size
    calibration = [share for r in readings for share in r.calibration.values()]
    single = float(np.mean(calibration))
    by_name = {r.name: r for r in readings}
    lines = [
        "# Track Q — the independences the wrong graph asserts",
        "",
        f"{replicates} panels a world (`causaldyn_bench.graph_independence`), Track Q version 3's "
        f"fitted panels (seed {SEED}), on each the graphs' lists of conditional independences "
        f"among the columns at two adjacent periods, each statement one `gcm_test` (degree "
        f"{DEGREE}, the units as clusters, {DRAWS} sign changes), Holm over a list at {ALPHA:g} "
        "familywise. Rates are the share of panels on which Holm rejects any statement of the "
        "list, Clopper-Pearson 95%. By construction, the worlds are CHC's (R19): the track "
        "measures whether these tests see what these graph errors leave in a panel, not how "
        "common the errors are.",
        "",
        f"**The d-separation oracle.** `CausalGraph.d_separated` against brute force over the "
        f"skeleton's simple paths, on {check.graphs} random DAGs of 2 to 7 nodes: "
        f"{check.disagreements} disagreements in {check.queries} queries.",
        "",
        "## The gate",
        "",
        f"Kill if the attributed list stops no world beyond the logger check's and the dither "
        f"contrast's, or if the size passes {SIZE_LIMIT:g}. A world is stopped where its rate's "
        f"lower end is above {SIZE_LIMIT:g}.",
        "",
        f"* The logger check stops {', '.join(found.logger_check) or 'none'} "
        "(`results/track_q.json`, its gate); the dither contrast "
        f"{', '.join(found.dither_contrast) or 'none'} (`results/track_q_v3.json`).",
        f"* The attributed list stops {', '.join(found.attributed) or 'none'}; beyond both: "
        f"{', '.join(found.beyond) or 'none'}. The wrong graph's full list stops "
        f"{', '.join(found.full) or 'none'}.",
        f"* **The size**, the full list on each world's own graph, pooled over the nine worlds: "
        f"{_share(measured.rejected)} over {measured.rejected.n} panels, SE {measured.se:.4f}; "
        f"at most {SIZE_LIMIT:g}: {'yes' if measured.within else '**no**'}.",
        f"* **Each statement alone** on the null lists, the share of panels where its p is at "
        f"most {ALPHA:g}: {single:.4f} on average over {len(calibration)} statements and the "
        f"nine worlds, from {min(calibration):.3f} to {max(calibration):.3f}.",
        "",
        f"**Step 1, read as the plan states it (a world is stopped where the attributed list "
        f"rejects): {'pass' if found.passed else 'kill'}. Read as Track Q counts the earlier "
        f"stops (the stop beats a random one): {'pass' if found.passed_as_stop else 'kill'}.**",
        "",
        "**What the pass does not say.** The two earlier counts are of worlds where the stop "
        "removed the plans' failures more often than it refused sound claims (one-sided Fisher "
        "exact p at 0.05, version 3's stop table); the count above is of worlds where the test "
        "rejects. "
        + (
            "Version 3's plans in the worlds beyond fail on "
            + ", ".join(f"{r.name} {_failed(r)}" for r in readings if r.name in found.beyond)
            + " of the replicates with a claim (the true and the wrong graph's, as its stop "
            f"table counts them), the control none on {_failed(by_name['none'])}. "
            if found.beyond and "none" in by_name
            else ""
        )
        + "Read as Track Q's stop, the full list removes failures beyond chance in "
        f"{', '.join(found.lowered) or 'no world'} with Track Q's graphs, whose shared base "
        "edge runs against the generator's and fails on every panel, and in "
        f"{', '.join(found.lowered_fixed) or 'no world'} with that edge turned the "
        "generator's way (the table below).",
        "",
        "## By world",
        "",
        "Statements per list: attributed (the wrong graph's that the world breaks, less the "
        "base's), the base's alone, the wrong graph's full list, Track Q's true graph's, the "
        "world's own graph's. Rates are each list's on the same panels. The gate column is "
        "version 3's stop table (failed, removed / sound, refused / one-sided Fisher p) with the "
        "full list's rejection as the stop, the true graph's list on the true graph's plans and "
        "the wrong graph's on the wrong one's.",
        "",
        "| world | statements | attributed | base only | wrong, full | Track Q true, full | "
        "own graph (null) | full list as the stop |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in readings:
        counts = "/".join(
            str(r.lists[k]) for k in ("attributed", "base_only", "wrong", "oracle", "null")
        )
        lines.append(
            f"| {r.name} | {counts} | {_share(r.stopped['attributed'])} | "
            f"{_share(r.stopped['base_only'])} | {_share(r.stopped['wrong'])} | "
            f"{_share(r.stopped['oracle'])} | {_share(r.stopped['null'])} | {_p(r.gate)} |"
        )
    lines += [
        "",
        "## Read as Track Q's stop, the base edge turned",
        "",
        "Track Q's two graphs with `supply -> wait` turned to the generator's `wait -> supply`: "
        "each full list's rate, and version 3's stop table with its rejection as the stop.",
        "",
        "| world | Track Q true, turned | wrong, turned | full list as the stop |",
        "|---|---|---|---|",
    ]
    for r in readings:
        lines.append(
            f"| {r.name} | {_share(r.stopped['oracle_fixed'])} | "
            f"{_share(r.stopped['wrong_fixed'])} | {_p(r.gate_fixed)} |"
        )
    lines += ["", "## The attributed statements", ""]
    for r in readings:
        if not r.attributed:
            lines.append(
                f"* **{r.name}**: none; the wrong graph asserts nothing this world breaks "
                "beyond the base."
            )
            continue
        top = sorted(r.attributed.items(), key=lambda item: -item[1])
        shown = "; ".join(f"`{text}` {share:.3f}" for text, share in top[:4])
        more = f" (and {len(top) - 4} more)" if len(top) > 4 else ""
        lines.append(f"* **{r.name}**, {r.error}: {shown}{more}.")
    lines += [
        "",
        "Wall-clock per world is recorded in `track_q_independences.json` and quoted nowhere: it "
        "was not measured on a clean machine.",
    ]
    return "\n".join(lines) + "\n"


def _record(
    readings: Sequence[WorldReading],
    found: Verdicts,
    check: OracleCheck,
    replicates: int,
    results: dict[str, list[Replicate]],
) -> dict[str, Any]:
    return {
        "track": TRACK,
        "seed": SEED,
        "replicates": replicates,
        "rule": {
            "alpha": ALPHA,
            "size_limit": SIZE_LIMIT,
            "degree": DEGREE,
            "draws": DRAWS,
            "lags": LAGS,
            "clusters": "units",
        },
        "oracle_check": asdict(check),
        "verdicts": asdict(found),
        "wall_clock": "worlds[*].seconds; recorded, not quoted: not measured on a clean machine",
        "worlds": [
            {
                **asdict(r),
                "statements": {
                    name: [str(s) for s in getattr(lists(WORLDS[r.name]), name)]
                    for name in LIST_NAMES
                },
                "least_p": {
                    name: [res[name].verdict.least_p for res in results[r.name]]
                    for name in LIST_NAMES
                },
            }
            for r in readings
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", type=int, default=REPLICATES)
    parser.add_argument("--worlds", nargs="+", choices=list(WORLDS), default=list(WORLDS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    check = oracle_check()
    if check.disagreements:
        raise SystemExit(f"d_separated disagrees with brute force: {check}")
    record = json.loads((args.out / "track_q_v3.json").read_text())
    context = multiprocessing.get_context("spawn")
    readings, results = [], {}
    with ProcessPoolExecutor(args.workers, mp_context=context) as pool:
        for name in args.worlds:
            reading, world_results = run_world(name, args.replicates, pool, record)
            readings.append(reading)
            results[name] = world_results
            print(f"{name}: {reading.seconds:.0f} s", flush=True)
    found = verdicts(readings, args.out)
    text = _markdown(readings, found, check, args.replicates)
    (args.out / "track_q_independences.md").write_text(text)
    (args.out / "track_q_independences.json").write_text(
        json.dumps(_record(readings, found, check, args.replicates, results), separators=(",", ":"))
        + "\n"
    )
    print(text)


if __name__ == "__main__":
    main()
