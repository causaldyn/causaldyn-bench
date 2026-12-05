"""Write the README's number-bearing blocks from the committed result files.

Each block sits between ``<!-- record:NAME -->`` and ``<!-- /record:NAME -->`` in ``README.md`` and
is written here from the files under ``results/``, never typed. ``uv run python
scripts/readme_record.py`` rewrites every block; ``--check`` writes nothing and exits 1, naming each
block that differs from what it would write, which ``tests/test_readme_numbers.py`` runs. A result
file changed, run this script; a number typed into a block fails the test.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
RESULTS = ROOT / "results"
BLOCK = re.compile(
    r"<!-- record:(?P<name>[a-z0-9-]+) -->\n(?P<body>.*?)<!-- /record:(?P=name) -->", re.DOTALL
)
MINUS = chr(0x2212)
TIMES = chr(0xD7)
WIDTH = 100


def _load(name: str) -> Any:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _board() -> dict[str, dict[str, float]]:
    """``results/leaderboard.json`` as track -> method -> value."""
    board: dict[str, dict[str, float]] = {}
    for row in _load("leaderboard.json"):
        board.setdefault(row["track"], {})[row["method"]] = row["value"]
    return board


def _num(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}".replace("-", MINUS)


def _signed(value: float, digits: int = 4) -> str:
    return ("+" if value >= 0 else "") + _num(value, digits)


def _interval(lo: float, hi: float, digits: int = 4) -> str:
    return f"[{_num(lo, digits)}, {_num(hi, digits)}]"


def _wrap(text: str, first: str = "", rest: str = "") -> str:
    """``text`` filled to :data:`WIDTH`, never breaking inside a code span."""
    held = re.sub(r"`[^`]*`", lambda m: m[0].replace(" ", "\0"), text)
    filled = textwrap.fill(
        held,
        WIDTH,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )
    return filled.replace("\0", " ") + "\n"


def _paragraph(text: str) -> str:
    return _wrap(text)


def _ratio(value: float) -> str:
    """A ratio to two significant figures, as the summary reads it."""
    return f"{float(f'{value:.2g}'):g}"


def track_a() -> str:
    rows = sorted(_board()["A-onestep"].items(), key=lambda kv: kv[1])
    listed = ", ".join(f"{method} `{_num(value)}`" for method, value in rows)
    return _paragraph(
        "Track A is scored in-sample: every fitted model's one-step RMSE is read on the "
        "transitions it was fitted to (`causaldyn_bench.tracks.track_a_onestep`), so it reads "
        f"fit, not prediction on new states. On the committed snapshot, lowest first: {listed}. "
        "No winner is claimed for it."
    )


def track_l() -> str:
    record = _load("track_l.json")
    scms = record["scms"]
    n = len(record["seeds"])
    precision = "float64" if record["x64"] else "float32"
    stat, ind, nonstat = scms["stat"], scms["ind"], scms["nonstat"]

    def mean(scm: dict[str, Any], arm: str) -> float:
        return scm["total"][arm]["mean"]

    methods = ("DCBO", "CBO", "ABO", "BO")
    diff = stat["difference"]
    if not diff["lo"] < 0.0 < diff["hi"]:
        raise ValueError("the stat difference's interval no longer holds zero: reword 'ties'")
    for scm in (ind, nonstat):
        if not all(mean(scm, "CHC-prescribe") > mean(scm, m) for m in methods):
            raise ValueError("CHC no longer loses to every reference method: reword 'loses'")
    if not all(mean(scm, "ABO") < mean(scm, "DCBO") for scm in (stat, ind)):
        raise ValueError("ABO no longer beats DCBO on both stationary SCMs: reword it")

    def against(scm: dict[str, Any]) -> str:
        return f"`{_num(mean(scm, 'CHC-prescribe'))}` against `{_num(mean(scm, 'DCBO'))}`"

    return _paragraph(
        f"Over {n} seeds, CHC fitted at {precision}, mean total regret (`just track-l`, "
        f"`results/track_l.md`): on `stat` the CHC arm ties DCBO, {against(stat)}, paired "
        f"difference `{_signed(diff['mean'])} {_interval(diff['lo'], diff['hi'])}`, CHC lower on "
        f"{_seeds(stat, n)}, from the log alone, without one experiment; on `ind` "
        f"({against(ind)}) and `nonstat` ({against(nonstat)}) it loses to every reference method, "
        f"CHC lower on {_seeds(ind, n)} on `ind` and on {_seeds(nonstat, n)} on `nonstat`. "
        "Nor are the graph-blind baselines a formality: at ten explorative interventions a "
        f"step, ABO beats DCBO on both stationary SCMs (`{_num(mean(stat, 'ABO'))}` and "
        f"`{_num(mean(ind, 'ABO'))}`)."
    )


def track_l_failure() -> str:
    record = _load("track_l_failure.json")
    cells, committed = record["cells"], record["committed"]
    n = len(record["seeds"])
    lost = ("ind", "nonstat")
    for name in lost:
        if not committed[name]["difference"]["lo"] > 0.0:
            raise ValueError(f"CHC minus DCBO on {name} now holds zero: reword 'loses'")

    def cell(raw: dict[str, float]) -> str:
        return f"`{_signed(raw['mean'])} {_interval(raw['lo'], raw['hi'])}`"

    limits = {
        "objective": "the objective, a set point per step in DCGO's order,",
        "variables": "the variables, DCBO's own exploration set at each step,",
        "experiments": (
            "the experiments, as many interventional rows as DCBO queried "
            f"({record['experiment_rows']}),"
        ),
        "model class": "the model class, the SCM's own equations as known physics,",
    }
    listed = "; ".join(
        f"{text} {' and '.join(cell(cells[limit][name]['removed']) for name in lost)}"
        for limit, text in limits.items()
    )
    best = {
        name: max(limits, key=lambda limit: cells[limit][name]["removed"]["mean"]) for name in lost
    }
    largest = (
        f"The {best['ind']} removes the most on both."
        if best["ind"] == best["nonstat"]
        else f"The {best['ind']} removes the most on `ind`, the {best['nonstat']} on `nonstat`."
    )
    below = [
        f"with the {limit} lifted, CHC's mean regret falls below DCBO's on `{name}`, "
        f"{cell(cells[limit][name]['against_dcbo'])}, lower on {cells[limit][name]['lower']} of "
        f"{n} seeds"
        for limit in limits
        for name in lost
        if cells[limit][name]["against_dcbo"]["mean"] < 0.0
    ]
    return _paragraph(
        "CHC loses on `ind` and `nonstat` because `prescribe` cannot state those problems: it "
        "tracks a set point where DCBO minimises step by step, sets every lever at every step, "
        "runs no experiments, and fits one control-affine, time-invariant transition, where "
        "`ind`'s optimum is an interior bump and `nonstat` changes its equations mid-horizon. "
        "Lifted one at a time through chc's public API on the same logs (`just track-l-failure`, "
        "`results/track_l_failure.md`), against CHC minus DCBO of "
        f"{cell(committed['ind']['difference'])} on `ind` and "
        f"{cell(committed['nonstat']['difference'])} on `nonstat`, the regret each removes on "
        f"`ind` and on `nonstat` is: {listed}. {largest} "
        + (f"{'; '.join(below)[0].upper()}{'; '.join(below)[1:]}. " if below else "")
        + "Each is lifted with the other three in place, so the four do not add."
    )


def _seeds(scm: dict[str, Any], n: int) -> str:
    return f"{scm['lower']} of {n} seeds"


def track_n() -> str:
    board = _board()
    direct, spill = board["N-fold-direct"], board["N-fold-spillover"]
    first = {min(direct, key=direct.__getitem__), min(spill, key=spill.__getitem__)}
    if len(first) != 1:
        raise ValueError("the two coefficients rank different arms first: reword 'on both'")
    (top,) = first
    designed, units = "designed folds (chc)", "random units"
    return _paragraph(
        f"The leaderboard (`results/leaderboard.md`, 120 draws at `g = 2`, no interval) ranks "
        f"`{top}` first on both coefficients, `{_num(direct[top])}` direct and "
        f"`{_num(spill[top])}` spillover, and puts the designed split at "
        f"`{_num(direct[designed])}` and `{_num(spill[designed])}` against random units' "
        f"`{_num(direct[units])}`."
    )


def adaptive_cv() -> str:
    rows = _board()["D-adaptive-cv"]
    chc = rows["CHC-MPC"]
    found = "no better plan" if chc == 0.0 else f"a plan `{_num(chc)}` better"
    return _paragraph(
        f"On the snapshot CHC-MPC's regret is `{_num(chc)}`, myopic's `{_num(rows['myopic'])}` "
        f"and uniform's `{_num(rows['uniform'])}`. CHC-MPC's reading holds by construction: its "
        "oracle is the same MPC run for three times the steps (`causaldyn_bench.adaptive_cv`), so "
        f"it says the longer run found {found}, not that CHC-MPC matches an independent optimum."
    )


def snapshot() -> str:
    board = _board()
    b, c, d = board["B-rollout"], board["C-effect"], board["D-control"]
    cv = board["D-adaptive-cv"]
    beat = [m for m in ("pricing/causal-CHC", "pricing/predictive-all") if d[m] < 0.0]
    if len(beat) != 2:
        raise ValueError("the two pricing arms no longer both beat the reference: reword it")
    margin = -max(d[m] for m in beat)
    return _paragraph(
        "A committed snapshot lives in [`results/leaderboard.md`](results/leaderboard.md), one run "
        "of `run_all` at its seed 0, with no interval on any row: hybrid wins B-rollout "
        f"~{_ratio(b['tree-surrogate'] / b['hybrid-CHC'])}{TIMES} over the tree and "
        f"~{_ratio(b['dlm'] / b['hybrid-CHC'])}{TIMES} over the DLM; causal wins C "
        f"~{_ratio(c['naive'] / c['backdoor-CHC'])}{TIMES} over naive; on D's pricing task "
        "causal-CHC and predictive-all both beat the oracle, a heuristic reference, by "
        f"`{_num(margin)}`, "
        f"while predictive-omitted blows up (`{_num(d['pricing/predictive-omitted'])}`); and "
        f"CHC-MPC's `{_num(cv['CHC-MPC'])}` on the adaptive-CV task holds by construction, its "
        f"oracle being the same MPC run for three times the steps (myopic loses, "
        f"`{_num(cv['myopic'])}`)."
    )


def _stands(verdict: dict[str, Any]) -> str:
    return "the verdict stands" if verdict["stands"] else "the verdict does not stand"


def boptest_verdicts() -> str:
    capped = _load("boptest_capped/results.json")
    prescribe = _load("boptest_prescribe/results.json")
    rerun = _load("boptest_rerun/results.json")
    v, power = capped["verdict"], capped["power"]
    items = [
        "**The capped block against the taper** (`causaldyn_bench.boptest_capped`, "
        f"`results/boptest_capped/results.md`): **{v['decision']}**, and {_stands(v)}. "
        f"`D = R_taper {MINUS} R_block` reads `{_signed(v['gap_mean'])}` K² "
        f"{_interval(v['gap_low'], v['gap_high'])} over {v['pairs']} pairs, the taper winning "
        f"{v['taper_wins']}. The design had power `{_num(power['power_at_design'], 3)}` at its "
        f"{v['pairs']} pairs; 80% needed {math.ceil(power['pairs_for_80'])}.",
    ]
    for name, title, record, solves in (
        ("boptest_prescribe", "`prescribe` on BOPTEST", prescribe, "solves"),
        (
            "boptest_rerun",
            "The rerun, with the band, the weather and the schedule stated",
            rerun,
            "calls from inside the band",
        ),
    ):
        v = record["verdict"]
        if v["v1_comfort_matched"] or v["v2_optimiser_clean"]:
            raise ValueError(f"{name}: a validity check passes now: reword 'Both ... fail'")
        items.append(
            f"**{title}** (`causaldyn_bench.{name}`, `results/{name}/results.md`): "
            f"**{v['decision']}**, and {_stands(v)}. `E_naive / E_adjusted {MINUS} 1` reads "
            f"`{_signed(v['excess_mean'])}` {_interval(v['excess_low'], v['excess_high'])} over "
            f"{v['matched']} of {v['replicates']} replicates, the adjusted arm cheaper in "
            f"{v['adjusted_cheaper']}. Both validity checks fail: a front misses the baseline's "
            "comfort in some replicate, and up to "
            f"`{_num(v['worst_budget_share'], 3)}` of an episode's {solves} stopped at the "
            f"iteration budget, against {record['design']['max_budget_share']:g} allowed."
        )
    return "".join(_wrap(item, "- ", "  ") for item in items)


RENDERERS: dict[str, Callable[[], str]] = {
    "track-l": track_l,
    "track-l-failure": track_l_failure,
    "track-n": track_n,
    "adaptive-cv": adaptive_cv,
    "track-a": track_a,
    "snapshot": snapshot,
    "boptest-verdicts": boptest_verdicts,
}


def blocks(text: str) -> dict[str, str]:
    """Each generated block of ``text``, by its name."""
    return {m["name"]: m["body"] for m in BLOCK.finditer(text)}


def render() -> dict[str, str]:
    """Each block, as this script writes it from the committed result files."""
    return {name: write() for name, write in RENDERERS.items()}


def rewrite(text: str, written: dict[str, str]) -> str:
    def replace(m: re.Match[str]) -> str:
        name = m["name"]
        return f"<!-- record:{name} -->\n{written[name]}<!-- /record:{name} -->"

    return BLOCK.sub(replace, text)


def differing(text: str) -> list[str]:
    """The blocks of ``text`` that differ from what this script writes, or that it lacks."""
    held, written = blocks(text), render()
    return sorted(
        name for name in held.keys() | written.keys() if held.get(name) != written.get(name)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--check", action="store_true", help="write nothing; exit 1 on a difference"
    )
    args = parser.parse_args(argv)
    text = README.read_text(encoding="utf-8")
    off = differing(text)
    if args.check:
        for name in off:
            print(f"README.md block {name!r} differs from the committed results", file=sys.stderr)
        return 1 if off else 0
    missing = sorted(set(RENDERERS) - set(blocks(text)))
    if missing:
        print(f"README.md holds no block for {', '.join(missing)}", file=sys.stderr)
        return 1
    README.write_text(rewrite(text, render()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
