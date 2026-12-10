"""Write the README's number-bearing blocks from the committed result files.

Each block sits between ``<!-- record:NAME -->`` and ``<!-- /record:NAME -->`` in ``README.md`` and
is written here from the files under ``results/``, never typed. ``uv run python
scripts/readme_record.py`` rewrites every block; ``--check`` writes nothing and exits 1, naming each
block that differs from what it would write, which ``tests/test_readme_numbers.py`` runs. A result
file changed, run this script; a number typed into a block fails the test.
"""

from __future__ import annotations

import argparse
import csv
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
MANIFEST = ROOT / "docs" / "results-manifest.csv"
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


def _chc(name: str) -> str:
    """The causal-hybrid-control version ``docs/results-manifest.csv`` records for ``name``."""
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        (row,) = (row for row in csv.DictReader(handle) if row["path"] == f"results/{name}")
    return row["chc"]


def _rows(track: str) -> dict[str, dict[str, Any]]:
    """``results/leaderboard.json``'s rows of ``track``, by method."""
    return {row["method"]: row for row in _load("leaderboard.json") if row["track"] == track}


def _mean(row: dict[str, Any], key: str | None = None) -> str:
    """A row's mean, or its ``key`` estimate's, with its interval where it has one."""
    if key is None:
        mean, interval = row["value"], row["interval"]
    else:
        mean, interval = row[key]["mean"], None
        if row[key]["lo"] is not None:
            interval = [row[key]["lo"], row[key]["hi"]]
    signed = _signed if key == "difference" else _num
    if interval is None:
        return f"`{signed(mean)}`"
    return f"`{signed(mean)} {_interval(*interval)}`"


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
    rows = _rows("A-onestep")
    n = len(rows["dlm"]["seeds"])
    held = sorted(rows, key=lambda m: rows[m]["value"])
    fit = sorted(rows, key=lambda m: rows[m]["in_sample"]["mean"])
    if not fit.index("tree-surrogate") < fit.index("dlm") or held.index(
        "tree-surrogate"
    ) < held.index("dlm"):
        raise ValueError(
            "the tree no longer leads the DLM in-sample and trails it held out: reword"
        )
    listed = ", ".join(
        f"{m} {_mean(rows[m])} (in-sample `{_num(rows[m]['in_sample']['mean'])}`)" for m in held
    )
    return _paragraph(
        "Track A is scored on 2000 fresh transitions per seed that no model was fitted to "
        "(`causaldyn_bench.tracks.track_a_onestep`); the in-sample score it replaced, which read "
        f"fit, is printed beside it for this release. Over the {n} frozen seeds, held-out RMSE, "
        f"lowest first: {listed}. In-sample the tree read second; held out it falls behind the "
        "DLM, which is the track's baseline. No winner was stated for it in advance."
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
        f"Over {n} seeds, CHC fitted at {precision} on causal-hybrid-control "
        f"{_chc('track_l.json')}, mean total regret (`just track-l`, "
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
    direct, spill = _rows("N-fold-direct"), _rows("N-fold-spillover")
    first = {
        min(direct, key=lambda m: direct[m]["value"]),
        min(spill, key=lambda m: spill[m]["value"]),
    }
    if len(first) != 1:
        raise ValueError("the two coefficients rank different arms first: reword 'on both'")
    (top,) = first
    designed = "designed folds (chc)"
    gap_d, gap_s = direct[designed]["difference"], spill[designed]["difference"]
    if not (gap_d["hi"] < 0.0 and gap_s["lo"] < 0.0 < gap_s["hi"]):
        raise ValueError(
            "designed against random units is no longer ahead on direct, tied on spillover"
        )
    n = len(direct[designed]["seeds"])
    return _paragraph(
        f"The leaderboard (`results/leaderboard.md`, 120 draws per seed at `g = 2`, {n} frozen "
        f"seeds) ranks `{top}` first on both coefficients, {_mean(direct[top])} direct and "
        f"{_mean(spill[top])} spillover, and puts the designed split at {_mean(direct[designed])} "
        f"and {_mean(spill[designed])} against random units' `1.0000`. Designed less random "
        f"units, seed by seed: {_mean(direct[designed], 'difference')} direct, ahead, and "
        f"{_mean(spill[designed], 'difference')} spillover, a tie."
    )


def adaptive_cv() -> str:
    rows = _rows("D-adaptive-cv")
    chc, before = rows["CHC-MPC"]["value"], rows["CHC-MPC"]["previous_oracle"]["mean"]
    return _paragraph(
        "On the board, a single instance because the task draws nothing, CHC-MPC's regret is "
        f"`{_num(chc)}`, myopic's `{_num(rows['myopic']['value'])}` and uniform's "
        f"`{_num(rows['uniform']['value'])}`, against the exact optimum: the cheapest plan of "
        "the mixed-integer programme that states the queue (`AdaptiveCVTask.exact_plan`), whose "
        "linear relaxation, early drops allowed, reaches the same cost, so early drops do not "
        "pay. The oracle it replaced was the same MPC run for three times the steps, and "
        f"CHC-MPC read `{_num(before)}` against it: the longer run found no better plan, and "
        f"the optimum lies `{_num(chc - before)}` below both."
    )


def snapshot() -> str:
    b, c, d = _rows("B-rollout"), _rows("C-effect"), _rows("D-control")
    cv = _board()["D-adaptive-cv"]
    stamp = c["naive"]["preregistration"]
    n = len(c["naive"]["seeds"])
    pricing = [d[m] for m in ("pricing/causal-CHC", "pricing/predictive-all")]
    return _paragraph(
        "The committed board, [`results/leaderboard.md`](results/leaderboard.md), runs every "
        f"seeded track at the {n} seeds frozen in `{stamp['path']}` (SHA-256 "
        f"`{stamp['sha256']}`, signed tag `{stamp['tag']}`, pushed before the first frozen seed "
        "ran), and prints each arm's mean with a 95% paired bootstrap interval over seeds and "
        "its paired difference from the track's baseline. Hybrid wins B-rollout, "
        f"{_mean(b['hybrid-CHC'])} against the tree's {_mean(b['tree-surrogate'])}, the "
        "strongest other arm, a paired difference of "
        f"{_mean(b['hybrid-CHC'], 'difference')}; causal wins C, {_mean(c['backdoor-CHC'])} "
        f"against naive's {_mean(c['naive'])}. On D's pricing task, scored in expectation "
        "against the optimum, the LQR policy's expected cost, causal-CHC and predictive-all "
        f"read {_mean(pricing[0])} and {_mean(pricing[1])}, and the one-step rule at the true "
        f"effect, the task's own oracle before, {_mean(d['pricing/true-effect-rule'])}; on one "
        "noise path against that rule, the oracle replaced, the two read "
        f"{_mean(pricing[0], 'previous_oracle')} and {_mean(pricing[1], 'previous_oracle')}. "
        f"Predictive-omitted blows up ({_mean(d['pricing/predictive-omitted'])}), and CHC-MPC "
        f"reads `{_num(cv['CHC-MPC'])}` on the adaptive-CV task, a single instance, against "
        f"the exact optimum (myopic loses, `{_num(cv['myopic'])}`)."
    )


def _task(method: str) -> str:
    return method.split("/", 1)[0] if "/" in method else ""


def rank_flips() -> str:
    """Every pair of arms of one track, one task, whose order at the seed-0 snapshot is not their
    order by the frozen seeds' mean (R18)."""
    tracks: dict[str, list[dict[str, Any]]] = {}
    for row in _load("leaderboard.json"):
        tracks.setdefault(row["track"], []).append(row)
    flips = []
    for track, rows in tracks.items():
        if any(row["seed0"] is None for row in rows):
            continue
        sign = 1.0 if rows[0]["lower_is_better"] else -1.0
        for i, a in enumerate(rows):
            for z in rows[i + 1 :]:
                if _task(a["method"]) != _task(z["method"]):
                    continue
                before = sign * (a["seed0"] - z["seed0"])
                now = sign * (a["value"] - z["value"])
                if before * now < 0.0:
                    ahead, behind = (a, z) if now < 0.0 else (z, a)
                    paired = next(
                        (
                            r
                            for r in (ahead, behind)
                            if r["baseline"] in (a["method"], z["method"])
                            and r["method"] != r["baseline"]
                        ),
                        None,
                    )
                    gap = (
                        ""
                        if paired is None
                        else (
                            f", {paired['method']} less {paired['baseline']} "
                            f"{_mean(paired, 'difference')}"
                        )
                    )
                    flips.append(
                        f"{track}, `{ahead['method']}` now ahead of `{behind['method']}` "
                        f"(seed 0 `{_num(ahead['seed0'])}` against `{_num(behind['seed0'])}`, "
                        f"mean `{_num(ahead['value'])}` against `{_num(behind['value'])}`{gap})"
                    )
    n = len(next(iter(tracks.values()))[0]["seeds"])
    return _paragraph(
        f"Between the seed-0 snapshot and the mean over the {n} frozen seeds the order of two "
        f"arms flips {len(flips)} times: " + "; ".join(flips) + ". Track A's seed 0 is "
        "in-sample, its mean held out. A pair equal to four decimals, or whose paired "
        "difference holds zero, is a tie, not an ordering."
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
    "rank-flips": rank_flips,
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
