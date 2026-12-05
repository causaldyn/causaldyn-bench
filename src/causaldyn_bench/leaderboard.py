"""Run all tracks and render a per-track leaderboard (each track sorted on its own axis), each
track headed by the pre-registration its numbers were read under, or by the statement that there
was none, and by the label of the oracle it is scored against (:mod:`causaldyn_bench.oracles`)."""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from causaldyn_bench.adaptive_cv import track_adaptive_cv
from causaldyn_bench.allocation import track_allocation
from causaldyn_bench.dcbo_track import leaderboard_notes as dcbo_notes
from causaldyn_bench.dcbo_track import track_dcbo
from causaldyn_bench.delay_identification import track_delay_identification
from causaldyn_bench.dynamic_effect import track_dynamic_effect
from causaldyn_bench.fold_design import track_fold_design
from causaldyn_bench.interference import track_interference
from causaldyn_bench.marketplace import TRACK as MARKETPLACE_TRACK
from causaldyn_bench.marketplace import leaderboard_note as marketplace_note
from causaldyn_bench.marketplace import track_marketplace
from causaldyn_bench.oracles import check_regret, oracle_line, oracle_of
from causaldyn_bench.scorecard.preregistration import Stamp, digest
from causaldyn_bench.sensitivity import track_sensitivity
from causaldyn_bench.shooting import track_planner
from causaldyn_bench.structure import track_structure
from causaldyn_bench.tracks import (
    TrackResult,
    fit_dynamics_models,
    track_a_onestep,
    track_b_rollout,
    track_c_effect,
    track_d_control,
    track_e_systems,
)

Backend = Literal["pandas", "polars"]

EXPLORATORY = "not pre-registered (exploratory)"


@dataclass(frozen=True)
class Preregistration:
    """The file that fixed a track's design, sample and reading before its first scored seed was
    drawn, by its path from the repository's root; the commit that froze it; and the signed tag
    whose message is the file's line as ``sha256sum`` prints it, where one was pushed."""

    path: str
    commit: str
    tag: str | None = None

    def stamp(self) -> Stamp:
        """The file's stamp as it stands now, so a page written after the file changed shows the
        new hash.

        Raises:
            FileNotFoundError: the file is not at its path.
        """
        return Stamp(self.path, digest(self.path))


# No track on the leaderboard was pre-registered, so every one reads as exploratory: the studies
# that were pre-registered write reports of their own, outside the leaderboard.
PREREGISTRATIONS: dict[str, Preregistration] = {}


def preregistration(track: str) -> dict[str, str | None] | None:
    """The pre-registration ``track``'s numbers were read under, as the JSON snapshot holds it, at
    the file's SHA-256 now; None for a track that was not pre-registered."""
    entry = PREREGISTRATIONS.get(track)
    if entry is None:
        return None
    return {**entry.stamp().as_json(), "commit": entry.commit, "tag": entry.tag}


def preregistration_line(track: str) -> str:
    """The line the markdown snapshot prints under ``track``'s heading: the scored reports' stamp
    line, the commit and the tag, or :data:`EXPLORATORY`."""
    entry = PREREGISTRATIONS.get(track)
    if entry is None:
        return EXPLORATORY
    tag = f"signed tag {entry.tag}" if entry.tag else "no signed tag"
    return f"{entry.stamp().line}, frozen in {entry.commit}, {tag}"


def run_all(seed: int = 0, steps: int = 1500) -> list[TrackResult]:
    """Run every track once; dynamics models (A/B/E) are fit a single time and shared."""
    models = fit_dynamics_models(seed, steps)
    return [
        *track_a_onestep(models),
        *track_b_rollout(models),
        *track_c_effect(seed),
        *track_d_control(),
        *track_planner(models),
        *track_adaptive_cv(),
        *track_interference(),
        *track_marketplace(seed),
        *track_sensitivity(seed),
        *track_structure(seed),
        *track_dynamic_effect(seed),
        *track_delay_identification(seed),
        *track_fold_design(),
        *track_allocation(seed),
        *track_dcbo(),
        *track_e_systems(models),
    ]


def _rows(results: list[TrackResult]) -> list[dict[str, Any]]:
    """One flat record per result: the tidy shape both frame backends take, and the JSON snapshot
    with its track's pre-registration beside it (:func:`_snapshot`)."""
    return [
        {
            "track": r.track,
            "method": r.method,
            "metric": r.metric,
            "value": r.value,
            "lower_is_better": r.lower_is_better,
        }
        for r in results
    ]


def _snapshot(results: list[TrackResult]) -> list[dict[str, Any]]:
    """The JSON snapshot's records: :func:`_rows`, each with its track's :func:`preregistration`
    and the class of the oracle its row is scored against
    (:func:`~causaldyn_bench.oracles.oracle_of`)."""
    fields = {track: preregistration(track) for track in dict.fromkeys(r.track for r in results)}
    return [
        {
            **row,
            "preregistration": fields[row["track"]],
            "oracle": oracle_of(row["track"], row["method"]),
        }
        for row in _rows(results)
    ]


def _by_track(results: list[TrackResult]) -> list[tuple[str, list[TrackResult]]]:
    """Tracks in first-appearance order, each sorted on the direction its own metric is read in.

    Plain Python rather than a group-by, because the renderers below are the only consumers and a
    frame here would have to commit to one of the two libraries this module supports: polars'
    ``unique`` does not preserve order, so the two would not even agree on how tracks are laid out.
    """
    grouped: dict[str, list[TrackResult]] = {}
    for r in results:
        grouped.setdefault(r.track, []).append(r)
    return [
        (track, sorted(rows, key=lambda r: r.value, reverse=not rows[0].lower_is_better))
        for track, rows in grouped.items()
    ]


def to_frame(results: list[TrackResult], backend: Backend = "pandas") -> Any:
    """Tidy frame of results (one row per method/track), built with ``backend``.

    The import is lazy and by name because both libraries construct the same way from records:
    rendering a leaderboard needs neither installed, and asking for polars does not impose it on
    callers who only wanted markdown.
    """
    if backend not in ("pandas", "polars"):
        msg = f"backend must be 'pandas' or 'polars', got {backend!r}"
        raise ValueError(msg)
    try:
        frames = importlib.import_module(backend)
    except ImportError as exc:
        msg = f"to_frame(backend={backend!r}) needs the {backend} package installed"
        raise ImportError(msg) from exc
    return frames.DataFrame(_rows(results))


def format_leaderboard(results: list[TrackResult]) -> str:
    """Human-readable leaderboard, grouped by track and sorted on each track's own metric."""
    lines: list[str] = []
    for track, rows in _by_track(results):
        direction = "lower" if rows[0].lower_is_better else "higher"
        lines.append(f"\n[{track}]  (metric: {rows[0].metric}, {direction} is better)")
        for i, r in enumerate(rows):
            mark = "  <-- best" if i == 0 else ""
            lines.append(f"  {r.method:<28}{r.value:>12.4f}{mark}")
    return "\n".join(lines)


def to_markdown(results: list[TrackResult], notes: dict[str, str] | None = None) -> str:
    """Render the leaderboard as grouped markdown tables (a committable results snapshot), each
    headed by its track's :func:`preregistration_line` and its
    :func:`~causaldyn_bench.oracles.oracle_line`, and followed by its track's paragraph in
    ``notes``, if it has one.

    Raises:
        ValueError: a track has no oracle label, or a regret is negative against an oracle that is
            not a reference (:func:`~causaldyn_bench.oracles.check_regret`).
    """
    notes = notes or {}
    for r in results:
        check_regret(r.track, r.method, r.metric, r.value)
    lines = ["# causaldyn-bench leaderboard", ""]
    for track, rows in _by_track(results):
        direction = "lower" if rows[0].lower_is_better else "higher"
        lines += [f"## {track}  (metric: {rows[0].metric}, {direction} is better)", ""]
        lines += [preregistration_line(track), ""]
        lines += [oracle_line(track), ""]
        lines += ["| rank | method | value |", "|---|---|---|"]
        for i, r in enumerate(rows):
            best = " **(best)**" if i == 0 else ""
            lines.append(f"| {i + 1} | {r.method}{best} | {r.value:.4f} |")
        lines.append("")
        if track in notes:
            lines += [notes[track], ""]
    return "\n".join(lines) + "\n"


def track_notes(out_dir: str = "results") -> dict[str, str]:
    """The paragraphs the snapshot prints under a track's table, read off the track's own
    committed runs: Track H's places its one market among the runs' markets, and Track L's name
    the precision CHC's row was fitted at beside its report's."""
    notes = dcbo_notes(Path(out_dir))
    note = marketplace_note(Path(out_dir))
    return notes if note is None else {MARKETPLACE_TRACK: note, **notes}


def save_results(results: list[TrackResult], out_dir: str = "results") -> Path:
    """Write leaderboard.md and leaderboard.json to ``out_dir`` (the committable snapshot)."""
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    (out / "leaderboard.md").write_text(to_markdown(results, track_notes(out_dir)))
    (out / "leaderboard.json").write_text(json.dumps(_snapshot(results), indent=2) + "\n")
    return out
