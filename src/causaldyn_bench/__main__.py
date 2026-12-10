"""CLI: ``python -m causaldyn_bench [SEED]`` runs every track once at ``SEED`` (default 0) and
prints the leaderboard. The committed snapshot is the frozen-seed board, written by
``python -m causaldyn_bench.leaderboard`` (``just leaderboard-seed``, ``leaderboard-once``,
``leaderboard-render``), not by this one run."""

from __future__ import annotations

import sys

from causaldyn_bench.leaderboard import format_leaderboard, run_all


def main() -> None:
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"causaldyn-bench leaderboard, one run at seed {seed}")
    print("=" * 44)
    print(format_leaderboard(run_all(seed)))


if __name__ == "__main__":
    main()
