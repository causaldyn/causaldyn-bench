# Results: the manifest, re-runs and the push gate

Every file under `results/` has a row in [`results-manifest.csv`](results-manifest.csv): what wrote
it, on which library, and whether it may be re-run. `tests/test_results_manifest.py` fails, naming
the file, where a tracked result file has no row, a row names no tracked file, or the README names a
path under `results/` that has no row. A result file is committed together with its row.

## The columns

- `path`: the file, from the repository root. The rows are sorted by it.
- `status`: `frozen`, `current` or `superseded`, below. `successor`: for a superseded file, the file
  that replaced it; empty otherwise.
- `command`: the `just` recipe that wrote the file, else the module or script, else `by hand`.
- `bench_commit`: the commit that wrote the numbers the file holds now. A re-scoring or a
  re-rendering moves it; an edit to the prose does not.
- `chc`: the causal-hybrid-control version the numbers were computed on; `none` where the library
  computed nothing.
- `precision`: JAX's dtype, `float32` or `float64`; `both` where the file compares runs at the
  two; `none` where nothing was computed.
- `machine`: the machine class, as `causaldyn_bench.scorecard.reproduce.machine_class` names it;
  `none` where nothing was computed.
- `note`: where a value comes from when not from the file itself, and what else a reader needs.

A value comes from evidence, in this order: the file's own record (`scored_under`, `x64`, the
digests' `under`), the message of the commit that wrote it, the README. A library commit counts as
the version its `pyproject.toml` names. Where none of them says, the value is `unknown`, never a
guess. `uv.lock` at the bench commit is no evidence: the library is an editable sibling checkout.

## Status

**`frozen`**: a pre-registered scored run, with its pre-registration and its pilot, and every run
against the live BOPTEST service. A frozen file is never re-run in place. A re-run is a new file
beside it, as Tracks H and Q have done, and the old row turns `superseded`. A post-hoc section may
be appended to a frozen report where the section says so; the row's note names its commit.

**`current`**: an exploratory table. It is re-run, in place, when one of three things happens:

1. a reduced-size run of the track moves beyond its stated tolerance on a new lock;
2. a fix to a library defect names a module the track imports;
3. the track's oracle or its scorer changes.

A new lock alone is no trigger. The leaderboard is `current`; the seeds it runs on,
`results/leaderboard_seeds.json`, are `frozen`.

**`superseded`**: an earlier version of a result, kept beside its successor and never re-run.

## Old beside new

A re-run does not erase the numbers it replaces. For one bench release they stay beside the new
ones: as a superseded file whose row names its successor, or as a column printed beside the new one
(the board's `seed0`). After that release the old file may go, and its row with it.

## Quoting

The README and the papers quote files that have a row, and no others. Where a quoted `current` row
was computed on an older library than `uv.lock` holds, the text prints the row's version beside the
numbers. `scripts/readme_record.py` reads that version from the manifest for the blocks it writes.

## The push gate

`just push ARGS` runs `just check`, the ladder CI runs, and `just record-tests`: the manifest's
test, the README's numbers and the board's pre-registration. Then it runs `git push ARGS`. Both read
the working tree, so it first refuses a tree with uncommitted changes. It is a recipe, not a hook:
nothing is set in git's config or on GitHub, and a plain `git push` goes around it. CI runs the
ladder on every pull request either way.
