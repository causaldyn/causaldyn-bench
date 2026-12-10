# Reproducing M3, M4 and M5

mixdyn's three confirmatory runs, M3, M4 and M5, were scored on this bench's scorecard. Their
records are assets of mixdyn's release
[v0.3.0](https://github.com/causaldyn/mixdyn/releases/tag/v0.3.0), under CC BY 4.0: each root's
`run.json` and `scores.jsonl`, every arm's record, every world's export, `MANIFEST.json` and
`SHA256SUMS`. This page is the kit for rerunning them. It has three levels. Each level reruns more
of a run than the one before it. A report names the highest level it reached.

| Level | What it reruns | What a match shows | Status |
|---|---|---|---|
| 1, the reading | mixdyn's claim reader over the stored scores | the published reading is the one the stored scores give | ready |
| 2, the scoring | every arm's regret, from the plan its record stores, on the world drawn again from its seed and solved again by the bench's oracle | the stored regrets are those of the stored plans | ready |
| 3, the fits | a sample of the arms' fits, in the image the `Containerfile` builds | the arms choose their plans again | pending |

Each level takes as given what the next one checks. Level 1 takes the stored regrets as given.
Level 2 takes the stored plans as given. Only Level 3 would run the tools again.

**A rerun by the project is not a reproduction.** The project runs this page itself to check that
the commands work, and every time and size below comes from such a run. ACM's
[Artifact Review and Badging](https://www.acm.org/publications/policies/artifact-review-and-badging-current)
policy calls a matching rerun *Results Reproduced* only where a person or team other than the
authors made it. No one independent of the project has rerun M3, M4 or M5 yet.

## Before you start

You need `git`, [`uv`](https://docs.astral.sh/uv/), `curl`, `zstd`, GNU `tar` and `sha256sum`.
uv fetches the Python each environment pins. Family 15 at Level 2 reads M5's worlds from a release
asset; M3's need R 4.6.1 ([Family 15](#family-15)).

Work in one directory. It holds three clones and a directory `records/` that holds only the
release's files. The bench reads the library from a sibling clone, at the version its `uv.lock`
pins:

```bash
git clone https://github.com/causaldyn/causaldyn-bench
git clone https://github.com/causaldyn/causal-hybrid-control
git clone https://github.com/causaldyn/mixdyn
version=$(sed -n '/^name = "causal-hybrid-control"$/{n;s/^version = "\(.*\)"$/\1/p}' causaldyn-bench/uv.lock)
git -C causal-hybrid-control checkout "v$version"
uv sync --frozen --project causaldyn-bench
mkdir records
```

**The records.** Each run has a scores archive, which is all Level 1 reads, and records archives,
which Level 2 reads as well. These commands fetch M5's, check them against `SHA256SUMS` and extract
them; the archives of M4 and M3 are named the same way (`MANIFEST.json` lists every archive and
what it holds). Check an archive before you extract it, and run no program from inside `records/`.

```bash
cd records
release=https://github.com/causaldyn/mixdyn/releases/download/v0.3.0
for name in SHA256SUMS MANIFEST.json mixdyn-m5-scores.tar.zst mixdyn-m5-records-part1.tar.zst; do
  curl --fail --location --output "$name" "$release/$name"
done
sha256sum -c --ignore-missing SHA256SUMS
for name in mixdyn-m5-*.tar.zst; do zstd -dc "$name" | tar -xf -; done
cd ..
```

| Run | Roots | Score lines | Scores archive, extracted | Records archives, extracted |
|---|---|---|---|---|
| M5 | 5 | 1 440 | 0.003 GB, 0.048 GB | 0.24 GB in 1 part, 0.62 GB |
| M4 | 32 | 15 384 | 0.028 GB, 0.55 GB | 2.36 GB in 2 parts, 6.69 GB |
| M3 | 43 | 11 220 | 0.029 GB, 0.50 GB | 4.66 GB in 9 parts, 24.0 GB |

**The machine class.** numpy runs other code for float64 `exp`, `log` and `tanh` where the CPU has
AVX-512, and a world drawn again from its seed moves in its last bits with it. The scorecard names
the class (`causaldyn_bench.scorecard.reproduce.machine_class`). It prints `x86-64 without AVX-512`
where numpy runs its baseline or AVX2 kernels, which return the same bits, and the names of the
kernels it runs otherwise:

```bash
uv run --frozen --project causaldyn-bench python -c \
  'from causaldyn_bench.scorecard.reproduce import machine_class; print(machine_class())'
```

The three runs were scored on AMD EPYC 7R13 processors, x86-64 without AVX-512, as the records'
`cost.cpu_model` says. A report gives its class.

## Level 1, the reading

`python -m scorecard.claim read --recorded <roots>`, mixdyn's claim reader, prints a run's claim,
its verdicts, Holm's losses and the recorded arms from the stored scores alone. A match is a printed
reading whose SHA-256 is the one below, byte for byte.

Run each reading at its run's commits: a later reader may print the same scores another way. The
runs' own mixdyn commits are not public; each public commit below holds the run's reader:

- **M5** ran mixdyn `b864f6d`. The public `e6aa18a` holds the same `src/` and `scorecard/` trees.
- **M4** ran mixdyn `cc83d2a`. The public `b71572e`, M4's pre-registration and its harness, differs
  from it in six files of the engine and of two arms (`scorecard/arms/anchored.py`,
  `scorecard/arms/margin.py`). The reader's modules, `scorecard/claim.py`, `scorecard/composite.py`
  and `scorecard/layout.py`, are the same.
- **M3** ran mixdyn `183ca75`. The public tag `v0.1.0` holds the same `src/` and `scorecard/` trees.

| Run | mixdyn | bench | SHA-256 of the reading |
|---|---|---|---|
| M5 | `e6aa18a930e40b50e055a11e16df4f02506ea0d4` | `bc52170ac9c4069d9f843c0d7c45584c6320bcc3` | `9257574cf8635b1864e5f73c0c1ca628414924ad35437610cf3317330aef4cff` |
| M4 | `b71572e9a769a4c60a1f4984fb4f63379bec80d6` | `5ddfe0cf05170be034b50e0ef2d6d38daf2f0aa0` | `6f12c5af2cc81dbf7b00980ececcf4574dde42fe8224df182a221ea23ed6e5bb` |
| M3 | `1d51b51e95f551411d44e4834668fd3bcf79748a` (`v0.1.0`) | `67f92b7478b0a1423538d77e62d8198923c52a85` | `9f61fea78de7c311d8d75127348045c616f594b5af6964e9db4e729480aa79bf` |

The digests are those of `MANIFEST.json`, `runs.<run>.evidence.reading_sha256`. The reader runs in
mixdyn's environment at the run's commit, with the bench at the run's commit on the import path.
`python -P` keeps the working directory, `records/`, off it. For M5:

```bash
git -C mixdyn worktree add --detach ../mixdyn-m5 e6aa18a930e40b50e055a11e16df4f02506ea0d4
git -C causaldyn-bench worktree add --detach ../bench-m5 bc52170ac9c4069d9f843c0d7c45584c6320bcc3
uv sync --frozen --project mixdyn-m5
cd records
JAX_PLATFORMS=cpu PYTHONPATH=../bench-m5/src:../mixdyn-m5 \
  uv run --frozen --no-sync --project ../mixdyn-m5 python -P -m scorecard.claim read --recorded \
  m5/f1 m5/f6 m5/f14 m5/f15 m5/f15-ts | sha256sum
cd ..
```

M4 and M3 take the same commands with their commits and these roots:

- **M4:** `m4/f0 m4/f0-ts m4/f1 m4/f1-ts m4/f2 m4/f2-ts m4/f3 m4/f3-ts m4/f4 m4/f4-ts m4/f5 m4/f5-ts
  m4/f6 m4/f6-ts m4/f7a m4/f7a-ts m4/f7b m4/f7b-ts m4/f12 m4/f12-ts m4/f13 m4/f13-ts m4/f14
  m4/f14-ts m4/f17 m4/f17-ts m4/f18 m4/f18-ts m4/f19 m4/f19-ts m4/f20 m4/f20-ts`
- **M3:** `m3/e0-f1 m3/e0-f14 m3/e0-f15 m3/e0-f4 m3/e0-f6 m3/et-f1 m3/et-f14 m3/et-f15 m3/et-f4
  m3/et-f6 m3/f0 m3/f0-ts m3/f10 m3/f12 m3/f12-robyn m3/f12-ts m3/f13 m3/f13-robyn m3/f13-ts m3/f17
  m3/f17-ts m3/f18 m3/f18-ts m3/f19 m3/f19-ts m3/f2 m3/f20 m3/f20-ts m3/f3 m3/f3-ts m3/f5 m3/f5-ts
  m3/f7a m3/f7a-ts m3/f7b m3/f7b-ts m3/f8 m3/f9 m3/f9-robyn`. M3's three side roots, `x-f0`,
  `xd-f0` and `xg-f8`, enter no reading.

**What a match means.** The reading published for the run is what its stored scores give. It says
nothing of how the scores were made.

**What a mismatch means.** Check first that the commits, the roots and their order are those
above, and that `SHA256SUMS` passed. After that, a different digest is a finding: the reader, its
environment or the machine class prints the stored scores differently. Report the difference
(`diff` of the two readings) with your machine class and versions.

## Level 2, the scoring

[`scripts/recompute_regrets.py`](../scripts/recompute_regrets.py) recomputes every regret of every
line of a root's `scores.jsonl`. It draws each world again from its seed, solves its best plan
again on the bench's oracle (`causaldyn_bench.scorecard.truth`), and scores the plan each arm's
record stores, under `weekly`, as the run scored it. The status quo and the equal split are scored
on the world alone. Each arm's regret, and its regret on the realised path where the line holds
one, must be the line's within 1e-9 a euro of the budget, the bench's tie between two regrets
(`causaldyn_bench.budget_regret.TIE`).

It runs no tool and fits nothing. It reads no response and no forecast of an arm. A record is
scored only where it echoes the digest of its stored export, and an export is read only where its
stored digest is that of what it holds. It writes nothing and compares no digest of a world it
draws, so the tie holds on every machine class.

The bench runs at its `main`, in the environment synced under [Before you start](#before-you-start):

```bash
cd causaldyn-bench
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 uv run --frozen python scripts/recompute_regrets.py \
  --worlds ../worlds ../records/m5/f1 ../records/m5/f6 ../records/m5/f14 ../records/m5/f15 \
  ../records/m5/f15-ts
cd ..
```

It prints its machine class and versions, then each root's and each family's count of lines and of
regrets compared, the largest gap within the tie, and every gap beyond it, at most twenty. Beside
each family it prints how far the best plan's worth moved, per euro of the budget, which it holds
to nothing: every regret carries that move. It exits 0 where every regret is within the tie, 1
where one is not, and 2 where none is beyond the tie but a line or an arm was not recomputed.

M4 and M3 take the same command with their roots, each root a directory under `../records/m4` or
`../records/m3`.

### Family 15

Family 15's worlds are siMMMulator's records, which the bench reads from files
(`causaldyn_bench.scorecard.simmmulator`). `--worlds` names their directory, one `<seed>.json` a
world. The bench reads a file only where its SHA-256 is the one it pins, and refuses it otherwise.

**M5's 240 worlds are a release asset.** They were added to v0.3.0 on 2026-12-10, after the
release, so `SHA256SUMS` does not list them; the digest below and the bench's pins check them.
siMMMulator is MIT-licensed; the archive is under CC BY 4.0, as the runs' records are. These
commands fetch it, check it and extract it into `worlds/`, beside `records/`:

```bash
release=https://github.com/causaldyn/mixdyn/releases/download/v0.3.0
name=mixdyn-m5-family15-worlds.tar.zst
curl --fail --location --output "$name" "$release/$name"
echo "171310e1211f25d24820fb2b7567ba519a49530e2cccdbba42f4f3cd1963c426  $name" | sha256sum -c
mkdir worlds && zstd -dc "$name" | tar -xf - -C worlds
```

**M3's worlds are not published.** `scripts/simmmulator_worlds.R` writes worlds into `worlds/`. It
runs in the R library that `scripts/simmmulator_worlds.lock.txt` describes, `RLIB` below. This
command writes M5's again:

```bash
R_LIBS=RLIB R_LIBS_USER=RLIB Rscript --vanilla causaldyn-bench/scripts/simmmulator_worlds.R \
  --seeds 1300000:1300240 --out worlds
```

Each file names the version of R that wrote it, and nothing else in it moved between R 4.6.1 and
4.6.2 (the lock). So only the R that wrote a block gives its pinned bytes: R 4.6.2 for M5's worlds
1300000 to 1300239, R 4.6.1 for M3's worlds 501000 to 501099. On the laptop below a world took 41
to 60 s on one core, and M5's 240 hold 116 MB.

Without the worlds, hand the script M5's other roots, `../records/m5/f1 ../records/m5/f6
../records/m5/f14`. Handed family 15's roots without `--worlds`, it counts their lines as not
recomputed and exits 2.

### What a match and a mismatch mean

**What a match means.** The stored regrets are those of the plans the arms' records store, on the
bench's oracle. With Level 1, the reading follows from those plans. It says nothing of whether the
arms would choose the plans again.

**What a mismatch means.** A regret beyond the tie is a finding: the plan stored for that arm does
not score what `scores.jsonl` says on that world. Report the world, the arm and the size of the
gap with your machine class and versions. Do not widen the tie. The tie is the same on every
machine class: a world drawn again moves the best plan's worth by at most 1.6e-12 of it across the
classes (`tests/test_scorecard_truth.py`), far inside 1e-9. A line the bench refuses, because an
export or a record fails its digest, is a gap too; first check the archive against `SHA256SUMS`.

`tests/test_recompute_regrets.py` holds the script to a committed run of two worlds: unchanged, it
gives its regrets again within the tie; with one stored plan moved by 1e-3 of the budget, the
script names that world and that arm, and exits 1.

**On a hosted runner.** [`.github/workflows/recompute-regrets.yml`](../.github/workflows/recompute-regrets.yml)
runs Level 2 on M5 on a GitHub-hosted runner, often an AVX-512 machine. It logs the runner's CPU
flags and machine class first. It runs only when dispatched by hand, never on a push. Its `worlds`
input is the URL of a `.tar.zst` of family 15's worlds; without it, family 15 is not run and the job
says so. For M5, give it the asset's URL,
`https://github.com/causaldyn/mixdyn/releases/download/v0.3.0/mixdyn-m5-family15-worlds.tar.zst`.

## Level 3, the fits

Pending. Level 3 refits a stratified sample of world-rungs per arm in the image the `Containerfile`
builds, and holds each to its record within the arm's stated Monte Carlo tolerance. It waits for
the record of the arms fitted on AVX2 machines, which the image would rerun. Until then a report
can reach Level 2 at most.

## Time and disk

Measured by the project on an 8-core laptop, AMD Ryzen 7 5800HS, x86-64 without AVX-512, on
2026-12-09, while other jobs ran on it. Read the times as orders of magnitude.

| Level | Run | Downloaded | On disk | Time | Peak memory |
|---|---|---|---|---|---|
| 1 | M5 | 0.003 GB | 0.05 GB of records and 0.84 GB of environment | 3–7 s | 0.43 GB |
| 1 | M4 | 0.028 GB | 0.55 GB of records and 0.84 GB of environment | 25 s | 1.7 GB |
| 1 | M3 | 0.029 GB | 0.50 GB of records and 0.84 GB of environment | 24 s | 1.6 GB |
| 2 | M5 | 0.24 GB | 0.67 GB of records, 0.12 GB of worlds and 0.84 GB of environment | 7 min; 2.4 min without family 15 | 1.2 GB |
| 2 | M4 | 2.39 GB | 7.2 GB of records and 0.84 GB of environment | 9 min | 1.2 GB |
| 2 | M3 | 4.68 GB | 24.5 GB of records and 0.84 GB of environment | 10 min | 1.2 GB |

Family 15's 240 worlds of M5 are a 0.05 GB download. Written again instead, they add about 3
CPU-hours: 43 s a world on average, 38 minutes for 210 of them on four cores.

## Level 2 on the committed runs

The project's own runs of Level 2, on the laptop above, at this page's commit of the bench, with
causal-hybrid-control 1.6.0, numpy 2.5.5, SciPy 1.18.1 and JAX 0.12.1. They check the kit; they
are not reproductions.

| Run | Lines | Regrets compared | Realised regrets compared | Beyond the tie | Largest gap, a euro | Not recomputed | Exit |
|---|---|---|---|---|---|---|---|
| M5 | 1 440 | 14 640 | 7 600 | 0 | 5.03e-11 | none | 0 |
| M4 | 15 384 | 174 352 | 5 916 | 0 | 1.54e-11 | none | 0 |
| M3 | 11 220 | 149 420 | 1 760 | 0 | 9.83e-11 | family 15's 200 lines; 60 `flighting` scores | 2 |

Family 15's 240 worlds of M5, written on the laptop under R 4.6.2, all had their pinned SHA-256;
they are the release asset `mixdyn-m5-family15-worlds.tar.zst`.
M3's 200 lines of family 15 were not recomputed: their worlds need R 4.6.1, which the laptop does
not have. M3's `flighting` arm is scored by mixdyn's harness, so its 60 scores were counted and
not compared.

The runs were scored before pull request #28 fixed the bench's oracle, which now reads the best
plan's shadow price as the KKT multiplier and solves in scale-free units. The fix moved the best
plan's worth by at most 9.8e-11 a euro on M3's to M5's worlds, the same for every arm. Level 2
sees it. On every family the largest gap is, to rounding, the best plan's own move: on family 6,
9.83e-11 a euro in M3, 5.03e-11 in M5 and 1.54e-11 in M4; on family 14, 3.72e-12 in M4, 1.38e-12
in M5 and 1.2e-12 in M3; on family 4, 2.09e-12 in M4; and below 1e-13 on every other family. The largest is ten
times inside the tie.

## Reporting

Report a rerun, matching or not, with the issue form
[*Reproduction report*](https://github.com/causaldyn/causaldyn-bench/issues/new?template=reproduction-report.yml).
It asks for the runs, the level reached, your machine class, the commits and versions, the
digests, Level 2's output and the differences found. A rerun that does not match is as welcome as
one that does: it is a finding about the bench.
