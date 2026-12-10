# Verification loop and paper-table generation for causaldyn-bench. `just check` runs exactly what
# ci.yml runs, in the same order, so a green check here is a green CI; `just paper-2` regenerates
# every table in paper P2 from one command, which is what makes those tables auditable rather than
# transcribed. `just types` checks the local `.venv`'s interpreter, with the `notebooks` group
# synced; ci.yml runs it on every supported one, because uv.lock resolves a newer numpy from 3.12.

# Every recipe runs on the CPU, the device the committed results came from: a GPU reproduces them
# to rounding, not bit for bit. `JAX_PLATFORMS=cuda just track-q` asks for the GPU; `test` alone
# takes whatever this machine has.
export JAX_PLATFORMS := env("JAX_PLATFORMS", "cpu")

# JAX's build for this machine's accelerator, as the extra that installs it: CUDA 13 where the
# NVIDIA driver is 580 or newer and the GPU of compute capability 7.5 or newer, CUDA 12 from driver
# 525, none otherwise. `sync` and `test` install it into `.venv`; CI never does. Override with
# `just accelerator=cuda12 test`, or `just accelerator= test` for none.
accelerator := `timeout 10 nvidia-smi --query-gpu=driver_version,compute_cap --format=csv,noheader 2>/dev/null | awk -F', ' 'NR == 1 { if ($1 + 0 >= 580 && $2 + 0 >= 7.5) print "cuda13"; else if ($1 + 0 >= 525) print "cuda12" }'`
extra := if accelerator == "" { "" } else { "--extra " + accelerator }

default:
    @just --list

# The Python ladder, cheapest first. Stops at the first failure.
check: fmt lint types test-cpu

# `.venv` exactly as the lock has it, with the extras the tracks need, the `notebooks` group `types`
# reads and this machine's accelerator build. A plain `uv sync` removes the build again; `uv run`
# leaves it in place.
sync:
    uv sync --extra trees --extra gym --group notebooks {{extra}}

fmt:
    uv run ruff format --check .

lint:
    uv run ruff check .

types:
    uv run ty check

# addopts already carries -q; a second one suppresses the summary line entirely. `test` runs on the
# device the accelerator build gives jax -- the GPU, where there is one -- and `test-cpu` on the CPU
# CI runs on, whatever is installed.
test:
    env -u JAX_PLATFORMS uv run {{extra}} pytest

test-cpu:
    uv run pytest

fix:
    uv run ruff check --fix .
    uv run ruff format .

# The record's tests, a part of `test-cpu` quick enough to run while editing results/, the README
# or docs/results-manifest.csv: every tracked result file has a row in the manifest, the README's
# numbers are the committed results', and the board states the pre-registration it was read under.
record-tests:
    uv run pytest tests/test_results_manifest.py tests/test_readme_numbers.py \
        tests/test_leaderboard_preregistration.py

# The push gate (docs/results-policy.md): the ladder and the record's tests, then `git push` with
# the arguments given. Both read the working tree, so uncommitted changes are refused first.
push *args: _committed check record-tests
    git push {{args}}

_committed:
    @git diff --quiet HEAD -- || { echo "commit or stash the changes first" >&2; exit 1; }

# ── Paper tables ──────────────────────────────────────────────────────────────

# Hours, not minutes -- 16 DML sweeps to G = 1280; under ~700 seeds the ladder does not resolve.
paper-1 seeds="960":
    uv run python -u -m causaldyn_bench.paper_one \
        --n-seeds {{seeds}} \
        --out results/paper1

# The same pipeline small enough to watch. Plumbing check only: 30 seeds resolve no ladder.
paper-1-smoke:
    uv run python -u -m causaldyn_bench.paper_one \
        --delta-windows 0.2 0.002 --g-windows 10 20 --g-points 4 --n-seeds 30 \
        --seeds 0 1 2 --n-samples 100 \
        --out results/paper1-smoke

# Most of a night -- 120 draws x 5 arms x 4 cluster counts x 3 topologies, then the q = 3
# quadrature to 531 441 points, where the nodes = 9 cells alone are hours. Run it detached.
paper-2 draws="120" boot="10000":
    uv run python -u -m causaldyn_bench.paper_two \
        --draws {{draws}} --boot {{boot}} --clusters 2 4 8 20 --nodes 4 5 6 7 8 9 \
        --out results/paper2

# The arm ordering again at 64-bit precision. Not a rounding check: the panel sampler's seed spends
# different bits at the wider dtype, so this is an independent panel stream. Only its g = 2 arm
# table is quoted, hence one cluster count and the cheapest quadrature grid.
paper-2-x64 draws="120" boot="10000":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.paper_two \
        --draws {{draws}} --boot {{boot}} --clusters 2 --nodes 4 \
        --out results/paper2-x64

# The same pipeline small enough to watch. Plumbing check only: 12 draws quote nothing. Two
# quadrature grids, so the refinement-residual column is exercised too.
paper-2-smoke:
    uv run python -u -m causaldyn_bench.paper_two \
        --draws 12 --boot 500 --clusters 2 --nodes 3 4 \
        --out results/paper2-smoke

# Minutes, not hours -- everything but Table 5 is closed form, and Table 5 is five seeds. Table 4
# reads its T = 1e8 rungs off the library, which holds about 7 GB while it builds each one.
paper-3 seeds="11 12 13 14 15":
    uv run python -u -m causaldyn_bench.paper_three \
        --seeds {{seeds}} \
        --out results/paper3

# The same pipeline at one seed and a short ladder. Plumbing check only.
paper-3-smoke:
    uv run python -u -m causaldyn_bench.paper_three \
        --horizons 1000 10000 --mass-horizons 10000 100000 --seeds 11 \
        --out results/paper3-smoke

# The capped block on the live emulator: hours on the service's single worker, resumable from its
# journal. Needs the BOPTEST stack up. SIGINT rather than TERM, so an interrupted episode still
# stops its test.
paper-3-live url="http://127.0.0.1:8000":
    JAX_ENABLE_X64=1 timeout -s INT 18000 uv run python -u -m causaldyn_bench.boptest_capped \
        --url {{url}} --out results/boptest_capped

# The capped block's post-hoc questions, NOT pre-registered: reads the scored run's results.json,
# then reruns fixed-estimate and frozen-learning probe episodes in all seven windows on the
# service's single worker. Needs the stack up.
paper-3-live-posthoc url="http://127.0.0.1:8000":
    JAX_ENABLE_X64=1 timeout -s INT 7200 uv run python -u \
        -m causaldyn_bench.boptest_capped_posthoc --url {{url}}

# The heat pump through chc.prescribe: hours on the service's single worker, resumable from
# its journal. Needs the BOPTEST stack up. SIGINT rather than TERM, so an interrupted episode still
# stops its test.
boptest-prescribe-live url="http://127.0.0.1:8000":
    JAX_ENABLE_X64=1 timeout -s INT 14400 uv run python -u -m causaldyn_bench.boptest_prescribe \
        --url {{url}} --out results/boptest_prescribe

# The heat pump through chc.prescribe again, with the band, the weather and the schedule stated:
# hours. The design's six replicates are dealt to `workers` processes, one BOPTEST worker each
# (scale the service to match), each resumable from its own journal; the last step collects them.
# The library runs from an archive of its HEAD, so edits to the checkout cannot reach the run, and
# that commit is recorded.
boptest-rerun-live url="http://127.0.0.1:8000" workers="3":
    #!/usr/bin/env bash
    set -euo pipefail
    lib=../causal-hybrid-control
    commit=$(git -C "$lib" rev-parse --short=12 HEAD)
    snapshot=$(mktemp -d)
    trap 'rm -rf "$snapshot"' EXIT
    git -C "$lib" archive "$commit" src | tar -x -C "$snapshot"
    export PYTHONPATH="$snapshot/src" JAX_ENABLE_X64=1
    pids=()
    for w in $(seq 0 $(({{workers}} - 1))); do
        timeout -s INT 43200 uv run python -u -m causaldyn_bench.boptest_rerun --url {{url}} \
            --replicates $(seq "$w" {{workers}} 5) &
        pids+=($!)
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    uv run python -u -m causaldyn_bench.boptest_rerun --url {{url}} --chc-commit "$commit"

# Hours, not minutes -- 8 horizons x (1 + 5 seeds x 3 widths x 2 optimisers) solves. Run it detached.
paper-4:
    uv run python -u -m causaldyn_bench.paper_four --out results/paper4

# Two horizons, one seed, one width. Plumbing check only: two points rank nothing.
paper-4-smoke:
    uv run python -u -m causaldyn_bench.paper_four \
        --horizons 0.30 0.76 --seeds 0 --widths 16 \
        --out results/paper4-smoke

# ── Tracks with their own report ──────────────────────────────────────────────

# Track H over 30 markets, version 4 -> results/track_h_markets_v4.{md,json} in float32, the
# leaderboard's precision, then results/track_h_markets_v4_x64.{md,json}: a seed draws another
# market at 64-bit, so the two runs are 60 markets, not 30 read twice. Each market runs the exact
# oracle, the four planners and 13 reruns of its logged blocks.
track-h:
    uv run python -u -m causaldyn_bench.marketplace --out results
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.marketplace --out results

# The frozen-seed leaderboard -> results/leaderboard.{md,json}. Each seed of
# results/leaderboard_seeds.json runs in a process of its own into
# results/leaderboard_runs/seed-<s>.json, so a killed run loses one seed; `leaderboard-once` runs
# Track L on its own ten seeds and the adaptive-CV task, which draws nothing; `leaderboard-render`
# reads them all and Track E's latencies from results/leaderboard_seed0.json. Float32, the
# precision the snapshot has always run at; the `trees` extra, or Track B's baseline is missing.
leaderboard-seed seed:
    uv run python -u -m causaldyn_bench.leaderboard seed {{seed}}

leaderboard-once:
    uv run python -u -m causaldyn_bench.leaderboard once

leaderboard-render:
    uv run python -u -m causaldyn_bench.leaderboard render

# A run whose rows' oracle was replaced, scored again in place with the replaced rows kept beside
# them (`once` for the adaptive-CV task); `leaderboard-render` prints both for one release.
leaderboard-rescore seed:
    uv run python -u -m causaldyn_bench.leaderboard rescore {{seed}}

# Float32 against x64 on one pinned instance per track -> results/precision.{md,json}. Each
# precision runs in a process of its own into results/precision_runs/, since JAX reads its
# precision once per process; every instance is drawn at float64 and the float32 run reads its cast
# (`causaldyn_bench.precision.pin_draws`), so a gap is the precision's and not another draw's.
# Seed 1, the first frozen seed, with the `trees` and `gym` extras.
precision:
    uv run python -u -m causaldyn_bench.precision run
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.precision run
    uv run python -u -m causaldyn_bench.precision render

# Track L against DCBO -> results/track_l.{md,json}. Minutes: sixty prescribe fits and the scoring.
# At 64-bit, because the fit is load-bearing. The DCBO arms are read from results/track_l_dcbo.json,
# which scripts/dcbo_reference.py writes in an isolated environment (its docstring has the setup),
# so neither GPy nor numpy<2 ever enters this lockfile.
track-l:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.dcbo_track --out results

# Track L's certificates -> results/track_l_certificates.{md,json}: what prescribe's certificate
# said on each of the 30 logs, and its tube read against the SCM. Two prescribe fits per log.
track-l-certificates:
    JAX_ENABLE_X64=1 uv run python -u scripts/track_l_certificates.py --out results

# Track L's failure table -> results/track_l_failure.{md,json}: the regret each of prescribe's four
# limits costs, each lifted alone through chc's public API on the 30 logs. The arm is refitted
# first and must reproduce results/track_l.json; then up to seven more prescribe fits a log.
track-l-failure:
    JAX_ENABLE_X64=1 uv run python -u scripts/track_l_failure.py --out results

# Schedule over rate -> results/schedule_gain_pilot.{md,json}: what a schedule can gain over the
# best rate at the truth on 40 pilot worlds of family 4's S-curves and of family 0, bracketed by
# chc's schedule and bound; `m3` is the scores.jsonl of M3's side root xd-f0.
schedule-gain-pilot m3:
    JAX_ENABLE_X64=1 uv run python -u scripts/schedule_gain_pilot.py --out results --m3 {{m3}}

# Track O, version 2 -> results/track_o_v2.{md,json}; version 1, results/track_o.{md,json}, stays.
# Minutes: 500 logs per design through each environment's own step, every evaluate_plan arm on
# each, and a 400 000-step online truth per plan. Needs the `gym` extra. At 64-bit, so the estimate
# and the truth score the same cost matrices.
track-o:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.ope_calibration --out results

# Track P, version 2 -> results/track_p_v2.{md,json}; version 1, results/track_p.{md,json}, stays.
# Minutes: 300 runs per arm through each environment's own step, a null's up to 10 000 decisions.
# Needs the `gym` extra. At 64-bit, so the plans' gains are Track O's.
track-p:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.drift_calibration --out results

# BN5: the search for worlds that break a certificate, one certificate per call (`ope`, `drift`,
# `safety`), inside its premises and one premise outside at a time, against the frozen design
# results/certificates_adversarial_design.json. Resumes from outputs/certificates_adversarial/ if
# stopped. Hours: see the design's budgets. `certificates-adversarial-report` then reads all three
# into results/certificates_adversarial.{md,json}, Holm over the certificates.
certificates-adversarial certificate workers="1":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.certificate_search run {{certificate}} \
        --workers {{workers}}

certificates-adversarial-report:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.certificate_search report

# Track Q -> results/track_q.{md,json}. 200 panels per world, three prescribe fits and an evaluation
# on each, dealt to `--workers` processes. At 64-bit, so the fitted channel is the one the truth is
# read against.
track-q:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.graph_errors --out results

# Track Q, version 2 -> results/track_q_v2.{md,json}, pre-registered in
# results/track_q_v2_preregistration.md: version 1's worlds, arms and gate at a tolerance set from
# the generator, and a plan scored on its tube's claim. Pass `--preregistration <commit>` and
# `--chc-commit <commit>` to record them.
track-q-v2 *args:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.graph_errors_v2 --out results {{args}}

# Track Q, version 3 -> results/track_q_v3.{md,json}, pre-registered in
# results/track_q_v3_preregistration.md: version 2's worlds, arms, claims and gate, the panels log
# the logger's draw, and the stop is prescribe(dither=)'s contrast, rejected and priced as material.
# Needs a causal-hybrid-control whose prescribe takes dither=. Pass `--preregistration <commit>` and
# `--chc-commit <commit>` to record them.
track-q-v3 *args:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.graph_errors_v3 --out results {{args}}

# Track Q, the graph's own independences -> results/track_q_independences.{md,json}: on version 3's
# fitted panels, the conditional independences each graph asserts among two adjacent periods'
# columns, each tested by gcm_test, Holm over a graph's list. Reads results/track_q_v3.json.
track-q-independences *args:
    uv run python -u -m causaldyn_bench.graph_independence --out results {{args}}

# Track Q v3's caveat -> results/dither_persistence/<label>--<settings>.json: one run of the
# installed library, the dither contrast's size on the true graph at each persistence of the
# promotion and its power where version 3's gate passed, on panels the same in every run. Pass
# `--settings` to run some.
dither-persistence label *args:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.dither_persistence run --label {{label}} {{args}}

# results/dither_persistence.md from every run's record under results/dither_persistence/, one
# column a label.
dither-persistence-report:
    uv run python -m causaldyn_bench.dither_persistence report results/dither_persistence/*.json

# Track M v2, lift tests -> results/track_m2_lift.{md,json}. 500 histories of Heusch's world for each
# of six settings, one chc.lift fit on each, dealt to `--workers` processes. At 64-bit, so the fit
# reads the readouts at the precision the NumPy world draws them in.
track-m2-lift:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.lift_calibration --out results

# Track M v2, budgets -> results/track_m2_budgets.{md,json}; `-pilot` runs the seeds the design was
# set on into results/track_m2_budgets_pilot.{md,json}. The worlds and their geo tests are exported
# for PyMC-Marketing, which fits them in its own pinned environment and never enters the lock,
# `shards` at a time, each world in a process of its own: the tool's process keeps what it built for
# every world it fits (0.28 GB a world under 1.3.0). A fit that dies leaves its world without a
# record, and the scoring then refuses to run. Then every arm's plan is scored against the oracle.
# At 64-bit, as the arms were piloted.
track-m2-budgets shards="2": (_track-m2-budgets "outputs/track_m2_budgets" "" shards)

track-m2-budgets-pilot shards="2": (_track-m2-budgets "outputs/track_m2_budgets_pilot" "--pilot" shards)

_track-m2-budgets work pilot shards:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.budget_regret export --work {{work}} {{pilot}}
    for environment in drawn reference; do for k in $(seq 0 $(({{shards}} - 1))); do (i=0; for world in {{work}}/$environment/world_*.npz; do if [ $((i % {{shards}})) -eq $k ]; then one={{work}}/$environment/one/$(basename $world .npz); mkdir -p $one && ln -f $world $one/ && OMP_NUM_THREADS=1 uv run --no-project --python 3.12 --with-requirements scripts/pymc_marketing_arm.txt python -u scripts/pymc_marketing_arm.py --worlds $one --out {{work}}/$environment/pymc; fi; i=$((i + 1)); done) & done; wait; done
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.budget_regret score --work {{work}} {{pilot}} --out results

# PyMC-Marketing's arm at the version scripts/pymc_marketing_arm.txt pins, on the scorecard's
# version-2 exports of every pilot world of families 0, 13, 8 and 10 at rung 4 ->
# results/pymc_marketing_pilot.{md,json}: the lift rows each fit took and refused, and each family's
# report. One fit process at a time, one thread and one world a process: the tool's process keeps
# about 0.28 GB of every world it fits, so a directory of worlds outgrows an 8 GB cap. At 64-bit, as
# the scorecard runs.
pymc-marketing-pilot work="outputs/pymc_marketing_pilot":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.scorecard.pymc_marketing_pilot export --work {{work}}
    for world in {{work}}/family-*/*/k4/world_*.npz; do here=$(dirname $world); one=$here/one/$(basename $world .npz); mkdir -p $one && ln -f $world $one/ && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-project --python 3.12 --with-requirements scripts/pymc_marketing_arm.txt python -u scripts/pymc_marketing_arm.py --worlds $one --out $here/pymc-marketing; done
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.scorecard.pymc_marketing_pilot score --work {{work}}

# Track M v2, families -> results/track_m2_families.{md,json}; `-pilot` runs the seeds the design
# was set on into results/track_m2_families_pilot.{md,json}. Every world's channels carry one of six
# curve families; each channel's tests are fitted under six candidate families, and the family AIC
# picks is planned against the plan robust to every family the tests cannot reject, `workers`
# processes at a time. At 64-bit, as the arms were piloted.
track-m2-families workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.family_regret --workers {{workers}} --out results

track-m2-families-pilot workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.family_regret --pilot --workers {{workers}} --out results

# Track M v2, the observational check -> results/track_m2_check.{md,json}; `-pilot` runs the seeds
# the design was set on into results/track_m2_check_pilot.{md,json}. Each channel's lift fit checks
# the world's own channel and the observational fit's, `workers` processes at a time. At 64-bit, as
# the check was piloted.
track-m2-check workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.observational_check --workers {{workers}} --out results

track-m2-check-pilot workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.observational_check --pilot --workers {{workers}} --out results

# Track M v2, geo selection -> results/track_m2_geo.{md,json}; `-pilot` runs the seeds the design
# was set on into results/track_m2_geo_pilot.{md,json}. A geo panel over each world's market, and a
# go-dark test of paid shopping in the set of geos each arm chooses, read by a synthetic control,
# fitted and planned on, `workers` processes at a time. At 64-bit, as the arms were piloted.
track-m2-geo workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.geo_selection --workers {{workers}} --out results

track-m2-geo-pilot workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.geo_selection --pilot --workers {{workers}} --out results

# Track M v2, budgets, the external arms: Meridian and Robyn fit the same exported worlds, each in
# an environment that never enters the lock, and write their records beside PyMC-Marketing's,
# `shards` at a time, each world in a process of its own as PyMC-Marketing's are. Meridian's environment is pinned in scripts/meridian_arm.txt; Robyn runs on a
# scratch R library `rlib` and a Python environment `venv`, built as scripts/robyn_arm.lock.txt
# records, on its sample's drawn worlds alone (causaldyn_bench.external_arms.SAMPLES), over the
# setting of the demo's ranges the pilot chose (ROBYN_SETTING); its pilot runs either, `ranges`.
# Then `track-m2-external` scores both beside the pre-registered run's arms ->
# results/track_m2_external.{md,json}; `-pilot` -> results/track_m2_external_pilot_<ranges>.{md,json}.
track-m2-meridian shards="2": (_track-m2-meridian "outputs/track_m2_budgets" "" shards)

track-m2-meridian-pilot shards="2": (_track-m2-meridian "outputs/track_m2_budgets_pilot" "--pilot" shards)

_track-m2-meridian work pilot shards:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.budget_regret export --work {{work}} {{pilot}}
    for environment in drawn reference; do for k in $(seq 0 $(({{shards}} - 1))); do (i=0; for world in {{work}}/$environment/world_*.npz; do if [ $((i % {{shards}})) -eq $k ]; then one={{work}}/$environment/one/$(basename $world .npz); mkdir -p $one && ln -f $world $one/ && JAX_PLATFORMS=cpu uv run --no-project --python 3.12 --with-requirements scripts/meridian_arm.txt python -u scripts/meridian_arm.py --worlds $one --out {{work}}/$environment/meridian; fi; i=$((i + 1)); done) & done; wait; done

track-m2-robyn rlib venv shards="2": (_track-m2-robyn "outputs/track_m2_budgets" "" "10000:10100" "genre" rlib venv shards)

track-m2-robyn-pilot ranges rlib venv shards="2": (_track-m2-robyn "outputs/track_m2_budgets_pilot" "--pilot" "900:910" ranges rlib venv shards)

_track-m2-robyn work pilot seeds ranges rlib venv shards:
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.budget_regret export --work {{work}} {{pilot}} --environments drawn
    for k in $(seq 0 $(({{shards}} - 1))); do R_LIBS={{rlib}} R_LIBS_USER={{rlib}} RETICULATE_PYTHON={{venv}}/bin/python OMP_NUM_THREADS=1 timeout 7d Rscript --vanilla scripts/robyn_arm.R --worlds {{work}}/drawn --ranges {{ranges}} --seeds {{seeds}} --out {{work}}/drawn/robyn-{{ranges}} --shard $k/{{shards}} & done; wait

track-m2-external workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.external_arms --workers {{workers}} --out results

track-m2-external-pilot ranges workers="4":
    JAX_ENABLE_X64=1 uv run python -u -m causaldyn_bench.external_arms --pilot --robyn-ranges {{ranges}} --workers {{workers}} --out results

# ── Track R: FleetPy, a fare factor per zone and period ───────────────────────

# Track R's plant: FleetPy at the commit scripts/fleetpy/fetch.py pins, cloned into `into`, and the
# Manhattan case study's data, checked against the MD5 Zenodo publishes and unpacked into the clone;
# the 409 MB archive stays in `archive`, a folder of its own. FleetPy's environment, never the lock.
track-r-fetch into archive:
    uv run --no-project --python 3.12 --with-requirements scripts/fleetpy.txt \
        python -I scripts/fleetpy/fetch.py --into {{into}} --archive-into {{archive}}

# One simulated day of Track R -> `out`/{decisions.csv,periods.npz,meta.json}, meta.json with the
# day's wall time and peak memory. `fleetpy` is the clone track-r-fetch made, `policy` a policy of
# scripts/fleetpy/day.py as JSON, e.g. '{"kind": "surge"}'. One process on one core.
track-r-day fleetpy policy day_file world day vehicles out:
    FLEETPY={{fleetpy}} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        uv run --no-project --python 3.12 --with-requirements scripts/fleetpy.txt \
        python -I scripts/fleetpy/day.py --policy '{{policy}}' --day-file {{day_file}} \
        --world {{world}} --day {{day}} --vehicles {{vehicles}} --out {{out}}

# Track R's five plug-in checks on one day at a constant factor -> `out`/check.json. Exits 0 only
# where all five hold.
track-r-check fleetpy out factor="1" vehicles="80":
    FLEETPY={{fleetpy}} OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        uv run --no-project --python 3.12 --with-requirements scripts/fleetpy.txt \
        python -I scripts/fleetpy/check_day.py --factor {{factor}} --vehicles {{vehicles}} \
        --out {{out}}

# Track R's runs for `worlds` (0 the development world, 900-907 the pilot's) under `root`: the
# logger's days, every arm's plan for each scored day, the arms' days and the score, root/score.md;
# resumable. `wrap` prefixes each FleetPy day's command, a memory scope for one; `parallel` days run
# at once, each on one core.
track-r-campaign fleetpy root worlds parallel="1" wrap="" logging_days="16" scored_days="16":
    uv run python -m causaldyn_bench.track_r.campaign {{root}} --fleetpy {{fleetpy}} \
        --worlds {{worlds}} --parallel {{parallel}} --wrap '{{wrap}}' \
        --logging-days {{logging_days}} --scored-days {{scored_days}}

# Track R's pilot sized: each hypothesis's worlds for power 0.8 from the pilot's spread of world
# means, and K2 at the compute cap, to results/track_r/pilot/power.md; and the redesign K2 allowed,
# sample 3 of each date, to results/track_r/pilot/eight-days/power.md. `cpu_seconds`: each pilot
# run's user and system seconds, comma-separated.
track-r-power pilot cpu_seconds:
    uv run python -m causaldyn_bench.track_r.power {{pilot}} --cpu-seconds {{cpu_seconds}} \
        --out results/track_r/pilot
    uv run python -m causaldyn_bench.track_r.power {{pilot}} --cpu-seconds {{cpu_seconds}} \
        --days 16,18,20,22,24,26,28,30 --out results/track_r/pilot/eight-days

# Track R's scored run on `worlds` under `root`, as results/track_r/preregistration.md fixes it:
# resumable, and no score is written until `track-r-verdicts` reads the run once, at its end.
track-r-scored fleetpy root worlds parallel="1" wrap="":
    uv run python -m causaldyn_bench.track_r.campaign {{root}} --fleetpy {{fleetpy}} \
        --worlds {{worlds}} --parallel {{parallel}} --wrap '{{wrap}}' --no-score \
        --scored-samples 3 --scored-days 8

# Track R's scored run read under its pre-registration, to results/track_r/scored/verdicts.md.
track-r-verdicts root:
    uv run python -m causaldyn_bench.track_r.verdicts {{root}} \
        --preregistration results/track_r/preregistration.md --out results/track_r/scored
