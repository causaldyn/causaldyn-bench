# The independent-oracle standard

A score is only as strong as the thing it is measured against. This page says what the bench
requires of a scored result, how strong each track's oracle is, and which code builds it. The
machine-readable half is `causaldyn_bench.oracles.ORACLES`; `tests/test_oracle_labels.py` holds the
two together and holds the committed leaderboard to both.

## The ten requirements

1. **An exactly defined estimand or objective.** Each track states it in one line (`estimand`).
2. **An independent data generator.** Each track names who wrote its generator (`generator`):
   `chc` (the library), `bench` (this repository), or `third-party`. A world the project wrote
   makes every win a win by construction of the world, however strong the oracle.
3. **Strong competitors**, not only naive baselines.
4. **An oracle that really solves the task.** Each track carries one of the seven classes below.
5. **Pre-registration of the success criteria.** The leaderboard prints, under each heading, the
   pre-registration the numbers were read under, or that there was none
   (`causaldyn_bench.leaderboard.PREREGISTRATIONS`).
6. **An independent seed set for confirmation.** Each track states how many seeds its number
   averages (`seeds`).
7. **Full results, the lost scenarios included.**
8. **Confidence intervals and paired comparisons.**
9. **Time and memory accounted separately.**
10. **Reproducible by an outside researcher.**

## The seven oracle classes

| Class | The oracle is | A reader may conclude |
|---|---|---|
| `exact` | a closed form, a parameter the generator set, or an optimum with a certificate: convexity with its stationarity, a duality gap, or the best of the finite set every arm chooses from | regret is distance from the true answer |
| `independent` | a separate implementation or a third-party truth, with no bound on its own gap | regret is distance from a strong answer that no arm computed |
| `monte-carlo` | a truth computed by simulation, with its standard error stated | the score holds up to that error |
| `reference` | a stated rule, not an optimum | an arm can land below it; regret is not distance from the best |
| `best-of-arms` | the best score any scored arm reached | the best arm reads zero; nothing says it is good |
| `self` | the scored solver, run longer | the scored solver's zero holds by construction: the longer run found no better plan |
| `none` | absent: the score is a level, not a regret | only the ordering of the arms |

Two rules follow, and the leaderboard enforces both. A regret below zero is refused unless the
oracle is a `reference` (`causaldyn_bench.oracles.check_regret`); below any other class the oracle or
the score is broken. And a track whose oracle is `reference`, `best-of-arms`, `self` or `none` never
prints the word "regret" without its label beside it: every leaderboard section states its label
under its heading.

## The tracks

Lines are those of the tree this page was written in; the test checks the quoted source text, not
the line number.

| Track | Estimand | Oracle | Generator | Seeds | Code that builds the oracle |
|---|---|---|---|---|---|
| `A-onestep` | one-step RMSE, held-out (in-sample beside) | `exact`: the plant's RK4 step | `bench` | 20 | `src/causaldyn_bench/tracks.py:67` |
| `B-rollout` | 40-step rollout RMSE | `exact`: the plant's rollout | `bench` | 20 | `src/causaldyn_bench/tracks.py:147` |
| `C-effect` | effect error under a logged confounder | `exact`: `b_true` | `chc` | 20 | `src/causaldyn_bench/tracks.py:179` |
| `D-control` | closed-loop cost less the oracle's; pricing's in expectation | `exact` (pricing), `monte-carlo` (inventory), `exact` (support-shift) | `chc` | 20 | `src/causaldyn_bench/pricing_oracle.py:38-64`, `src/causaldyn_bench/tracks.py:212`; `chc/src/chc/research/benchmark.py:204-207`, `:224-225`; `:300-307` |
| `D-planner` | realised cost less the cheapest cell's | `best-of-arms` | `bench` | 20 | `src/causaldyn_bench/shooting.py:104` |
| `D-adaptive-cv` | queue cost less the cheapest plan's | `exact`: the mixed-integer programme's optimum, MIP gap 0 | `bench` | 1 | `src/causaldyn_bench/adaptive_cv.py:222`, `:230-235`, `:249` |
| `D-interference` | completed rides, oracle less arm | `exact`: certified equilibrium optimum | `bench` | 20 | `src/causaldyn_bench/interference.py:93-98`, `:106`; `chc/src/chc/games.py:575` |
| `H-marketplace` | completed rides, oracle less planner | `exact`: certified equilibrium optimum | `chc` | 20 | `src/causaldyn_bench/marketplace.py:170`; `chc/src/chc/marketplace.py:204-210` |
| `I-sensitivity` | worst-case closed-loop cost | `none` | `chc` | 20 | `src/causaldyn_bench/sensitivity.py:30` |
| `F-structure` | edge F1 | `exact`: the known edge set | `bench` | 20 | `src/causaldyn_bench/structure.py:30` |
| `F-payoff` | effect error, discovered adjustment set | `exact`: 1.0 | `bench` | 20 | `src/causaldyn_bench/structure.py:98` |
| `G-effect` | IRF error over six lags | `exact`: analytic `b a^(h-1)` | `bench` | 20 | `src/causaldyn_bench/dynamic_effect.py:34-35` |
| `G-payoff` | tracking error to a unit target | `exact`: the target on the known kernel | `bench` | 20 | `src/causaldyn_bench/dynamic_effect.py:46-49`, `:76` |
| `K-delay` | delay error | `exact`: the plant's 1.0 | `bench` | 20 | `src/causaldyn_bench/delay_identification.py:48` |
| `K-payoff` | closed-loop cost less the oracle gain's | `exact` on the arms' own 400-point gain grid | `bench` | 20 | `src/causaldyn_bench/delay_identification.py:116-119`, `:136-138` |
| `N-fold-direct` | coefficient MSE relative to unit folds | `exact`: 1.0 | `chc` | 20 | `src/causaldyn_bench/fold_design.py:115`, `:206` |
| `N-fold-spillover` | coefficient MSE relative to unit folds | `exact`: 0.6 | `chc` | 20 | `src/causaldyn_bench/fold_design.py:115`, `:206` |
| `M-allocation` | best schedule's summed sales at the arm's spend less the arm's | `exact`: concave worth, Frank-Wolfe gap | `chc` | 20 | `src/causaldyn_bench/allocation.py:169`, `:246`, `:316` |
| `L-dcbo-stat` | total regret over three steps | `independent`: refined grid best response | `third-party` | 10 | `src/causaldyn_bench/dcbo_scm.py:198-204`, `:268` |
| `L-dcbo-ind` | total regret over three steps | `independent`: refined grid best response | `third-party` | 10 | `src/causaldyn_bench/dcbo_scm.py:198-204`, `:268` |
| `L-dcbo-nonstat` | total regret over three steps | `independent`: refined grid best response | `third-party` | 10 | `src/causaldyn_bench/dcbo_scm.py:198-204`, `:268` |
| `E-systems` | control-solve latency | `none` | `bench` | 1 | `src/causaldyn_bench/tracks.py:259` |
| `J-pendulum` | fitted gain error on Pendulum-v1 | `exact`: the environment's 3.0 | `third-party` | 5 | `src/causaldyn_bench/pendulum_causal.py:151` |
| `J-pendulum-closed-loop` | cumulative cost less the oracle model's | `reference`: the same planner on the true model | `third-party` | 5 | `src/causaldyn_bench/pendulum_causal.py:851`, `:575-576` |
| `O-ope` | coverage of the 95% off-policy interval | `monte-carlo`: 400 000 online steps | `third-party` | 500 | `src/causaldyn_bench/ope_calibration.py:94`, `:297` |
| `D-causal` | 8-hour step response of the channel | `none`: identification by design | `third-party` | 5 | `src/causaldyn_bench/boptest_causal.py:45-48` |

Notes on the labels the code decides:

- **`D-control`** bundles three tasks, so each row is held to its task's class. Pricing's oracle is
  the least expected cost any policy that sees the state reaches, the LQR policy's Riccati value,
  and each controller is scored on its expected cost, so no regret falls below it. The task's own
  oracle, the controllers' one-step rule at the true effect, ignores the control weight; it is the
  arm `pricing/true-effect-rule` now, and under it two arms read `0.0025` below zero at seed 0.
  Inventory's critical fractile is the least expected cost; it is
  scored on 5000 common draws, on which an order reading the draws costs `5.7e-5` less. So inventory is `monte-carlo`, not `exact`: its oracle is optimal in
  expectation, and a negative regret on the sample is noise, which the leaderboard accepts.
- **`D-adaptive-cv`**, **`D-interference`** and **`M-allocation`** were `self`, `self` and `none`
  until their optima were computed: a mixed-integer programme that states the queue exactly; the
  exact congestion allocation, which fits this game's `min(demand, supply)` objective as it is,
  cross-checked by a multi-start search the bench wrote; and the best schedule of a worth shown
  concave, with its Frank-Wolfe gap. The leaderboard prints each row's value under the oracle it
  replaced beside it for one release.
- **`K-payoff`** is exact only on the grid: every arm picks its gain from the same 400-point grid,
  and the oracle is that grid's best gain at the true delay.
- **`L-dcbo-*`**: the per-step best response is a grid search on the noise-free SCM, refined past
  the reference's 100-point grid. It is no arm's method, but it carries no gap bound, so it is
  `independent`, not `exact`. The SCMs are DCBO's, re-implemented by the bench from the equations.
- **`J-pendulum-closed-loop`**: the oracle plans with the same projected Adam as every arm, on the
  environment's own dynamics. It lands within 14% of L-BFGS-B's optimum on that model, so its
  regret column is a `reference`'s.
- **`D-causal`** has no ground truth; its randomised arms are the reference. It prints no regret.
