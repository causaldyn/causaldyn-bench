# causaldyn-bench

[![ci](https://github.com/causaldyn/causaldyn-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/causaldyn/causaldyn-bench/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
[![doi](https://zenodo.org/badge/DOI/10.5281/zenodo.22139814.svg)](https://doi.org/10.5281/zenodo.22139814)

A benchmark for **causal, constrained, dynamical decision-making** — it scores *predictions and
decisions*, not just one-step error. The point is to measure methods on the axis each deserves, so a
gradient-boosted tree can win one-step prediction while a causal, constrained controller wins the
closed-loop decision. Built on
[`causal-hybrid-control`](https://github.com/causaldyn/causal-hybrid-control).

## The tracks

| track | question | metric | expected winner |
|---|---|---|---|
| **A** one-step | `x_t, u_t → x_{t+1}` | RMSE on fresh transitions, in-sample beside it for this release | *none stated* — held out, the DLM beats the tree that led in-sample (below) |
| **B** rollout | `x_t, u_{t:t+H} → x_{t+1:t+H}` | rollout RMSE | hybrid (physics anchors the horizon) |
| **C** counterfactual | `x_{t+1}(do(u))` under confounding | \|effect − truth\| | causal / Double ML |
| **D** control | `u_t = π(x_t)` under constraints | regret vs oracle | causal hybrid controller |
| **D-planner** planner vs model | the same objective planned by a gradient and by a sampler, on three models | regret on the true plant | *neither* — the model axis decides it |
| **D-interference** zone incentives | a fixed incentive budget over zones whose drivers migrate between them, so one zone's incentive moves its neighbours' supply (SUTVA fails) | completed-ride regret vs the exact equilibrium optimum (`chc.games.exact_congestion_allocation`, cross-checked by a multi-start search the bench wrote) | equilibrium-aware CHC, though its ascent ends short of the optimum at some seeds; the SUTVA-naive uplift does worse than no incentive at all |
| **E** systems | control-solve latency | ms (min of 7, after 2 warm-ups) | the known-only model — fewer terms to differentiate, same compiled solver |
| **F** structure | which lagged parents drive the target, under confounding + autocorrelation | F1 / control payoff | discovery-informed residual |
| **G** dynamic effect | the impulse response `∂x_{t+h}/∂u_t`, not just `h = 1` | IRF error / control payoff | structured (Levinson) IRF |
| **H** marketplace | offline incentive allocation when SUTVA fails through a shared equilibrium | regret vs the exact equilibrium-aware oracle | equilibrium-aware, planned on its expected completions: the least regret on all 60 markets |
| **I** sensitivity | control when **no adjustment set exists** — the assumed `Γ` is the only lever | worst-case closed-loop cost | a *calibrated* `Γ`, not the largest one |
| **D-causal** identification | the control channel of a *real* emulator, logged by a weather-compensated controller | \|8h step response − randomised reference\| | orthogonal (de-confounded) fit |
| **J** identification, non-building | the control channel of a *third-party* plant whose answer is known exactly (`Pendulum-v1`) | \|fitted gain − 3.0\| | orthogonal (de-confounded) fit |
| **K** delay identification | *when* the incentive acts, from a log whose confounder acts at a **different** lag | \|τ̂ − τ\| / closed-loop regret | adjusted local projection |
| **N** fold design | which cross-fitting **split** to use under network interference — the method is held fixed and only the folds vary | MSE vs a graph-blind unit split | *the design law, negatively* — it convicts the two splits a practitioner reaches for |
| **M** allocation over time | media budget across channels **and** weeks, from a log whose planner chased the season | lift over doing nothing, audited on the true plant | *the identification axis* — the horizon axis pays little unless the two channel orderings conflict |
| **L** sequential intervention | which variables to set, and to what, at each step of DCBO's three synthetic dynamic SCMs | regret vs the per-step oracle, each step against the arm's own history | *the reference methods, on their own ground* — the track says where CHC cannot follow, and where DCBO cannot |
| **O** off-policy evaluation | does `evaluate_plan`'s 95% interval cover a feedback plan's online cost, estimated from another policy's logs, on two Gymnasium plants CHC did not write | interval coverage over 500 replicates, against ±2 points of nominal | *the interval, not a method* — the track is the 0.8.0 evidence gate |
| **Q** graph errors | the graph handed to `prescribe` is wrong: does the logger check flag it before a plan or its evaluation fails silently | silent-failure rate, with the flag read as a stop, over 200 replicates of nine worlds | *the check, not a method* — on 0.8.0 it earned its stop on one error of eight; on 0.20, scored on the tube's claim, on none; on 0.23.0 the logged draw's contrast earns it on three |
| **R** pricing on a third-party fleet | a fare factor per origin zone and 15-minute period on FleetPy's Manhattan case study, the riders' price response the bench's | revenue a day while the accepted share of requests stays within 1 percentage point of the status quo's | *not run* — six arms built, the five that are not CHC frozen; no pilot yet |

**Track H** (`causaldyn_bench.marketplace`, `just track-h`) learns where to spend an incentive
budget from logs whose operator chased demand, in a market whose drivers move between zones. The
leaderboard scores one market; the track scores 30, and 30 more under `JAX_ENABLE_X64=1`, where each
seed draws another market; [`results/precision.md`](results/precision.md) runs both precisions on
one market drawn once. Version 4 of the track, on causal-hybrid-control 1.5.0, scores them
against the exact oracle with four planners. Equilibrium-CHC plans through the equilibrium it fits
to the logs, on its completions plus a pessimism tilt (`objective="tilted"`); equilibrium-CHC
expected, through the same fitted equilibrium, maximises its expected completions under the fit's
own uncertainty (`objective="expected"`). The expected planner has the least regret on all 60
markets and wins 0.92–1.00 of the oracle's lift over doing nothing (medians 0.997 and 0.971 at the
two precisions, means 0.984 and 0.971), against the tilted planner's 0.69–1.00 (medians 0.951 and
0.955, means 0.941 and 0.948); it leaves less regret than the tilted one on 21 and 16 markets and
more on 2 and 1, by at most 0.052 rides. The tilted planner has the least regret on all 60 too.
The SUTVA planners win a median of 0.28 and 0.35 of the lift at the two precisions (naive causal, at most 0.80) and 0.04 and 0.00 (predictive, at most
0.35), and less than doing nothing on 8 and 7 markets and on 13 and 15. The leaderboard's market is the one of the 30 on which both leave their largest
regret. Against a rerun of the logs whose incentives no longer follow demand, the predictive
response reads 0.24–0.64 too high on average over the zones, and adjusting each zone for its own
demand leaves a median of 0.35 and 0.37 of that. Part of what stays runs through the other zones:
the logging policy splits one budget across the zones, so a zone's incentive also follows the
others' demand, which draws its drivers too, and on every market the naive-causal response reads
0.13–0.38 above the response with that path closed. Equilibrium-CHC's own response, which holds the
block's total incentive as well, reads 0.20–0.59 above its own regression on the rerun, more than
the naive-causal one on every market: at a fixed total and own demand a zone's incentive moves only
with the other zones' demand. The planner reads that response only through its pessimism tilt; its
lead comes from the equilibrium it fits to the logs. A correlation of the response with demand
tests none of this, since the response follows demand once the confounding is gone. The runs
were recorded on x86 without AVX-512, under jax 0.11.2. The CHC plan ends a nonconvex ascent, and
on a CPU with AVX-512 or under another jax, where the same programs round otherwise, a rerun can
end it at another local optimum: under version 1, market 0's float32 plan read 2.328 of lift on
AVX-512, against the committed 2.340. See `results/track_h_markets_v4.md` and
`results/track_h_markets_v4_x64.md`. Version 3, `results/track_h_markets_v3.md` and
`results/track_h_markets_v3_x64.md`, scored the same planners on causal-hybrid-control 0.23.0.
Every reading no ascent ends is the same in version 4: to the bit in float32, and in float64 to
3.2e-14, by which the library's 0.24.1 moved the exact oracle. The tilted planner's plans moved:
from the library's 1.2.0 its objective is ascended from the fitted game's exact optimum as well as
from the even split, and its mean share rose from 0.907 to 0.941 in float32 and from 0.900 to 0.948
in float64, its median from 0.92 at both. In version 3 it had the least regret on 59 of the 60: on
float32 market 18 its ascent stopped short on the equilibrium it fitted (9.83 against the 10.58 its
fit reads at the oracle's allocation) and won 0.735 of the lift, below the naive-causal plan's
0.805; it now wins 0.978 there, as the expected planner does. The expected planner's plans moved by
at most 2e-4 rides, since the library's 1.3.0 reads the drivers' Jacobians at the best response's
shares. The leaderboard's seed-0 market read 0.1020 and 0.1029 for the two, where version 3 read 0.1015
and 0.1031; the frozen leaderboard rescores seeds 1-20 of these markets, which are therefore not
fresh, on causal-hybrid-control 1.6.0 (`results/leaderboard.md`). Version 3 is reproducible from this repository at `f386767` with the library at
`v0.23.0` beside it. Version 2, `results/track_h_markets_v2.md` and
`results/track_h_markets_v2_x64.md`, scored the three other planners on causal-hybrid-control 0.22.0;
every reading it shares with version 3 is identical. It is reproducible from this repository at
`c2dce11` with the library at `v0.22.0` beside it. Version 1, `results/track_h_markets.md` and
`results/track_h_markets_x64.md`, scored the same 60 markets on causal-hybrid-control 0.21.0
against a 2500-step ascent of the oracle's, which fell short of the exact optimum on 30 of them, by
up to 0.303 rides: there the CHC planner had the least regret on all 60. It is reproducible from
this repository at `cd43c6d` with the library at `v0.21.0` beside it.

**Track L** (`causaldyn_bench.dcbo_track`) tests the "no analogues" claim in both directions
against DCBO (Aglietti et al., NeurIPS 2021), the nearest academic statement of *which lever, how
much, when*. Its three synthetic SCMs are ported from the equations, not the code — the
repository's `LICENSE` says MIT while its README and `setup.py` say GPL-3.0-or-later — and the
reference itself runs only in an isolated environment (`scripts/dcbo_reference.py`, GPy 1.13 on
NumPy 1.26), entering the bench as data. The port replays the outcomes the reference recorded for
its own decisions, except in three CBO runs on `nonstat` whose history the reference re-drew with
noise. Every arm reads the same log per seed and is scored on the noise-free SCM, each step against
the best response to the arm's own history.

<!-- record:track-l -->
Over 10 seeds, CHC fitted at float64 on causal-hybrid-control 0.19.0, mean total regret
(`just track-l`, `results/track_l.md`): on `stat` the CHC arm ties DCBO, `0.5119` against `0.4975`,
paired difference `+0.0145 [−0.2373, 0.2870]`, CHC lower on 6 of 10 seeds, from the log alone,
without one experiment; on `ind` (`5.9656` against `2.5448`) and `nonstat` (`8.7150` against
`1.3945`) it loses to every reference method, CHC lower on 0 of 10 seeds on `ind` and on 0 of 10
seeds on `nonstat`. Nor are the graph-blind baselines a formality: at ten explorative interventions
a step, ABO beats DCBO on both stationary SCMs (`0.0635` and `1.1738`).
<!-- /record:track-l -->

<!-- record:track-l-failure -->
CHC loses on `ind` and `nonstat` because `prescribe` cannot state those problems: it tracks a set
point where DCBO minimises step by step, sets every lever at every step, runs no experiments, and
fits one control-affine, time-invariant transition, where `ind`'s optimum is an interior bump and
`nonstat` changes its equations mid-horizon. Lifted one at a time through chc's public API on the
same logs (`just track-l-failure`, `results/track_l_failure.md`), against CHC minus DCBO of
`+3.4208 [3.0683, 3.8328]` on `ind` and `+7.3205 [4.8057, 9.8333]` on `nonstat`, the regret each
removes on `ind` and on `nonstat` is: the objective, a set point per step in DCGO's order,
`+0.0000 [0.0000, 0.0000]` and `+2.3799 [−0.0403, 4.7799]`; the variables, DCBO's own exploration
set at each step, `+0.4929 [0.1354, 0.9294]` and `+3.0941 [0.4277, 5.5208]`; the experiments, as
many interventional rows as DCBO queried (30), `+0.0037 [−0.0183, 0.0220]` and
`+1.5782 [0.0000, 3.1967]`; the model class, the SCM's own equations as known physics,
`+3.9486 [3.4489, 4.5344]` and `+4.5563 [1.2612, 7.6506]`. The model class removes the most on both.
With the model class lifted, CHC's mean regret falls below DCBO's on `ind`,
`−0.5278 [−1.0308, 0.0268]`, lower on 7 of 10 seeds. Each is lifted with the other three in place,
so the four do not add.
<!-- /record:track-l-failure -->

The other way round, DCBO cannot run on Track M's confounded media log at all:
its `Root` takes the true SEM as the oracle its experiments query, and a log has none to give.

**Track O** (`causaldyn_bench.ope_calibration`, needs the `gym` extra) asks whether
`chc.evaluate_plan`'s interval covers on plants the library did not write: `Pendulum-v1` hanging and
`MountainCarContinuous-v0` at its valley floor, both stepped through their own `step`, with a
Gaussian disturbance on every command. Each replicate logs 4000 transitions of a lightly damped
legacy operator, fits a linear plant to them by least squares, and evaluates two LQR plans; the
truth is each plan's online average cost over 400 000 steps. Version 2 of the track, recorded on
causal-hybrid-control 0.23.0 and Gymnasium 1.4.0 over 500 replicates (`just track-o`), reads
`"dr"` 0.944–0.962 and `"fqe"` 0.944–0.954 with the fitted model and the smoothing correction
trusted, as version 1 did, and `"mis"` 0.952–0.970, where version 1 read 0.930–0.964. Since the
library's 0.19.0 the `"mis"` interval is `"dr"`'s on the same weights, stretched to hold its
estimate (the library's ADR 0108): its estimates are those of version 1 to the last digit, and its
half-widths grow to `"dr"`'s, 0.024 to 0.046 on the pendulum's moderate plan. There the coverage
reads 485 of 500, 0.970, two points above nominal exactly. The gate first computed
`|0.970 − 0.95| ≤ 0.02` in floating point and failed it by 1.8e-17; it now compares counts exactly,
a fix to its stated rule made after this result was seen, and every arm passes. The
default `model_error = 1` covers 1.000 everywhere, by design. Three things the gate does not show.
On the car's aggressive plan the certificate refused 107 of the 500 logs, so that coverage is over
the 393 it passed. FQE reads 3–5% high on the car (3.4–3.8 standard errors) and still covers. And
with the logger clipping 2% of steps (the stress row), FQE on the pendulum covers 0.900, a bias of
0.018 its certificate cannot see, while `"mis"` (0.974) and `"dr"` hold. See
`results/track_o_v2.md`. Version 1, `results/track_o.md`, was recorded on 2026-09-28 at `2cb2388`
against the library's development tree of that day and Gymnasium 1.3.0.

**Track P** (`causaldyn_bench.drift_calibration`, needs the `gym` extra) asks whether `chc.gate`'s
channel-drift monitor keeps its false-alarm bound on the same two environments. Track O's moderate
plan runs through each environment's own `step` with a logged Gaussian dither of a quarter of the
bound and process noise on the state, and the monitor reads the dither against the environment's
linearisation, whose drift is wrong away from the equilibrium. The plan's offset holds its mean
command at 0.1 of the bound, where 0.1% of the actions clip, or at 0.8, where 23–26% do on an
unmoved channel, and a clipped decision is read with its draw. Over 300 runs per arm at `A = 10³` (`just track-p`), on
both environments, both plans and both nulls — the channel as modelled, and grown by exactly the
radius — at most 0.013 of the runs alarmed within 100 decisions, where `α = H/A = 0.1` is allowed,
and every run alarmed within `10 A`, after 1.77–2.57 `A` on average. A channel moved to 1.25 times
the model's was caught on every run, after 96–101 decisions on average with the plan inside the
bound and 204–223 with it on the bound. Setting the clipped decisions' e-values to 0 instead, which
is also valid, caught it on 0.7% and 2.0% of the runs within 4000 decisions. Version 2,
`results/track_p_v2.md`, recorded on causal-hybrid-control 0.23.0 and Gymnasium 1.4.0, reads every
run's first alarm exactly as version 1, `results/track_p.md` (2026-09-29, `4dde71b`, the library's
development tree of that day and Gymnasium 1.3.0), did.

**Track Q** (`causaldyn_bench.graph_errors`) hands `prescribe` a wrong graph and asks whether the
logger check (ADR 0028, experimental) turns the error into a flag before a claim fails silently. On
the lifecycle market, 400 units by 12 periods and 200 replicates a world (`just track-q`), a plan
fails when its true mean path leaves the tolerance within the steps its certificate trusts, or when
its true regret passes the certificate's bound by a tenth of the stakes; an evaluation fails when
its interval misses. The check's size is 0.046 over 1600 true-graph panels, [0.036, 0.057]. It
earns its stop, removing failures more often than it refuses sound claims over the true and the
wrong graph (one-sided Fisher), on one error of eight: a persistent promotion the graph omits, which
the logger reads and which moves supply, shows in the lever's own past and is flagged on every
panel, and the stop removes the failures of 195 of 213 replicates while refusing 12 of 187 sound
ones (`p = 2·10⁻⁷⁵`). Three errors fail silently on every replicate with the flag at its size: the
same promotion drawn afresh each period (the check tests the columns the graph names, so an
unnamed column is a hidden one); orders, a mediator the graph turns into a parent of the incentive,
an orientation inside one Markov equivalence class, where the fitted channel reads −0.030 against
0.080 and the plan's regret is 2.4 times doing nothing's; and sessions made a parent of the
incentive while a latent that moves supply also drives them, where the channel reads 0.000 and the
plan buys nothing, as it predicts. Where the flag fires on every panel it can cost: a logger that
chases demand, one that keeps half its last incentive, and sessions whose other parent is adjusted
too all leave the claims sound but one, and the stop refuses them all. A lever declared a
non-ancestor is inert, since `prescribe` fits every lever it is given: that arm reads exactly as
the oracle. Picking the adjustment set by fit ties the oracle in seven worlds and loses exactly
where the wrong graph does. And the oracle fails too, on 9% of the persistent-promotion
replicates: an adjustment covariate stays out of the fitted drift, where `chc.dynamics_id`'s scope
note says a persistent driver belongs (by construction, the worlds are CHC's). See
`results/track_q.md`. That table was measured on causal-hybrid-control 0.8.0: from 0.17.0 the
plan's tube carries the plant's own noise, above the 0.05 tolerance on these worlds, so no plan is
trusted for a step and the plan leg is not armed.

**Track Q, version 2** (`causaldyn_bench.graph_errors_v2`, `just track-q-v2`) scores the claim the
tube makes now, under a design pre-registered before its run
(`results/track_q_v2_preregistration.md`). The tolerance, 0.8012, is 1.1 times the largest 0.95
radius of the true plants' three-step noise, derived from the generator's parameters
(`scripts/track_q_v2_tolerance.mac`), so every arm acts. A plan leaves its claim when, at a step the
certificate trusts, the true plant leaves its tube with probability above 0.05 plus a margin of
0.0048, the estimation slack of a correct tube read off one log. Over 200 replicates a world on a
fresh seed the flag beats a same-rate random stop in no world (least one-sided Fisher p 0.64), at
a size of 0.058 [0.047, 0.070]. The omitted promotion drawn afresh leaves its tube on 0.830 of the
wrong graph's replicates and the true graph's on none; the mediator turned parent and the
latent-driven collider lose on regret on every replicate; the flag fires only at its size on all
three. The tube itself reads as stated, a mean exceedance of 0.050 at each step on the true graph,
though the largest of three trusted steps passes the margin on 0.069 of plans. See
`results/track_q_v2.md`.

**Track Q, version 3** (`causaldyn_bench.graph_errors_v3`, `just track-q-v3`) keeps version 2's
worlds, claims and gate and changes the stop. The panels log the logger's own draw, and the stop is
`prescribe(dither=)`'s check: the plan's channel against the one the draw instruments, a
Durbin-Wu-Hausman contrast priced in the plan's regret. It refuses where the contrast rejects at
0.05 and its priced cost passes 0.1 of the gain the plan claims on its own model. The design is
pre-registered in `results/track_q_v3_preregistration.md` (`ebbc69d`) and was run once as written,
on causal-hybrid-control `a7bb967` (0.23.0), 200 replicates a world on a fresh seed. **It passes
both criteria.** The gate: the stop removes failures beyond a same-rate random stop in three worlds,
each also at 0.05/9: the mediator turned parent and the latent-driven collider (200 of 222 and 200
of 216 failures removed, no sound claim refused, p 1e-89 and 6e-96), and the persistent confounder
(4 of 5, p 5e-9, on a stop rate of 0.010). The size: the contrast rejects 0.019 [0.013, 0.027] of
the true graph's 1600 panels at 0.05, none void. The omitted promotion drawn afresh is not stopped,
as the design expected: its contrast rejects on 0.995 of the wrong graph's panels, but prices a cost
of 0.0014 against a margin of 0.0084, and its failures (0.795) are the tube's. Read as the stop
alone at any cost, the contrast passes there too (158 of 159 removed, 41 of 241 sound refused). Not
a criterion, and not in the pooled size: under the persistent confounder the true graph's contrast
rejects 0.155 [0.108, 0.213] of its panels at 0.05. The logger check's flag, read on the same
panels, passes in no world. See `results/track_q_v3.md`.

**Dither persistence** (`causaldyn_bench.dither_persistence`, `just dither-persistence`) measures
that caveat. It reads the true graph's contrast in the persistent-confounder world with the
promotion's persistence set to 0, 0.5, 0.8 and 0.95, 200 panels each, and the wrong graph's
contrast where version 3's gate passed, 50 panels a world. The panels are 400 units by 12 periods
under `rk4` at 64-bit, on a new seed, and the same for each library. It was not pre-registered,
and version 3's records do not move. Up to causal-hybrid-control 1.3.1 the check's instrumented
drift held none of the adjustment set's push, so a promotion that persists, and so leans on the
state, made the two fits estimate two drifts (`scripts/dither_persistence_lean.mac`). On 1.3.1
(`6ceb884`) the true graph's contrast rejects 0.000, 0.000, 0.085 [0.050, 0.133] and
0.265 [0.205, 0.332] at 0.05 at the four persistences. With that push held (`0cc1407`, not yet
released) it rejects 0.035, 0.010, 0.040 and 0.030, at most the level, and 0.06 to 0.09 at 0.1.
The power stays 1.000 on the mediator and the collider and rises from 0.80 to 0.92 on the omitted
promotion. See `results/dither_persistence.md`.

**Track Q, the graph's own independences** (`causaldyn_bench.graph_independence`,
`just track-q-independences`) tests what each graph asserts. On version 3's 200 fitted panels a
world, `CausalGraph.d_separated` lists the conditional independences a graph asserts among the
columns at two adjacent periods, and `gcm_test` tests each, Holm over the list. The statements the
wrong graph asserts and the world breaks are rejected on every panel in six worlds (chase, sticky,
confounder AR, both colliders, non-ancestor), four of them beyond the logger check's and the
dither contrast's. There are none in the omitted promotion drawn afresh, the log-only blind spot,
or in the mediator turned parent, an orientation within one Markov equivalence class. The size, a
world's own graph declared, is 0.053 [0.043, 0.065] over 1800 panels. The four worlds are those
whose plans fail at about the control's rate, and read as Track Q's stop, the test beats a random
stop only where the dither contrast already does (collider latent). Track Q's true graph is
rejected at about the size in seven worlds and on every panel in sticky and confounder AR, where
no graph over the columns states the world. By construction, the worlds are CHC's. See
`results/track_q_independences.md`.

**Track R** (`causaldyn_bench.track_r`; `just track-r-fetch`, `track-r-day`, `track-r-check`)
prices rides on a plant the project did not write: FleetPy (Engelhardt et al., TUM-VT, MIT licence)
at a pinned commit, on its Manhattan case study's network and demand (Engelhardt and Dandl 2025,
Zenodo 10.5281/zenodo.15187906, CC BY 4.0), which `scripts/fleetpy/fetch.py` downloads and checks
against the MD5 Zenodo publishes; neither is copied here. Its label is "third-party fleet, network
and demand; bench-written price response": the case study's demand holds no price response, so a
rider takes an offer up to a lognormal multiple of the trip's list fare, whose median each world
draws per zone. FleetPy's immediate-offer pooling operator serves the day, and the lever is a fare
factor per origin zone, of eight, and per 15-minute period, on [0.6, 2]. FleetPy has no
driver-supply model and the plant does not rebalance, so the track scores a price, not a driver
incentive. FleetPy runs in its own environment, `scripts/fleetpy.txt`, never in this lock:
`scripts/fleetpy/` is its side, one simulated day a process, and `causaldyn_bench.track_r.panel`
reads the days' records into the library's panel. An arm from outside enters as a `(96, 8)` array
of factors saved by `numpy.save` and run as the policy `{"kind": "schedule", "path": FILE}`.

The case study holds 8 days, 2018-11-11 to 2018-11-18, of 185 181 to 257 593 requests each, and
for each day 20 samples: 4 draws at each of 5, 10, 20, 50 and 75 % of its requests, the 5 % samples
of 9 259 to 12 880. On 2018-11-12's first 5 % sample, 10 700 requests, at 80 vehicles and the list
fare, the five plug-in checks of `scripts/fleetpy/check_day.py` hold as they did on 2026-10-04, to
the same numbers: 4600 riders paying 3 411 893 cents, the largest `|z|` over the zones 1.75. That
day took 27 s on one core and 2.2 GiB of resident memory at its peak, 2.4 GiB charged to its memory
scope: a sizing figure, taken beside other jobs, not a speed claim (`results/track_r/plant.json`).

**The arms** (`causaldyn_bench.track_r.arms`, `.chc_arm`). A world's logging days run under the
dithered logger; from them alone each arm sets a scored day, another 5 % sample of a logged date
with riders of its own, and the scored day then runs once under every arm on the same riders.
`status_quo` is the surge rule and `list_fare` holds factor 1. `predictive` regresses each zone and
period's accepted riders on the factor by least squares, the logger's draws unread; `naive_causal`
regresses them on the logger's draw, each cell alone. Both plan each cell on its own line, with one
multiplier for the day's guardrail. `reference` knows the riders' law and prices each zone at its
static revenue peak, 0.74789 times its median (`scripts/track_r_peak.mac`); it ignores the fleet.
The CHC arm fits one response over every cell by two-stage least squares on the logger's draws:
each zone's accepted share answers its own factor and the fleet's request-weighted price level, now
and a period before. It plans with the library's economic planner under the box and the guardrail,
and plays the plan only where the planner's certificate says `certified`; otherwise it plays the
status quo, and the run counts it. The five arms that are not CHC were frozen with their code on
2026-12-10, before any scored day ran: `results/track_r/arms_frozen.json` records their files'
SHA-256, and a test holds the files to it. No exact oracle exists, so the scored quantity is a paired
difference of revenue between two arms on the same world and day. Beside it
`causaldyn_bench.track_r.score` prints the informed reference, labelled `reference`, and each day's
best arm among those that meet the guardrail, labelled `best-of-arms`, and counts each arm's days
more than a point under the status quo's accepted share. `just track-r-campaign` runs a set of
worlds' logging days, plans, arms' days and score, resumably: world 0 is the development world,
900 to 907 are the pilot's, and a scored run draws its worlds from 1000 to 2999.

**Deviation, 2026-12-10.** On 2026-12-09 the decision could not be stated in
causal-hybrid-control's public API (1.6.0, and its main of that day), and the track stopped before
its arms. Every planner that fits a channel and certifies a plan minimised a set-point quadratic,
with no term linear in an outcome or the product of a lever and an outcome, which revenue is: the
factor times the list fare times the riders. No constraint bounded a sum of outcomes over the day,
which the guardrail is, and a target set far above reach peaks on the box's faces, where a zone's
revenue under the riders' law peaks inside the box. The library's experimental `chc.economic`
(causal-hybrid-control PR #102, not merged on 2026-12-10; its ADR 0179) states the decision: the
revenue as a `BilinearValue`, the fitted response as an `AffineResponse`, the guardrail as an
`OutcomeSum` with a lower side only, and `economic_plan`, which certifies the value's concavity and a
gap and refuses a value that is not concave. The arms above are built on it, and the CHC arm's
tests need that module.

**The pilot and the pre-registration (stage E and F), 2026-12-10.** Worlds 900 to 907, 16 logging
and 16 scored days each, all six arms (`results/track_r/pilot/score.md`): CHC earned 22.1 delta a
day over the status quo, delta being 1 % of the status quo's mean revenue a day; `predictive`
earned 2.1 delta more than CHC; CHC earned 5.2 delta more than `naive_causal`; no arm failed the
guardrail. These means sized nothing. `causaldyn_bench.track_r.power` sizes each hypothesis from
the SD of the world differences alone, a world being the unit, since its days share its log. With
16 scored days, CHC against the status quo needed 1010 worlds where the 820 core-hour cap buys
950, so K2 fired (`results/track_r/pilot/power.md`). The one redesign it allows plays sample 3 of
each date only, 8 days a world: the variance is between worlds, and 1032 worlds fit in 509
core-hours (`results/track_r/pilot/eight-days/power.md`). `results/track_r/preregistration.md`
fixes the run: worlds 1000 to 2031, three hypotheses in sequence read by Hall's reader at one look
(`causaldyn_bench.track_r.verdicts`), and the expectation that CHC loses to `predictive`.
`results/track_r/pilot/verdicts.md` is the pilot read by that reader.

**Track N** (`causaldyn_bench.fold_design`) is the only track that varies nothing but the
cross-fitting split, and its result is an ordering whose useful half is negative. On `C_12` with two
clusters, over 120 draws: the variance-optimal design **ties** the graph-blind split that keeps units
intact, while the two splits a practitioner reaches for first cost **+37%** MSE (contiguous graph
blocks) and **+66%** (Emmenegger-style neighbour exclusion). One number explains all three — the
fraction of edges left inside a fold: `0.50` designed, `0.46` random units, `0.83` contiguous.

<!-- record:track-n -->
The leaderboard (`results/leaderboard.md`, 120 draws per seed at `g = 2`, 20 frozen seeds) ranks
`random rows` first on both coefficients, `0.8800 [0.8395, 0.9207]` direct and
`0.9330 [0.9147, 0.9505]` spillover, and puts the designed split at `0.9295 [0.8849, 0.9767]` and
`0.9895 [0.9655, 1.0141]` against random units' `1.0000`. Designed less random units, seed by seed:
`−0.0705 [−0.1151, −0.0233]` direct, ahead, and `−0.0105 [−0.0345, 0.0141]` spillover, a tie.
<!-- /record:track-n -->

At one seed those rows were a tie, as the module says of its own 120 draws: they do "NOT resolve
designed against random units" (`causaldyn_bench.fold_design.track_fold_design`). Twenty seeds
resolve the direct coefficient for the designed split and leave spillover a tie. Nor is
fold design worth doing everywhere: of the three topologies the law forecasts, on two the module's
honest answer is "it is not" (`causaldyn_bench.fold_design`).

The law also forecasts *where* it matters, and paired bootstrap intervals (`just paper-2`) say the
forecast holds: its mass ratio designed/contiguous is `0.720` on the cycle, `0.974` on a `3×4` torus
and `0.966` on a random cubic graph, and each of those lands **inside** the 95% interval of the
realised MSE ratio on both coefficients — six cells for six. And the whole effect is `O(1/g)` in the
number of independent clusters (`1.370, 1.139, 1.083, 1.047` across `g = 2, 4, 8, 20`), so fold
design is a **small-cluster-count** instrument — a handful of cities, not twenty replicas. The
intervals put a boundary on that: at 120 draws the contiguous cost separates from the baseline only
at `g = 2`, and the exclusion cost only up to `g = 8`, so past a handful of clusters a bad split is
not merely cheap but undetectable. Neighbour exclusion is worse than every alternative where it runs
and cannot run at all at `K = 2` on either denser graph: its hop-1 neighbourhood covers the training
fold. Buying validity by discarding data needs a split that is already graph-aware — the design it
was meant to replace.

**Track M** (`causaldyn_bench.allocation`) scores the MMM case study as a 2×2 in *identified?* ×
*forward-looking?*: the CHC schedule, the **same identified fit spent on this week alone**, an equal
split, and a whole-horizon plan fitted observationally — all at matched budget, all audited on the
true plant. The result is not the one the track was built to show. Over eight seeds
(`allocation_report()`, float32, causal-hybrid-control 0.23.0; docstring only: the table is in
`causaldyn_bench.allocation`'s docstring and in no result file), mean lift over doing nothing:
`CHC-adjusted 49.26`, `myopic-greedy 48.31`, `equal-split 45.98`, `naive-MMM 35.46`. Adjusting for
the season is worth **+13.8 and wins 8 of 8**; looking past this week is worth **+0.95**, positive
at every seed but small, `+0.25…+1.54`, under 3.3% of the CHC schedule's lift at each. The CHC
schedule and the myopic rule each beat the equal split at 8 of 8. These numbers replace a run
recorded before causal-hybrid-control 0.15 (`46.43`, `46.11`, `44.09`, `36.49`), where the
horizon's `+0.3` changed sign across the seeds; the library's fit and planner have changed since,
and the difference was not traced to one change. The leaderboard reads the track against an
optimum: an arm's regret is the summed sales of the best schedule at the arm's own total spend less
its own. The audited sales are concave in the schedule (every RK4 stage weight is positive,
`scripts/mmm_rk4_weights.mac`), so each best schedule is certified by its Frank-Wolfe gap
(`causaldyn_bench.allocation.best_schedule`). The board prints the lift it read before beside the
regret for one release: the confounded arm's under-investment is in that lift, while its regret
prices its allocation alone.

And the design that makes the horizon pay is one line, which is what makes the small gain above a
measurement rather than an absence. A myopic rule loses when the carryover ordering **contradicts** the immediate one — not
merely because carryover exists. On the shipped plant `β_c/θ_c` ranks the channels `(1.29, 1.50,
1.60)` against `γ_c`'s `(0.50, 0.20, 0.35)`: the two disagree about the top channel but *agree about
which to drop*, and dropping it is most of the available gain. Re-parameterise so the best immediate
channel is the worst carryover channel — `β/θ` of `(0.10, 8.00, 1.60)` at unchanged `γ`, so the
myopic ordering is untouched by construction — and the CHC schedule wins **8 of 8** by `2.29…2.86`
(`+8.1%`; `1.20…3.79` and `+9.5%` before 0.15). The equal split then catches the optimiser, at
`+0.22…+0.85`, because concentration has become the error: the myopic rule loses to it at 8 of 8.

**Track M v2** (`causaldyn_bench.endogenous_mmm`) is the media-mix world CHC did not write:
Heusch's (2026b) generator, written clean-room from his paper (CC-BY-4.0; his code carries no
licence and none of it was read), where spend follows the business. A quarterly budget follows
sales, spend rises ahead of promotions, television bursts before Christmas, and paid shopping is bid
up after good weeks, while every parameter is known. Its tests hold his reference instance's
reported returns, shares and spend in distribution over 40 histories, and each media effect to
`chc.response`'s `Channel`. The first thing it scores is `chc.lift` (`just track-m2-lift`,
`causaldyn_bench.lift_calibration`): his (2026a) four go-dark tests of paid shopping, with noise of
a percent of mean weekly sales in each group, on a fresh world each history. Over 500 histories the
retention's 95% profile interval covered the truth in **0.954** (Clopper-Pearson 0.932-0.971), the
gate being 0.95 ± 0.02; the scale's in 0.976 and the coefficient's in 0.978, the scale's mostly
open upward, since his tests bend the curve little. The kill is measured, not argued: at three
times the noise the retention still covers, 0.958, but 15% of its intervals close, against 81% at
his; at ten times it under-covers, 0.878, and 4 fits of 500 raise rather than converge. On Meta at
his noise the retention covers 0.918 (0.890-0.941), under the nominal; on television, 0.958. By
construction the world is a reading of his paper. See `results/track_m2_lift.md`.

Its second score is the decision (`just track-m2-budgets`, `causaldyn_bench.budget_regret`,
pre-registered in that module's docstring before any scored world ran): a quarter's budget over his
channels, each world's channels drawn from the hull of his table, and each arm's regret per euro
against the best plan in the box, carryover included. Over 200 drawn worlds CHC, reading each
channel from its own four go-dark tests and planning with `chc.allocation`, loses **0.050** per euro
[0.038, 0.062], PyMC-Marketing 1.2.0 with the same tests as lift measurements and its own optimiser
**0.048** [0.038, 0.058], the status quo 0.209, the equal split 0.218, the fit to the history alone
0.220 and the myopic plan 0.075. CHC beats every arm but PyMC-Marketing, each paired interval under
nought; against PyMC-Marketing it ties, **+0.002** [-0.011, +0.015], lower in 79 worlds and higher
in 78. The pre-registered gate, CHC below PyMC-Marketing, is not met, as predicted. On his reference
instance, whose best plan is a corner, the myopic plan and PyMC-Marketing both beat CHC. In 554 of
the 600 drawn channels the tests left the curve's bend unread. See `results/track_m2_budgets.md`.

Its third score is the check of an observational channel (`just track-m2-check`,
`causaldyn_bench.observational_check`, pre-registered in that module's docstring):
`chc.lift.check_observational` reads the channel his realistic specification fits to the history
against the four go-dark tests of it, an F test of whether the tests' gaps could be its own and the
factor of its predicted lift they read. Over 500 histories on paid shopping the F rejected the truth
in **0.054** [0.036, 0.078], the factor's interval covered 1 in 0.938 and the observational
channel's noise-free factor in 0.939, and the F rejected the observational channel in **0.998**:
the pre-registered gate, the truth rejected in at most 0.07, both intervals covering in at least
0.93 and the observational channel rejected in at least 0.90, is met. The pilot's F looked
conservative, 0.030 of 100; over 500 it holds its level. The tests read a median factor of 0.505 of
the observational channel's lift on paid shopping, a median least Γ of 2.75 at an effect-scale gap
of 1, and of 0.181 on Meta, a Γ of 7.82: the history alone overstates the two about two- and
fivefold. It reads no television in 430 of 500 histories. See `results/track_m2_check.md`.

Its fourth score is where a lift test runs (`just track-m2-geo`, `causaldyn_bench.geo_selection`,
pre-registered in that module's docstring): a panel of 40 geos over his market, whose spend per
head on paid shopping differs, so a set of heavy spenders reads the curve's bend and a set of light
ones little more than its slope. Each arm picks a set holding a tenth of the population for his
four go-dark tests, read against a synthetic control of the other geos, and the quarter is planned
on the channel the tests fit. The regret arm picks the set whose test
`chc.allocation.decision_weight` expects to leave the plan the least regret, its noise read on a
pre-period window apart from the one the expectation reads. Over 500 worlds its plan loses
**0.0050** per euro [0.0037, 0.0062], against **0.0143** for Abadie and Zhao's representative set,
0.0164 for the set the synthetic control fits best, 0.0241 for a random set and 0.0289 for the
heaviest spenders; paired, -0.0094 [-0.0128, -0.0059] against Abadie-Zhao's and -0.0191 [-0.0246,
-0.0136] against random. It took Abadie-Zhao's set in 1% of worlds, and its tests' readings stayed
within the placebo's band as often as a random set's, +0.004 [-0.004, +0.012]: the pre-registered
gate is met and its kill does not fire. The regret it expected its tests to leave, 0.0028 per euro,
under-states the 0.0050 they left. By construction the panel is this track's generator, not
Heusch's. See `results/track_m2_geo.md`.

Its fifth score is the curve's family (`just track-m2-families`, `causaldyn_bench.family_regret`,
pre-registered in that module's docstring): the decision again, on worlds whose channels all follow
one of six curves, tanh, the exponential and Michaelis-Menten, concave from zero, and Hill, Weibull
and the logistic, S-shaped, each family on the same 100 seeds. Each channel's four go-dark tests are
fitted under all six. One arm plans on each channel's least-AIC family; the robust arm keeps every
family the tests cannot tell from the best and plans the split whose worst regret over them is
least, `chc.allocation.minimax_allocate`. Both do worst on the logistic worlds, the robust plan at
**0.389** per euro [0.308, 0.469] and AIC's at **0.370** [0.292, 0.448]; robust less AIC **+0.019**
[-0.009, +0.055], bootstrapped over the seeds. The pre-registered gate, the robust plan's worst below
AIC's, is not met; it was predicted met, narrowly. The robust plan's mean is above AIC's on all six
families, and below the status quo's on all six, each of those intervals under nought. Not
predicted: his tanh, planned whatever the world's curve, has the lowest mean of the arms on five
families of six, the S-shaped Hill (0.126 against AIC's 0.206) and Weibull (0.229 against 0.302)
among them; only on the logistic does AIC's choice do better (0.370 against 0.583). The run's first
launch stopped before any score was written, on a degenerate S-shaped reading the hedge's linear
program could not take; the library now builds that program in units of the largest best return,
and the run was launched again whole. See `results/track_m2_families.md`.

Its sixth score places CHC among the tools (`just track-m2-external`,
`causaldyn_bench.external_arms`, pre-registered in that module's docstring): Google's Meridian
2.1.0 and Meta's Robyn 3.12.1 plan the budgets run's quarter on its worlds, each fitted outside the
bench from the same export with the go-dark tests as its calibration, and each planning with its
own optimiser. Over the 200 drawn worlds Meridian loses **0.120** per euro [0.108, 0.131], and over
the first 100 Robyn **0.243** [0.196, 0.289]. CHC beats both, by -0.070 [-0.086, -0.054] and
-0.182 [-0.229, -0.134], and so does PyMC-Marketing, by -0.072 [-0.085, -0.058] and -0.191 [-0.238,
-0.145]: each as predicted. Meridian beats the status quo, -0.090 [-0.104, -0.075]; Robyn loses to
it, +0.046 [+0.012, +0.080], higher in 55 of 100 worlds, where a tie was predicted. Meridian's plans
keep inside the box where the best plan goes to its edges, 24 of 600 channel-plans on a bound
against the oracle's 347, and 199 of them were moved into the box by at most 0.00032 of a week's
budget. Robyn's own convergence check passed NRMSE in 54 of its fits and DECOMP.RSSD and MAPE in
none. On his reference instance Meridian loses 0.087, above CHC's 0.028 and PyMC-Marketing's
0.012. By construction two tools count less of a plan's carryover than the oracle scores:
Meridian's optimiser nothing the quarter's spend returns after it, Robyn's plan one steady week
whose carryover is the window's mean. See `results/track_m2_external.md`.

**Track K** (`causaldyn_bench.delay_identification`) is the only track whose payoff is
*discontinuous*. Every other board scores a cost gap; here the closed loop is `x' = -K·x(t − τ)`,
whose exact boundary is `K·τ = π/2`, so getting the delay wrong enough is a Hopf bifurcation rather
than a worse number. It also scores something no other track does — the **argmax** of an effect. The
confounder acts at 0.6 s while the incentive acts at 1.0 s, so an unadjusted impulse response peaks
on the *confounder's* lag: the estimate is wrong about **when**, not about how much.

The three tiers are the result. Ignoring the delay diverges (regret `18953`, gain `3.10` = 1.97× past
`π/2`); estimating it *badly* still stabilises and pays `0.68`, because the stabilising set in delay
space is a **half-line** — under-estimating survives down to `2/(πe) = 0.234`, and `0.6/1.0` is well
inside it; adjusting reaches `0.016`, and sub-grid refinement `0.0067` at seed 0 (`0.0031` over
the leaderboard's 20 frozen seeds). Note the two ratios at seed 0: a 4×
smaller delay error buys a **42×** smaller regret. Cross-correlation and an *unadjusted* local
projection are carried as separate rows and score identically — they are the same argmax, so the
board's gap is adjustment, not the estimator family. This track is not allowed to flatter CHC by
comparing its adjusted estimator against a weaker unadjusted one.

The track also states the limit of its own claim. Aggregated over one observation stride the
incentive splits 2:1 across lags 3 and 4 while the confounder lands wholly in lag 2, so the peak
relocates iff `σ_η² < 1.5·|c·κ|·σ_z²/|b| − κ²·σ_z²` — `σ_η = 1.4697` here, bracketed by measurement
in `[1.45, 1.50]`, and the 2:1 split is visible in the fitted response (`0.168` at lag 3, `0.085` at
lag 4). So **enough exploration in the logging policy recovers the delay with no adjustment at all**.
The failure is a property of a thin log, not of cross-correlation; the shipped `σ_η = 0.5` sits
deliberately below the threshold.

Track I is the odd one out on purpose: it scores a **modelling assumption**, not a method. The
confounder is absent from the log, so nothing can be estimated better; the board carries a
deliberately under-assumed and a deliberately over-assumed `Γ` beside the calibrated one, and the
score is non-monotone in `Γ`. "More pessimism is better" is a claim this track exists to refute.

Track D bundles the CHC oracle-regret tasks (pricing / inventory / support-shift) **and** an
**adaptive-CV-compute** task (`adaptive_cv`): split a shared GPU budget across video streams under
known, bursty arrivals and heterogeneous priorities. A priority-blind, load-proportional myopic split
crowds out critical streams; the constrained CHC-MPC plans over the known dynamics.

<!-- record:adaptive-cv -->
On the board, a single instance because the task draws nothing, CHC-MPC's regret is `1.0713`,
myopic's `167.0889` and uniform's `331.4637`, against the exact optimum: the cheapest plan of the
mixed-integer programme that states the queue (`AdaptiveCVTask.exact_plan`), whose linear
relaxation, early drops allowed, reaches the same cost, so early drops do not pay. The oracle it
replaced was the same MPC run for three times the steps, and CHC-MPC read `0.0000` against it: the
longer run found no better plan, and the optimum lies `1.0713` below both.
<!-- /record:adaptive-cv -->

**Track D-planner** (`causaldyn_bench.shooting`) exists to let CHC lose. Cross-entropy-method
planning needs no adjoint, no Jacobian and no differentiable model — only rollout evaluations —
so crossing it with the gradient planner over three models (true plant / learned hybrid /
physics-only) separates what the library's adjoint machinery is worth from what *learning the
residual* is worth. It is not close, and not in the flattering direction for the adjoint: mean
regret on the true plant over the leaderboard's 20 frozen seeds is `plant/gradient` 0,
`hybrid/gradient` 0.0013, `plant/cem` 0.0018, `hybrid/cem` 0.0031, against `known_only/*` at
**1.72**. The model axis is ~950× the planner axis, and the sampling planner with full knowledge
of the plant is worse than the gradient planner on a learned model, by 0.0005 (at seed 0 it was
the better of the two, 0.0021 against 0.0029). The defensible claim is therefore about
identification and the learned residual, not about the solver.

Design rule: to be honest about the win, **never** claim "best model" — claim the decision under a stated
budget. The value is Tracks B–D.

<!-- record:track-a -->
Track A is scored on 2000 fresh transitions per seed that no model was fitted to
(`causaldyn_bench.tracks.track_a_onestep`); the in-sample score it replaced, which read fit, is
printed beside it for this release. Over the 20 frozen seeds, held-out RMSE, lowest first:
hybrid-CHC `0.0036 [0.0024, 0.0050]` (in-sample `0.0008`), dlm `0.0417 [0.0407, 0.0426]` (in-sample
`0.0417`), tree-surrogate `0.0580 [0.0558, 0.0601]` (in-sample `0.0312`), known-only
`0.0668 [0.0656, 0.0680]` (in-sample `0.0666`). In-sample the tree read second; held out it falls
behind the DLM, which is the track's baseline. No winner was stated for it in advance.
<!-- /record:track-a -->

## Run

```bash
uv sync --extra trees --extra gym        # tree baselines for A/B, Gymnasium for Tracks J, O and P
uv run python -m causaldyn_bench         # print the leaderboard of one run at seed 0
just leaderboard-seed 1                  # one frozen seed -> results/leaderboard_runs/seed-1.json
just leaderboard-once                    # Track L on its own seeds and the single instances
just leaderboard-render                  # the frozen-seed board -> results/leaderboard.{md,json}
uv run pytest                            # smoke tests
just check                               # the ladder ci.yml runs: format, lint, tests
just track-h                             # Track H over 30 markets -> results/track_h_markets_v4{,_x64}.{md,json}
just precision                           # float32 against x64 on one pinned instance -> results/precision.{md,json}
just track-l                             # Track L against DCBO -> results/track_l.{md,json}
just track-o                             # Track O, OPE coverage -> results/track_o_v2.{md,json}
just track-p                             # Track P, drift false alarms -> results/track_p_v2.{md,json}
just track-q                             # Track Q, graph errors -> results/track_q.{md,json}
just track-q-v3                          # Track Q v3, the dither stop -> results/track_q_v3.{md,json}
just track-q-independences               # Track Q, the graph's independences -> results/track_q_independences.{md,json}
just dither-persistence fixed            # the dither contrast under persistence -> results/dither_persistence/
just track-m2-lift                       # Track M v2, lift intervals -> results/track_m2_lift.{md,json}
just track-m2-budgets-pilot              # Track M v2, budgets, the pilot -> results/track_m2_budgets_pilot.{md,json}
just track-m2-budgets                    # Track M v2, budgets, pre-registered -> results/track_m2_budgets.{md,json}
just track-m2-check-pilot                # Track M v2, observational check, the pilot -> results/track_m2_check_pilot.{md,json}
just track-m2-check                      # Track M v2, observational check, pre-registered -> results/track_m2_check.{md,json}
just track-m2-geo-pilot                  # Track M v2, geo selection, the pilot -> results/track_m2_geo_pilot.{md,json}
just track-m2-geo                        # Track M v2, geo selection, pre-registered -> results/track_m2_geo.{md,json}
just track-m2-families-pilot             # Track M v2, curve families, the pilot -> results/track_m2_families_pilot.{md,json}
just track-m2-families                   # Track M v2, curve families, pre-registered -> results/track_m2_families.{md,json}
just track-m2-external-pilot genre       # Track M v2, external arms, the pilot -> results/track_m2_external_pilot_genre.{md,json}
just track-m2-external                   # Track M v2, external arms, pre-registered -> results/track_m2_external.{md,json}
```

Every recipe runs on the CPU, the device the committed results came from; a GPU reproduces them to
rounding, not bit for bit. Track M v2's arms fitted outside the bench are tied to their worlds by a
digest of the worlds' exact bits, which were exported on x86 without AVX-512: where numpy runs its
AVX-512 kernels for float64 `exp`, `log` and `tanh`, the last bits differ (CI's faster runners), and
the scoring refuses those records rather than score them on other worlds. `just sync` adds JAX's build for this machine's accelerator, CUDA 13 or
12 as `nvidia-smi` reports the driver, and `just test` runs the tests on it. The accelerator
extras, `cuda13`, `cuda12`, `cuda13-local`, `cuda12-local`, `rocm7-local`, `tpu` and `oneapi`, are
the library's, which are JAX's. Python 3.11–3.15, the free-threaded 3.14t and 3.15t included.

Every file under `results/` has a row in [`docs/results-manifest.csv`](docs/results-manifest.csv):
the command that wrote it, the bench commit, the library version, the precision, the machine class,
and whether it is frozen, current or superseded. [`docs/results-policy.md`](docs/results-policy.md)
says when a result is re-run; `just push` runs `just check` and the record's tests before it pushes.

### Scorecard families

The scorecard (`causaldyn_bench.scorecard`) scores every arm on families of worlds whose truth is
known. Each family draws its worlds from seed blocks and streams of its own
(`causaldyn_bench.scorecard.seeds`), states what an arm reads, and holds the truth an arm's plan and
reading are scored against.

| family | module | what it stresses | environments | truth beyond the best plan and the returns |
|---|---|---|---|---|
| 0 | `track_m2` | Track M v2 itself | drawn, reference | |
| 1 | `drift` | each channel's effect drifts; in cpm its cost per thousand impressions moves instead, a log-AR(1) about a seasonal mean (`causaldyn_bench.scorecard.cpm`), the response reads the impressions the spend buys, and the export carries them beside the spend; as under the other laws, the best plan reads the prices the law expects and the realised ones are scored in hindsight | walk, trend, step, season, revert, static, cpm | |
| 2 | `confounded` | spend follows a sentiment no arm observes; in search-demand only paid shopping's does, and every arm reads a query volume that television raises | kappa-0.5, kappa-1, kappa-2, search-demand | search-demand: each channel's return with the queries held |
| 3 | `collinear` | two channels' spend moves together | r-0.9, r-0.97, r-0.99 | |
| 4 | `s_curves` | every curve is S-shaped | hill-2, weibull-2, logistic-4 | |
| 5 | `performance` | spend follows last week's sales | rho-0, rho-0.3, rho-0.6 | |
| 6 | `outside` | every curve changes outside the range the history shows | cliff, saturation, both | |
| 7 | `short` | an arm reads only the last weeks of the history | L-52, L-78, L-104 | |
| 8 | `geo` | ten geos, planned and tested geo by geo | policy-0, policy-0.5 | the lift of the switchback test of TV each world carries |
| 9 | `spillover` | family 8, each geo's media lifting its neighbours | spillover-0.2, spillover-0.5 | as family 8 |
| 10 | `few_geos` | family 8 at three, eight and fifty geos | geos-3, geos-8, geos-50 | as family 8 |
| 11 | | withdrawn: no world is drawn from its block | | |
| 12 | `meridian` | Meridian's home ground | priors | |
| 13 | `pymc_marketing` | PyMC-Marketing's home ground | priors | |
| 14 | `robyn` | Robyn's home ground | genre | |
| 15 | `simmmulator` | siMMMulator's own worlds | demo | |
| 16 | | withdrawn: no world is drawn from its block | | |
| 17 | `twins` | a line whose slope drifts and a fixed S-curve over one history: a ridge's held-out score reads them alike on 89 of 100 pilot worlds (93 at a spread of 0.02), a go-dark test on each of 20, and each twin's best plan costs the other more than 0.05 a euro | curve, line | |
| 18 | `long_term` | a brand measure every arm reads, through which nothing lasts in sales | unread, unbuilt | each channel's long-term share, 0 |
| 19 | `flat` | one channel's spend never moves | flat-pla, flat-meta, flat-tv | |
| 20 | `promotions` | promotions follow television's bursts; the price is a lever | independent, tv-0.5, tv-0.8 | the price's contribution against a stated level |
| 21 | `mmm_framework` | mmm-framework 1.5.0's own worlds, its two shipped data sets and 26 its generator drew once, read from files and drawn from no seed of the bench's: a rival's worlds, written to test its own model | national, geo; the generator's 26 by name | each channel's contribution and ROAS as the tool's truth files state them, and no curve: an arm's reading is scored, not a plan |

Family 21 holds mmm-framework's two shipped data sets unchanged, with their Apache-2.0 notice
(`src/causaldyn_bench/scorecard/mmm_framework_worlds/NOTICE`), and reads a file only by its
SHA-256. `python -m causaldyn_bench.scorecard.mmm_framework` writes its pilot,
`results/mmm_framework_pilot.{md,json}`: the bench's least-squares arm on both sets and, beside it,
the tool's own fit as its README's example fits a model (`scripts/mmm_framework_arm.py`, records in
`results/mmm_framework_fits/`), each channel's contribution and ROAS against the stated ones. On the
national set the stated ROAS is not read on the file's spend: the spend it is read on is 0.80 to
0.90 of the file's, by channel, so the contribution is the reading that needs no denominator.

The tool's other worlds come from its generator, which the bench ran once as a black box, offline
and in an environment of its own, by the call its docstrings document (`generate_mff(name)` at each
world's default seed and length; `scripts/mmm_framework_markets.py`). The files it wrote are kept
unchanged with their notice and a manifest of their SHA-256s
(`src/causaldyn_bench/scorecard/mmm_framework_markets/`, 1.68 MB). The tool's pages count sixteen
stress worlds but none of its wheel's documents names them, so the family holds every world of the
generator's registry it can read, 26; `aurora_kitchen_sink`, which the generator refuses to draw
outside the tool's repository, and `geo_product`, whose file fills the product dimension, are not
read. `python -m causaldyn_bench.scorecard.mmm_framework --markets` writes their pilot,
`results/mmm_framework_markets.{md,json}`: the bench's arm and the tool's own fit on every one.

`python -m causaldyn_bench.scorecard.lift_inputs DIRECTORY` writes each export's lift tests beside
it as the files a tool calibrates on: PyMC-Marketing's lift table with each test's date, the tests
of several geos as experiments' records, and the dark weeks and the cooldown in a sidecar with the
export's digest (`causaldyn_bench.scorecard.lift_inputs`).

A world of the geo families, 8 to 10, exported at version 4 (`observe(world, k,
version=UNIVERSES)`, `causaldyn_bench.scorecard.observe`) also holds each channel's universe at the
rung: the KPI and the spend of every geo in the world that channel's tests ran in, so a reader of
another method reads each test on the panel it ran in. Each test read again on its universe by the
ladder's own reading is the export's row to the last bit. Exports at versions 2 and 3 are as they
were, and a version-4 export gives their digests. Each such world also carries a switchback test of
TV, the channel bought nationally (`causaldyn_bench.scorecard.switchback`): TV off in every geo in
six of the history's last twelve blocks of eight weeks, their order drawn uniformly. The version-4
export holds its design and the KPI and spend of the universe it ran in, the same at every rung,
and the family's truth holds its lift: what the weeks on raised the KPI over TV off through the
whole test, carry-out included. It also holds the lift a week on as a reader with a washout of half
a block reads it: the mean of that lift over the weeks on such a reading keeps, every week of a
block on but the first four of the first block and of a block after a switch. Its order and its noise come from further indices of the family's
stream of tests that nothing else reads, so no world, test, quarter or truth drawn before it moves.

A geo world's ladder runs each channel's tests from weeks 20, 44, 68 and 92. A caller may opt in to
another schedule, `observe(world, k, starts=LATE_STARTS)` (`causaldyn_bench.scorecard.ladder`):
weeks 32, 52, 72 and 92, so the first test has 31 weeks of history before it, room for a reader
that needs 30, as a time-based regression's placebo windows do. The tests and their universes
move with the schedule; the world, its quarter and its truth do not, and without the option every
export is as it was. A schedule whose readings would not hold is refused.

A schedule, a spend in each week of the quarter on each cell or each channel, is scored by
`score_schedule(truth, schedule)` (`causaldyn_bench.scorecard.schedule`): its regret per euro of the
budget against the best schedule in the same box at the same budget, carryover in and out, on the
expected path and, where the quarter realised another, on the realised one against the best
schedule in hindsight. It also gives the best schedule's worth over the best plan's per euro, the
most a schedule gains over holding a rate. The best schedule is solved on cells that are concave and
not a line, and is kept only where its Frank-Wolfe gap certifies it to 1e-10 a euro; its closed form
where nothing carries is checked in Maxima (`scripts/schedule_kkt.mac`). The twins' and siMMMulator's
cells state no reach week by week, so their schedules are refused.

`just pymc-marketing-pilot` pilots PyMC-Marketing's arm at the version
`scripts/pymc_marketing_arm.txt` pins on the scorecard's version-2 exports at rung 4
(`causaldyn_bench.scorecard.pymc_marketing_pilot`, scored under causal-hybrid-control 1.2.0): its
national model on family 0's pilot, the budgets run's 60 worlds, and on family 13's 100, then its
geo model on families 8 and 10. An export holds every test, whichever way its sales moved, and
1.3.0's default likelihood, a Normal of the signed change, takes each: on family 0's and family 13's
160 worlds the records count 1 920 rows taken and none refused, and
`results/pymc_marketing_pilot.md` counts the geo worlds' rows beside them, with any pilot world not
fitted counted as not run. Family 0's 49 tests whose sales did not fall are the ones the budgets
run's version-1 export left out, which its 1.3.0 record
(`results/track_m2_budgets_pilot_pymc130.md`) counts as dropped.

`python -m causaldyn_bench.scorecard.variance` measures what the design removes of a comparison's
variance (`causaldyn_bench.scorecard.variance`): pairing the arms on the same worlds (common random
numbers) against an unpaired comparison, and control variates on the four covariates every world
record keeps, the slope fitted on pilot worlds and frozen, with a bootstrap interval on each share.
It writes the table, an environment and a pair of arms a row, at the end of Track M v2's committed
pilot reports (`results/track_m2_budgets_pilot.md`, `_pymc130`, and the external arms' two), and of
the scored budgets run's (`results/track_m2_budgets.md`), there by the slopes frozen on its pilot
beside the pilot's own shares. On the budgets pilot's drawn worlds pairing removes 0.63 [0.31, 0.83]
of the variance of CHC against PyMC-Marketing, and the control variates nothing more: -0.003
[-0.46, +0.19] once their slope is read on worlds it was not fitted on. Out of sample, on the scored
run's 200 drawn worlds, the slope frozen on the pilot adds variance, -0.081 [-0.157, -0.017], while
pairing removes 0.30 [0.09, 0.52] (`scripts/control_variates.mac` holds the closed forms the tests
check them against).

`causaldyn_bench.scorecard.refresh` reads an arm fitted again as weeks arrive. Its refresh swing
cuts one export to its first year and four more weeks at a time, six times, and has every cut plan
the world's one quarter: for each channel it reads the largest move of the mean return between
consecutive refits, on one window every cut holds, and the refits whose mean leaves the previous
fit's central 80 %; for the plans, each refit's regret per euro on the truth less the previous
fit's. Its rolling origin cuts a world whose effect holds still at the same seven lengths, each cut
a world with its own quarter and truth, and reads the same columns with the CRPS of each origin's
forecast of its quarter; on family 7 the window an arm reads rolls with the origin. Both read pilot
worlds and state what moved between refits, not a claim.

### Pre-registration

A scored run is pre-registered: its design, sample and reading are fixed in a file before its first
scored seed is drawn, and the file's SHA-256 is made public then, in a signed tag of this repository
whose message is the file's line as `sha256sum` prints it. The maintainer runs and pushes the
`git tag -s` command that `uv run python scripts/preregistration_tag.py FILE` prints; the script
creates and pushes nothing itself. `git tag -v NAME` checks the tag's signature, and
`git tag -l --format='%(contents:subject)' NAME | sha256sum -c` checks the file. Every scored report
prints the SHA-256 of the pre-registration its run declares, in its header and its JSON
(`causaldyn_bench.scorecard.report`), and is not written without it; a test reads every committed
scored report against its file, so a report whose file changed after its tag, or is gone, fails.

Tags exist for M2, M4 and M5. The tags name mixdyn commits that the public mixdyn repository does
not hold; the files' bytes are public, and CI job `preregistration-tags` re-checks them on every
push. `results/preregistration_tags.md` records each tag's signature, remote and hash checks.
**M3 has no public time-stamp before the run.** In mixdyn's words: "The repository was private
when the file was frozen and while the run ran (2026-11-17 to 2026-11-20). Nothing public shows
that the file was not changed after the results were known; the hash shows only that this file is
the one the run declared." The six geo verdicts rest on M3. GitHub's activity log of the then-private
repository, exported to `results/preregistration_m3_github_activity.json`, records the branch
holding the frozen file at 2026-11-17 20:22:16 UTC, 46 minutes before M3's instance was
provisioned; that log is readable by the repository's admins only.

### Reproducing a cell

```bash
scripts/reproduce.sh                     # the scorecard's committed cells, regenerated and compared
```

`scripts/reproduce.sh` regenerates the scorecard's committed cells
([`results/scorecard_reproduce.json`](results/scorecard_reproduce.json)) from their stored seeds:
family 0's first five pilot worlds of each environment at rungs 0, 1 and 2, scored through every arm
the bench runs (`causaldyn_bench.scorecard.reproduce`). Every number must be the committed one
within 1e-9, the bench's tie between two regrets, so a reproduction moves no verdict. The committed
cells and digests were recorded on causal-hybrid-control 0.23.0. Every export's digest must be the
committed one where the machine class and the versions of numpy, SciPy, JAX and the library are
those it was recorded under: a digest hashes a world's exact bits, which move with numpy's AVX-512
kernels, so the digests are kept by machine class, and printed rather than compared elsewhere. The
script exits 0 only where the cells reproduce. Outside the image it runs the status quo and the
equal split, and names each tool's arm it skipped and why: PyMC-Marketing, Meridian, Orbit and Robyn
each need an environment of their own, which the [`Containerfile`](Containerfile) builds, CPU only,
beside the bench's environment from `uv.lock`: the tools' Python environments from their pinned
files under `scripts/`, and Robyn's R library from `scripts/robyn_arm.lock.txt`, which compiles for
hours. `.github/workflows/image.yml` builds the image weekly and on demand, never on a push, and
publishes nothing.

The image is not published, so there is no digest to quote here. It bundles R and GPL-licensed R
packages, and to distribute it would carry their licences' duty to offer the sources; the
`Containerfile` and `image.yml` already let anyone build the same image. A digest is a build's own:
`image.yml`'s Digest step prints each weekly build's image ID and digest in its log, and
`podman image inspect --format '{{.Id}} {{.Digest}}' causaldyn-bench-reproduce` prints those of a
build of one's own.

**An open invitation.** We invite anyone outside this project to rerun a cell from the image and
report what they find, in an issue, or in a pull request that adds their machine class's digests
(`scripts/reproduce.sh --record` adds them only where every number agrees). A rerun that matches,
by a person or team other than the authors, is what ACM's Artifact Review and Badging policy calls
*Results Reproduced*. A rerun that does not match is as welcome: it is a finding about the bench.

### Paper tables

Every table in papers P1 ("Debias every channel"), P2 ("Fold design for cross-fitting on networks
and panels") and P3 ("Information-exploration duality") comes out of one command, so a number in
the manuscript can be traced to a run rather than to a transcription:

```bash
just paper-1         # -> results/paper1/tables.{md,json}; hours, run it detached
just paper-1-smoke   # 30 seeds and two windows: plumbing only, resolves no ladder
just paper-2         # -> results/paper2/tables.{md,json}; hours, run it detached
just paper-2-smoke   # the same pipeline at 12 draws: plumbing only, quotes nothing
just paper-3         # -> results/paper3/tables.{md,json}; minutes
just paper-3-smoke   # one seed and a short ladder: plumbing only
```

P1's headline numbers are all exponents fitted to log-log sweeps, so every table names the window
it was fitted on. Its organising finding is that a fitted slope is not the exponent: the
order-transfer certificate's `2.05 / 4.01 / 6.00` against a theoretical `2 / 4 / 6` is not
agreement-up-to-noise but the exponent plus a **closed-form window term**, and Table 1 reconstructs
that term from the plant (Maxima-derived, then gated against the certificate) and reports what is
left. Two terms cut the `2.83e-2` miss at `p = 1` to `7.6e-3`. The same window has a lower end that
fails catastrophically rather than gracefully -- push the sweep to `delta in [1e-5, 2e-4]` and the
three-channel full-orthogonality slope reads `nan`, because `delta^4` regret has underflowed to
exactly zero -- so every cell carries the double-precision cancellation floor beside it. The two
`G` ladders come with the only error bar the certificate surface admits -- a chain of *nested
prefixes* in which rung `j` carries a known multiple of the wanted variance -- and each caption
**states whether its walk clears that scale instead of assuming it does**. On the first full run
both refused: reading a single rung gave a scale of `0.0475` at 240 seeds and `0.0665` at 960,
larger after four times the work, because one draw of `|N(0, sigma^2)|` decides nothing. Pooling
three rescaled rungs on the same budget turned the refusals into `4.9x` and `3.1x`.

P2's ratios are mean squared error against the random-unit split **on the same draws**, and the
interval is a **paired** percentile bootstrap: one resampled index set applied to numerator and
denominator. That matters because the headline comparison (designed against random units) is a
near-tie -- an unpaired interval would report draw noise that cancels in the ratio and turn "these
two tie" into "we cannot tell". The quadrature table is relative max-entry error throughout, stated
in its header.

P3 runs the same discipline in the opposite direction: four of its five tables are closed-form or
exact-quadrature functions of the model -- a minimax floor, a digamma sum, the root of a quadratic --
and carry **no** intervals, because a band around an exact number invents uncertainty. The fifth is
a range over seeds with a relative-spread column, which is how the run revealed that its headline
alignment factor moves `2.83 .. 3.64` across seeds while the bracket it illustrates does not. The
plant constants the tables need are not exposed by any certificate, so they are reconstructed and
**gated** against two identities that are; `plant_constants` raises rather than returning a silent
second copy.

This repo depends on `causal-hybrid-control` through a sibling **path**, so it expects the two checked
out next to each other. CI reproduces that layout with two checkouts and runs the full suite.

Without the `trees` extra the tree baselines are simply omitted; the hybrid/causal methods still run.
On Tracks A/B the dynamics competitors are **known-only** (true physics), **dlm** (data-driven linear /
state-space), **tree-surrogate** (LightGBM), and **hybrid-CHC** (physics + learned residual).

<!-- record:snapshot -->
The committed board, [`results/leaderboard.md`](results/leaderboard.md), runs every seeded track at
the 20 seeds frozen in `results/leaderboard_seeds.json` (SHA-256
`ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d`, signed tag
`leaderboard-seeds-v1`, pushed before the first frozen seed ran), and prints each arm's mean with a
95% paired bootstrap interval over seeds and its paired difference from the track's baseline. Hybrid
wins B-rollout, `0.0112 [0.0068, 0.0169]` against the tree's `0.1940 [0.1416, 0.2588]`, the
strongest other arm, a paired difference of `−0.1829 [−0.2473, −0.1317]`; causal wins C,
`0.0012 [0.0009, 0.0015]` against naive's `1.1985 [1.1972, 1.1996]`. On D's pricing task, scored in
expectation against the optimum, the LQR policy's expected cost, causal-CHC and predictive-all read
`0.0009 [0.0007, 0.0012]` and `0.0009 [0.0007, 0.0012]`, and the one-step rule at the true effect,
the task's own oracle before, `0.0010 [0.0010, 0.0010]`; on one noise path against that rule, the
oracle replaced, the two read `−0.0006 [−0.0014, 0.0003]` and `−0.0006 [−0.0014, 0.0003]`.
Predictive-omitted blows up (`13801.9243 [13800.7506, 13802.8259]`), and CHC-MPC reads `1.0713` on
the adaptive-CV task, a single instance, against the exact optimum (myopic loses, `167.0889`).
<!-- /record:snapshot -->

<!-- record:rank-flips -->
Between the seed-0 snapshot and the mean over the 20 frozen seeds the order of two arms flips 5
times: A-onestep, `dlm` now ahead of `tree-surrogate` (seed 0 `0.0447` against `0.0335`, mean
`0.0417` against `0.0580`, tree-surrogate less dlm `+0.0163 [0.0140, 0.0185]`); B-rollout,
`tree-surrogate` now ahead of `dlm` (seed 0 `0.4652` against `0.3563`, mean `0.1940` against
`0.2999`, dlm less tree-surrogate `+0.1059 [0.0490, 0.1512]`); H-marketplace, `naive-causal` now
ahead of `predictive-MOPO` (seed 0 `3.4957` against `3.2436`, mean `1.4503` against `1.9283`,
predictive-MOPO less naive-causal `+0.4780 [0.1956, 0.7640]`); H-marketplace,
`equilibrium-CHC expected` now ahead of `equilibrium-CHC` (seed 0 `0.1029` against `0.1020`, mean
`0.0346` against `0.0974`); N-fold-spillover, `designed folds (chc)` now ahead of `random units`
(seed 0 `1.0034` against `1.0000`, mean `0.9895` against `1.0000`, designed folds (chc) less random
units `−0.0105 [−0.0345, 0.0141]`). Track A's seed 0 is in-sample, its mean held out. A pair equal
to four decimals, or whose paired difference holds zero, is a tie, not an ordering.
<!-- /record:rank-flips -->

Each seed ran in a process of its own on causal-hybrid-control 1.6.0, float32, with the `trees`
extra; `results/leaderboard_runs/` holds every seed's rows, and `leaderboard.json` each arm's
per-seed values beside its mean. Track A is scored held out, its in-sample score beside it for
this release. Track N's seed `s` reads draws `120 s` to `120 s + 119`. Track L keeps its own ten
seeds (its report is [`results/track_l.md`](results/track_l.md)); the board fits CHC at float32
and the report at float64, so the two CHC rows on `stat` differ, and a line under each Track L
table names both; [`results/precision.md`](results/precision.md) runs both precisions on one
pinned instance of every seeded track. Track H's markets at seeds 1-20 were published in
`results/track_h_markets_v4.md` before the freeze: they are not fresh, and the note under its table
says so. D-adaptive-cv draws nothing and runs once; Track E keeps its 2026-08-31 to 2026-09-14
latencies, recorded under load, and is not re-timed until a quiet machine. Both print as a single
instance, no interval. The previous snapshot, one run at seed 0 on causal-hybrid-control 0.23.0
(Track H's two equilibrium-CHC rows on 1.5.0, run again at `9481fe2`), is kept as
`results/leaderboard_seed0.json` and printed beside each arm for this release; between
it and the frozen run the library moved, which alone moves the hybrid's fit (Track A in-sample
at seed 0: `0.0021` then, `0.0005` now on the same transitions). A float32 regret may read a few ulps below an oracle that bounds it
(the expected planner on Track H's exact oracle, `−1.9e−6`); the board's check allows `1e−5`
(`causaldyn_bench.leaderboard.FLOAT32_ROUNDING`).

Under each track's heading the board states the pre-registration its numbers were read under: the
seed file, its SHA-256 as the file stood when the page was written, the commit that froze it and
its signed tag (`causaldyn_bench.leaderboard.PREREGISTRATIONS`), and `leaderboard.json` holds the
same in each row's `preregistration`. Every track read from the frozen runs is registered; Track
E's old latencies are not, and read `not pre-registered (exploratory)`.

Below that line each track states the class of the oracle it is scored against, who wrote its data
generator and how many seeds its number averages (`causaldyn_bench.oracles.ORACLES`), and each row
of `leaderboard.json` holds its oracle's class in `oracle`. A `self` oracle is the scored solver
run longer, so a win against it holds by construction; a `reference` is a stated rule, not an
optimum, and an arm can land below it. The classes, and the code line behind every track's label,
are in [`docs/oracle-standard.md`](docs/oracle-standard.md).

For the visual version — leaderboard bar charts + the "prediction ≠ decision" figure — see the executed
notebook [`notebooks/leaderboard.ipynb`](notebooks/leaderboard.ipynb) (renders on GitHub), or run it:

```bash
uv sync --extra trees --group notebooks
uv run --group notebooks jupyter lab   # notebooks/leaderboard.ipynb
```

## Running BOPTEST — the real Track-D HVAC target (Fedora / Podman)

Track D can run against a live **BOPTEST-Service** via `causaldyn_bench.boptest`. Current BOPTEST deploys
as a web-service; on Fedora it runs under **Podman** (no Docker needed):

```bash
# one-time tooling (podman ships with Fedora; add the compose front-end, no sudo)
uv tool install podman-compose               # or: sudo dnf install -y podman-compose

# clone + bring up the service (first build is ~4 GB, ~15-30 min)
git clone https://github.com/ibpsa/project1-boptest.git
cd project1-boptest

# SELinux: relabel the bind mount, or the containers cannot read the tree they are handed.
# Fedora mounts with SELinux enforcing and the upstream compose file predates rootless Podman,
# so without the :z suffix the worker fails on permission errors that name no cause.
sed -i 's|- ./:/usr/src/boptest$|- ./:/usr/src/boptest:z|' docker-compose.yml

podman-compose up web worker provision       # REST API at http://127.0.0.1:8000
curl http://127.0.0.1:8000/version           # sanity-check once it is up
```

Then point the client at it (from this repo):

```bash
BOPTEST_URL=http://127.0.0.1:8000 uv run pytest tests/test_boptest.py   # the live episode test runs
BOPTEST_URL=http://127.0.0.1:8000 uv run python -c \
  "from causaldyn_bench.boptest import boptest_track; print(boptest_track())"   # baseline KPIs
```

Shut down with `podman-compose down`. Test cases include `bestest_hydronic_heat_pump` (default),
`bestest_air`, `singlezone_commercial_hydronic`, and others. The CHC hybrid-MPC controller
(RC-thermal + learned residual, MPC under comfort constraints) is wired in via
`causaldyn_bench.boptest_chc` — see the results below.

Two operational notes, both learned the hard way. The `mc` bucket-init container exits non-zero on a
second bring-up (the bucket already exists), which blocks `podman start` of anything that depends on
it — `podman-compose down && podman-compose up -d` is the reliable cycle. And the worker runs **one
test at a time**: a client killed with `SIGTERM` skips its `finally: client.stop(testid)`, leaks the
registration in redis, and every later `select` then blocks until the leak is cleared
(`redis-cli KEYS 'tests:*'`). Run long sweeps detached, not under a timeout that kills them.

### Track D-causal — does de-confounding the control channel pay on a real emulator?

`causaldyn_bench.boptest_causal` asks the question the existing harness cannot. `boptest_chc`
identifies its thermal model from a **randomised** exploration episode: a clean experiment, and the
one thing production HVAC data never is. Real logs come from a controller, and every sensible
controller is weather-compensated, so the logged action is a function of the outdoor temperature —
which is also what drives the zone. Regress the temperature rate on `(1, T, u)` and the outdoor term
lands in the error term.

The experiment is a 2×2 over {outdoor-reset, randomised PRBS} × {adjust for weather, don't}, so both
directions are falsifiable rather than only the flattering one: adjustment must repair the
confounded arm **and** must leave the randomised arm alone. If it "helped" the randomised arm too,
the estimator would be distorting rather than de-confounding.

```bash
# JAX_ENABLE_X64=1 is required, not cosmetic. float32 and float64 agree on the *affine* channel to
# 0.6% -- two orders of magnitude inside the effect -- but 3000 Adam steps compound rounding into
# the derivative of the fitted surface, and the physics-off arm's decay moves by 10x and changes
# sign. An earlier float32 run is what produced the retracted numbers in results/ SS6.
# results/precision.md lists this track among those whose instance it cannot pin, and why.
JAX_ENABLE_X64=1 BOPTEST_URL=http://127.0.0.1:8000 uv run python -c \
  "from causaldyn_bench.boptest_causal import track_boptest_causal as t; print(t())"
```

Three things this track deliberately does not claim:

- **No ground-truth channel exists** on an emulator. The reference is identification *by design* —
  the randomised log, fitted without adjustment — not a known number.
- **The steady-state gain `−b/a` is not identified** from a 5–20 day window at 30-minute resolution;
  `b₀` and the pole are collinear over that span. The reported quantity is the finite-horizon
  8-hour step response, which the data does pin down.
- **Closed-loop KPIs cannot rank models at a single operating point.** Which way a channel error
  moves the controller is a property of the cost, not of the error: under BOPTEST's
  comfort-dominated objective an *attenuated* channel makes the controller over-actuate, so the bias
  acts as an unintended safety margin that buys comfort and pays energy. `run_pareto` sweeps the
  requested margin and compares frontiers instead.

Identification also needs **overlap**. A perfectly deterministic reset policy makes the action an
exact function of the covariates, the orthogonal moment has no regressor left, and nothing is
identified at any sample size. `overlap_report` measures the surviving share and
`run_overlap_ablation` drives the exploration noise to zero to show the collapse — the assumption
gets a falsifiable curve, not a sentence.

**Physics-off ablation** (`run_structure_ablation`). Against the structured arms sits a black box: an
MLP for `dT/dt` given `(T, z, u)`, trained on the same log, planning through the *same* MPC — the two
arms differ in the model and in nothing else, because the solver takes any `PlantModel` and reads
only its `rate`. It is not a straw man: the confounder is inside its conditioning set, it can fit
nonlinearities the affine model cannot, and it gets far more fitting compute than a closed-form fit.

The point of it is what identification benchmarks usually miss. On the synthetic fixture the black
box's held-out one-step error is **indistinguishable** from the structured causal fit — 4.20e-4
against 4.13e-4, under half a seed standard deviation, both on the 4.0e-4 noise floor — while its
control authority carries **2.6× the RMSE** (0.047 against 0.018 about a truth of 1.200) and a 3.4%
bias against 0.07%. Two models that agree on every forecast they will ever be scored on disagree
measurably on the one number a controller consumes. *Held-out predictive accuracy does not rank
causal models*, so a dynamics leaderboard reported in rollout error cannot see this failure at all.
The other side is tested too: omitting the confounder entirely — the `naive` affine arm — attenuates
the authority to 14% of truth **and** costs 19× the held-out error, and prediction *does* catch that.

The reported estimand is the **authority** `∂(dT/dt)/∂u` at the operating point, not the affine
`b₀`. `b₀` is that channel extrapolated to 0 °C, some 21 K outside anything a heated building
visits; reading it off a nonlinear model measures the extrapolation, and on the emulator it came back
between −0.045 and +0.254 for a plant whose structured fit says +1.25 — a factor of 31, while the two
arms' *authorities* differ by 1.5×.

On the emulator the black box's failure is blunter than on the fixture. Read at the action the log
sat at, its fitted decay is **positive on three of five seeds**: those models assert a zone that
warms away from its own equilibrium, the stability check refuses them offline, and the arm has no
closed-loop mean left to report. Of the two seeds that do plan, one reaches the comfort floor and the
other spends 2.2× the de-confounded arm's discomfort. Sharper still, *within* the black-box arm
prediction is ordered against plannability: of its five fits the **best** one-step predictor
(held-out 0.0301, against 0.0971 for the worst) is one of the three that gets refused.

**Measured result** (5 seeds, 20-day identification episodes, `results/boptest_causal.md`): logged by
a weather-compensated controller the naive fit understates the heat pump's 8-hour authority by
**54.8%**; de-confounding recovers it to within **0.211 K** of the randomised reference, an 11.5×
reduction, and moves the randomised arm by **0.068 K** — 1.5% of the level — while cutting that arm's
spread by 2.3×. Closed loop, the de-confounded arm has both the best mean discomfort (7.295 K·h
against 7.892) and a **51× tighter** seed-to-seed spread (s.e. 0.011 against 0.539), at 0.2% more
energy and roughly half the actuator saturation.

The confounded arm's failure is sharper than attenuation: on seed 1 its fitted channel
`+2.989 − 0.1321·T` changes **sign at 22.62 °C**, inside the occupied comfort band, so above that
temperature the model believes the heat pump cools the room and pins the command at zero. The
de-confounded channel crosses at 25.82 °C, outside the band.

**The certificate closes the loop, and separates the arms before it acts.** Wrapping every MPC horizon
in a `chc.plan.CausalPlan` and pricing it with `certify_safety` (§9) says the confounded fit is
uncertifiable at **any** sensitivity level on 15.2% and 21.7% of control steps, against 7.4% and 7.7%
for the de-confounded one — a 2–3× separation read off the plan, with nothing executed. Enforcing it
through `robust_safety_filter` then moves **one command in 336**: where the barrier is in deficit a
comfort-dominated MPC is already saturated, so the two agree everywhere except the last occupied
half-hour before the night setback, which the planner's horizon cannot score and the barrier can.

An earlier version of this paragraph reported the opposite closed-loop ordering. That was an artefact
of the planner's constant step size, which sat 75–284× past its stability limit — and because the
limit scales with the authority a model *believes* it has, the shared constant punished exactly the
arms that identified the channel best. Equal compute is not an equal iteration count; it is an
optimiser that does not depend on the scale of the model being compared. See §7 of
`results/boptest_causal.md`.

### Pre-registered runs that did not confirm

Three runs on the live heat pump were pre-registered, each in its module's docstring, committed
before any scored episode ran. None confirmed its prediction.

<!-- record:boptest-verdicts -->
- **The capped block against the taper** (`causaldyn_bench.boptest_capped`,
  `results/boptest_capped/results.md`): **INCONCLUSIVE**, and the verdict stands.
  `D = R_taper − R_block` reads `−0.3084` K² [−1.4956, 0.8974] over 168 pairs, the taper winning 86.
  The design had power `0.111` at its 168 pairs; 80% needed 2431.
- **`prescribe` on BOPTEST** (`causaldyn_bench.boptest_prescribe`,
  `results/boptest_prescribe/results.md`): **REFUTED**, and the verdict does not stand.
  `E_naive / E_adjusted − 1` reads `−0.1165` [−0.2276, −0.0054] over 4 of 6 replicates, the adjusted
  arm cheaper in 0. Both validity checks fail: a front misses the baseline's comfort in some
  replicate, and up to `0.152` of an episode's solves stopped at the iteration budget, against 0.01
  allowed.
- **The rerun, with the band, the weather and the schedule stated**
  (`causaldyn_bench.boptest_rerun`, `results/boptest_rerun/results.md`): **INCONCLUSIVE**, and the
  verdict does not stand. `E_naive / E_adjusted − 1` reads `+0.0088` [−0.0140, 0.0317] over 4 of 6
  replicates, the adjusted arm cheaper in 2. Both validity checks fail: a front misses the
  baseline's comfort in some replicate, and up to `0.071` of an episode's calls from inside the band
  stopped at the iteration budget, against 0.01 allowed.
<!-- /record:boptest-verdicts -->

## Status

Tracks A–E run on the synthetic CHC systems (a damped oscillator with hidden cubic
physics for A/B/E, a confounded linear system for C, the CHC oracle-regret tasks plus the
**adaptive-CV-compute** task for D). A **BOPTEST** (HVAC control) client + control episode ship in
`causaldyn_bench.boptest`, gated on a running BOPTEST service (`BOPTEST_URL`). The CHC identification +
forecast-MPC (`causaldyn_bench.boptest_chc`) is **validated live** on `bestest_hydronic_heat_pump`: it
beats the tuned built-in baseline on discomfort, energy, cost and emissions at once, with a peak
electrical demand 2% higher (see `results/boptest.md`).
**Track D-causal** (`causaldyn_bench.boptest_causal`) adds the falsifiable 2×2 that the randomised-only
harness could not ask, plus a physics-off black-box arm planning through the identical MPC —
`results/boptest_causal.md`.

**Track J** (`causaldyn_bench.pendulum_causal`, needs the `gym` extra) re-asks that 2×2 on a plant
that is **not a building** and whose answer is known exactly: Gymnasium's `Pendulum-v1`, whose
`step` fixes the control channel at `3/(m l²) = 3.0`. Adjustment recovers it to seven digits from a
log where the unadjusted fit returns `−1.053 ± 0.025` — the **sign backwards on all five seeds** —
and closes the loop within 3.1% of an oracle that the confounded controller misses by a factor of
4800 while saturating the actuator on every step. Held-out one-step error ranks all of it backwards.
Reproducing the seven digits needs `JAX_ENABLE_X64=1`; at JAX's default float32 the recovery is exact
to six. See `results/pendulum_causal.md`, and [`results/precision.md`](results/precision.md) for the
error against the truth at both precisions on one seed.

```python
from causaldyn_bench.boptest import BOPTestClient, baseline_controller, run_episode

kpis = run_episode(
    BOPTestClient("http://127.0.0.1:8000"), baseline_controller()
)  # needs a live service
```

## License

Apache-2.0 © Ilia Gradina, with a [`NOTICE`](NOTICE). Releases up to 0.1.0 stay under MIT.
