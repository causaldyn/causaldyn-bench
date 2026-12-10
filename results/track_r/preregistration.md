# Track R, the first scored run — pre-registration

Written on 2026-12-10 and committed with its harness, after the pilot and before any scored world
was drawn. The code that will run is `causaldyn_bench.track_r` at this document's commit, unchanged
from there to the run, with causal-hybrid-control at `5649d282c62ea5b08d42584ad91c44392730acef`
imported from its source tree: the commit of its PR #102 that brings `chc.economic`, which the
pilot ran. This file's SHA-256 is the message of the signed tag `preregistration-r1`, pushed
before the first scored day; the reading prints it in its header and its JSON.

## The question

Decision 8's vertical story on a plant the project did not write: logs confounded by a pricing
rule, a causal model of the riders' response, a constrained decision by zone and time. The status
quo raises a zone's fare where its requests run ahead of its idle vehicles, so the logged fare moves
with demand. Does CHC, which fits the response on the logger's own draws and plans under a service
guardrail, earn more than the status quo, and more than two arms that plan the same decision
without its identification?

The row's label is **"third-party fleet, network and demand; bench-written price response"**. The
case study's demand holds no price response, so the riders' law is the bench's. FleetPy has no
driver-supply model and this plant does not rebalance: the run scores a price, not a driver
incentive.

## The plant

* FleetPy (Engelhardt et al., TUM-VT, MIT licence) at commit
  `c813728b6d188df8dd7fd5d3d36dcb0a55c898a2`, its environment `scripts/fleetpy.txt` (SHA-256
  `761c35644bb3f2be88129dfb475b1a473d8120ab09058054a8ac4c0333108f2e`), one day a process
  (`scripts/fleetpy/day.py`, SHA-256
  `ba5750e1de8e2e9492b13ea03af04ec6a1f105247851db17a5c35bf66bd43d3f`).
* The Manhattan case study (Engelhardt and Dandl 2025, Zenodo 10.5281/zenodo.15187906, CC BY 4.0),
  archive MD5 `8b11882ae9c6d87f666bf6e006806744`, as `scripts/fleetpy/fetch.py` checks it.
* The operator: `PoolingIRSOnly` under `ImmediateDecisionsSimulation`, **80 vehicles**, an offer
  within 480 s and a 40 % detour.
* The fare: $2.50 plus $2.50 a mile, times a factor per origin zone (8 zones) and 15-minute period
  (96), on the box **[0.6, 2]**.
* The riders: a request takes an offer up to its ratio times its list fare. A world draws each
  zone's median ratio from U[1.1, 1.6] (`SeedSequence((world, 0))`); a request's ratio is the
  median times `exp(0.4 N(0, 1))` (`SeedSequence((world, 1, day))`).
* The status quo, `policies.Surge`: `1 + (u - 1) / 2` held to [1, 2], `u` a zone's requests over
  the last period per vehicle idle in it now.
* The logger, `policies.Dithered` at **scale 0.1**: the status quo's rule held under 1.7, plus
  0.1 N(0, 1), held to the box; it records the rule's factor and its draws.

## Worlds and days

* **Scored worlds: 1000 to 2031**, every one, N = 1032. World 0 is the development world, worlds
  900 to 907 the pilot's; neither is scored.
* A world's **logging days** are the case study's 5 % samples 1 and 2 of its eight dates,
  2018-11-11 to 2018-11-18, day indices 0 to 15, under the logger.
* Its **scored days** are sample 3 of the same dates, the indices 16, 18, ..., 30, with riders of
  their own: 8 days (the pilot played samples 3 and 4, indices 16 to 31; see the sample size). Every arm plays every scored day on the same riders, so each difference is paired.

## The arms

Six, each planning every scored day from the world's logging days alone
(`causaldyn_bench.track_r.arms`, `.chc_arm`):

1. `status_quo`: the surge rule.
2. `list_fare`: factor 1 everywhere.
3. `predictive`: regresses each zone and period's accepted riders on the logged factor by least
   squares, the logger's draws unread, and plans each cell alone with one multiplier for the
   day's guardrail.
4. `naive_causal`: the same, regressed on the logger's draw, each cell alone.
5. `chc`: one response over every cell, fitted by two-stage least squares on the logger's draws
   (a zone's own factor and the fleet's request-weighted price level, now and a period before),
   planned by `chc.economic.economic_plan` on the revenue under the box and the guardrail, and
   played only where the planner's certificate says `certified`.
6. `reference`: knows the riders' law and prices each zone at its static revenue peak, 0.74789
   times its median; it ignores the fleet. A stated rule, not an optimum.

The five arms other than CHC were frozen with their code on 2026-12-10, before any scored day
ran (`results/track_r/arms_frozen.json`, held by a test). No arm was tuned on the pilot's worlds:
each had the same budget, none.

**Failure rules.** Each is counted, and the arm plays the status quo for that day. An arm whose fit
raises plays it as `raised`. `predictive` and `naive_causal` play it where their lines say no factor
in the box meets the guardrail, as `infeasible`; the CHC arm too, where its fitted response cannot
meet the guardrail anywhere in the box. The CHC arm plays it wherever the planner's certificate is
not `certified`, under the certificate's status (`refused`, `uncertified`).

## The metric, the guardrail and delta

* **The metric:** an arm's revenue a day, the fares its riders paid, in cents.
* **The guardrail:** an arm's accepted share of the day's requests at most **1 percentage point**
  under the status quo's on the same day. A day on which an arm fails it counts the lesser of its
  revenue and the status quo's: breaking the guardrail earns nothing. Failures are counted.
* **A world's value** for an arm: its revenue a day over the world's 8 scored days. One paired
  difference a world is read: a world's days share its log, and so its arms' fits.
* **delta**, the smallest effect of interest: **1 % of the status quo's mean revenue a day** over
  the scored run, fixed before the pilot (plan 39's decision "VE2").

## Hypotheses and the reader

Three hypotheses, read in this fixed order, each at one-sided alpha 0.025:

1. **H1:** CHC is not worse than the status quo by more than delta.
2. **H2:** CHC is better than `predictive`.
3. **H3:** CHC is better than `naive_causal`.

**The reader** is Hall's (1992) transform of the studentised mean of the world differences, the
bench's (`causaldyn_bench.scorecard.gate.hall_statistic`), at **one look, with no interim look**.
A hypothesis is CONFIRMED where the reader shows the mean difference above minus its margin
(delta for H1, 0 for H2 and H3), REFUTED where it shows it below, INCONCLUSIVE otherwise. A
hypothesis is read only where each one before it is CONFIRMED; otherwise it is NOT REACHED. This
is `causaldyn_bench.track_r.verdicts` at this commit.

## Sample size

Sized on the pilot, worlds 900 to 907, from the standard deviation of the world differences
alone, never the pilot's means (`causaldyn_bench.track_r.power`; `results/track_r/pilot/`). N for
power 0.8 at one-sided 0.025 is `((z_0.975 + z_0.8) sd / delta)^2`; Hall's reader was checked on
20 000 simulated runs at that N. A world's cost is the pilot's CPU time a world, 0.863 core-hours
for its 16 logging and 96 arms' days, read off `/usr/bin/time -v` for the pilot's four calls.

**K2 fired on the design the pilot ran.** With 16 scored days a world, H1 needs 1010 worlds, 872
core-hours; the cap buys 950, at power 0.776 (`results/track_r/pilot/power.md`). The variance is
between worlds: a world's 16 days carry about 3 % of the variance of its mean. **The one redesign
K2 allows** spends the compute on worlds instead of days: each world plays one sample of each
date, sample 3, day indices 16, 18, ..., 30. A world's plans depend on its logging days alone, so
the pilot's days at those indices are this design's pilot, read as such
(`results/track_r/pilot/eight-days/power.md`):

| hypothesis | margin | sd of world means / delta (8 pilot worlds) | worlds needed | power at the cap (1662 worlds) |
|---|---|---|---|---|
| H1: chc - status_quo | delta | 11.46 | 1032 | 0.945 |
| H2: chc - predictive | 0 | 5.21 | 213 | 1.000 |
| H3: chc - naive_causal | 0 | 5.66 | 252 | 1.000 |

**N = 1032 worlds**, each 16 logging days and 8 scored days, about 509 core-hours at 0.493 a
world. At N, the power by the truth's distance from the margin is 0.29, 0.80 and 1.00 for H1 at
0.5, 1 and 2 delta, and at least 0.81 for H2 and H3 at 0.5 delta.

## The run

* Run once, from a clean checkout of this commit, causal-hybrid-control at `5649d282` beside it:
  `just track-r-scored <fleetpy> <root> 1000-2031 <parallel> '<wrap>'`, in as many calls as the
  machine needs. It writes no score. Each call appends its CPU seconds and both commits to
  `compute.jsonl`.
* No scored day is read before the last world finishes. Then, once:
  `just track-r-verdicts <root>`.
* A day that fails is run again from its inputs, which the campaign does on its next call. A day
  that fails three times stops the run, and is a dated deviation.
* Numpy float64 throughout: the arms and `chc.economic` hold no JAX array.
* The compute cap is 820 core-hours (plan 39's decision "VE2"). A run that reaches it stops, and
  its worlds are read as a run of that many worlds, named as such.

## Reported whatever the outcome

* The three verdicts in this document's words, every mean difference with its interval and its
  SD, and the losses: for each comparison, the claim that the rival earns more, shown by Holm over
  the three at alpha 0.025.
* CHC's gain over the status quo as a share of the reference's.
* Each arm's mean revenue, its days failing the guardrail, and how each arm played each day
  (`planned`, `rule`, `raised`, `refused`, `uncertified`, `infeasible`).
* The compute, and the commits every call ran at. A call at another commit, or on a changed tree,
  is a deviation.
* The README block, whatever the verdicts.
* Any departure from this document, as a dated amendment in the results, with the result this
  document specifies beside it wherever it can be computed.

## Expectations, stated before the run

These come from the pilot's means, which sized nothing. They are not criteria. On the pilot's
16 scored days a world (`results/track_r/pilot/verdicts.md`, read by this reader with no
pre-registration):

* **H1 CONFIRMED.** CHC earned 22 delta a day more than the status quo, and more in each of the 8
  worlds.
* **H2 REFUTED: the cell where CHC is expected to lose.** `predictive` earned 2.1 delta more than
  CHC, interval [-6.8, +0.7] delta on 8 worlds. At N, an interval reaches about 0.3 delta either
  side of its mean. `predictive` was the best arm that met the guardrail on 60 of 128 pilot days, CHC on 48.
  The pilot does not say why a fit with no identification wins. One reading is that the fleet,
  not the riders' law, bounds the accepted riders, and a regression on the log as it stands
  learns that bound.
* **H3 NOT REACHED**, as H2 is not CONFIRMED. CHC earned 5.2 delta more than `naive_causal` on the
  pilot, and the interval is printed.
* The losses by Holm: `predictive` over CHC.
* The gain share against the reference above 1: the reference ignores the fleet.
* No guardrail failure, and CHC planned and certified on every day: it did on all 128 pilot days.

## Limits

* The riders' response is the bench's law, not data: the label says so.
* One fleet size, one city, one operator, and a plant that prices and does not rebalance.
* "The status quo" is the bench's surge rule, fixed before any run; no operator's rule was
  copied.
* The reference is a rule that ignores the fleet, not an oracle. No exact oracle exists: the
  fleet's dynamics have no closed form.
* N rests on the SD of 8 world means. At its 80 % upper bound, H1 would need 1889 worlds, more
  than the cap buys: the run can have less power than it was sized for.
* The redesign was chosen after the pilot's variances, not its means, as K2 allows once.
* `scripts/fleetpy/day.py` removes FleetPy's own results folder, 5.6 MB a day that nothing reads,
  since 2026-12-10 03:04, during the pilot's last two worlds. The day's outputs did not change.
