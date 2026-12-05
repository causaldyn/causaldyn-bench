# Track L -- the regret each limit of `prescribe` accounts for

Written by `scripts/track_l_failure.py` (its docstring has the method). The four things `prescribe` cannot state about DCBO's problems (`causaldyn_bench.dcbo_track`, items 1-4), each lifted alone through chc's public API on the ten logs of `track_l.md`, every other argument of the arm unchanged; the refitted arm reproduces the committed schedule on 30 of 30 logs. Regret is scored as the track scores it, against the exact best response per step to the arm's own history. Seeds 0..9 (10); 95% percentile intervals from 10000 paired bootstrap resamples of seeds, the resample `track_l.md` reads CHC minus DCBO under. CHC 1.6.0, fitted at float64.

## Regret removed by lifting one limit, mean [95%]

The committed arm's total regret less the lifted arm's, seed by seed: positive is regret the limit costs.

| limit lifted | stat | ind | nonstat |
|---|---|---|---|
| objective: DCGO's per-step argmin, a set point per step | -0.0301 [-0.0903, 0.0000] | 0.0000 [0.0000, 0.0000] | 2.3799 [-0.0403, 4.7799] |
| variables: DCBO's exploration set per step | -0.4994 [-1.0726, -0.0089] | 0.4929 [0.1354, 0.9294] | 3.0941 [0.4277, 5.5208] |
| experiments: 30 interventional rows | 0.0903 [-0.0903, 0.2710] | 0.0037 [-0.0183, 0.0220] | 1.5782 [0.0000, 3.1967] |
| model class: the SCM's equations as `known` | 0.2409 [0.0301, 0.4216] | 3.9486 [3.4489, 4.5344] | 4.5563 [1.2612, 7.6506] |
| for scale: committed CHC minus DCBO | 0.0145 [-0.2373, 0.2870] | 3.4208 [3.0683, 3.8328] | 7.3205 [4.8057, 9.8333] |

## Share of the committed CHC minus DCBO

Mean regret removed over the mean committed difference, where that difference's interval excludes zero; `-` where it does not. Each limit is lifted with the other three in place, so the shares do not add to the whole, and one above 100% is a lifted arm below DCBO.

| limit lifted | stat | ind | nonstat |
|---|---|---|---|
| objective: DCGO's per-step argmin, a set point per step | - | 0% | 33% |
| variables: DCBO's exploration set per step | - | 14% | 42% |
| experiments: 30 interventional rows | - | 0% | 22% |
| model class: the SCM's equations as `known` | - | 115% | 62% |

## The lifted arm against DCBO on the same logs

The lifted arm's total regret less DCBO's, mean [95%]; then the seeds at which the lifted arm's is lower / higher.

| limit lifted | stat | ind | nonstat |
|---|---|---|---|
| objective: DCGO's per-step argmin, a set point per step | 0.0446 [-0.2160, 0.3170]; 5 / 5 | 3.4208 [3.0683, 3.8328]; 0 / 10 | 4.9406 [3.8760, 6.0937]; 0 / 10 |
| variables: DCBO's exploration set per step | 0.5139 [0.0473, 1.0175]; 4 / 6 | 2.9279 [2.3110, 3.4277]; 0 / 10 | 4.2264 [2.2905, 6.4752]; 0 / 10 |
| experiments: 30 interventional rows | -0.0759 [-0.2806, 0.1451]; 8 / 2 | 3.4171 [3.0550, 3.8377]; 0 / 10 | 5.7423 [3.8555, 7.8343]; 0 / 10 |
| model class: the SCM's equations as `known` | -0.2264 [-0.5264, 0.1058]; 7 / 3 | -0.5278 [-1.0308, 0.0268]; 7 / 3 | 2.7642 [0.9170, 4.9050]; 2 / 8 |
| none (the committed arm) | 0.0145 [-0.2373, 0.2870]; 6 / 4 | 3.4208 [3.0683, 3.8328]; 0 / 10 | 7.3205 [4.8057, 9.8333]; 0 / 10 |

## The set point the facade forces

Not a limit lifted: the arm with its one set point 1 log-range below the lowest logged `Y` in place of 1000, the row `track_l.md` prints as a mean, here as regret removed, mean [95%].

| set point | stat | ind | nonstat |
|---|---|---|---|
| 1 log-range down | -0.0301 [-0.0903, 0.0000] | 0.0000 [0.0000, 0.0000] | 0.4798 [0.0000, 1.4394] |

## How each limit is lifted

- **objective**: `Target("Y", value=schedule)`, step t's set point `1000 * 100^(T-1-t)` log-ranges below the lowest logged `Y`, so the cost weighs `Y_0` before `Y_1` before `Y_2`, DCGO's order.
- **variables**: DCBO's exploration set at each step, from its run on the same log; step t's levels from `prescribe` with each lever outside the set held as `Lever(name, v, v)` at its logged mean at t, and the step played as `do` on DCBO's set alone. A step DCBO plays `do(X, Z)` keeps the arm's plan.
- **experiments**: the reference's `number_of_trials` series more in the panel, `do(X, Z)` at every step at levels uniform in the box, noise-free outcomes as the reference's queries read: as many interventional rows as DCBO queried.
- **model class**: `known=` the SCM's one-step map as an Euler rate, the fitted residual left the log's noise; on `nonstat` a `Constraint` on `Z_{t-1}` adds it as a state, and the rate reads the step off the clock.

Wall-clock per fit is recorded in `track_l_failure.json` and quoted nowhere: it was not measured on a clean machine.
