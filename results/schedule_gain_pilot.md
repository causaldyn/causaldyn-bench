# MD4: what a schedule can gain over a rate, at the truth

Written by `scripts/schedule_gain_pilot.py` (its docstring has the method). No model is fitted. 40 pilot worlds an environment; chc 1.6.0, float64. Gain is the best schedule's worth over the best rate's, per euro of the quarter's budget; delta = 0.05. Floor: chc's best local ascent at the truth, scored by the bench (a feasible schedule). Bound: chc's envelopes' schedule plus its Frank-Wolfe gap.

## Gain per euro on each world, mean [95%] over the worlds

| environment | floor | bound | floor median [q10, q90] | bound median [q10, q90] | worlds floor > delta | worlds bound > delta |
|---|---|---|---|---|---|---|
| hill-2 | 0.0266 [0.0174, 0.0358] | 0.7373 [0.6889, 0.7857] | 0.0136 [0.0025, 0.0668] | 0.7057 [0.5484, 0.9567] | 7 of 40 | 40 of 40 |
| weibull-2 | 0.0674 [0.0496, 0.0852] | 1.2452 [1.1894, 1.3011] | 0.0562 [0.0065, 0.1451] | 1.2497 [1.0427, 1.4338] | 22 of 40 | 40 of 40 |
| logistic-4 | 0.2869 [0.2459, 0.3279] | 1.8824 [1.7806, 1.9842] | 0.3210 [0.0874, 0.4328] | 1.9090 [1.4419, 2.2905] | 37 of 40 | 40 of 40 |
| drawn | 0.0025 [0.0017, 0.0033] | 0.0025 [0.0017, 0.0033] | 0.0015 [0.0003, 0.0052] | 0.0015 [0.0003, 0.0052] | 0 of 40 | 0 of 40 |

## As retention rises: mean floor / mean bound, per euro

Every channel's retention set to one value, the world's spend history and the rest of its truth unchanged; `kernel 1` carries nothing over (retention 0, a kernel one week long), where chc's schedule is certified. `world` is the world's own drawn retentions, uniform on [0.2, 0.7] a channel.

| environment | kernel 1 | retention 0.2 | retention 0.45 | retention 0.7 | world |
|---|---|---|---|---|---|
| hill-2 | 0.0106 / 0.0106 | 0.0164 / 0.6540 | 0.0260 / 0.7287 | 0.0328 / 0.7983 | 0.0266 / 0.7373 |
| weibull-2 | 0.0469 / 0.0469 | 0.0504 / 1.1189 | 0.0691 / 1.2517 | 0.0838 / 1.3977 | 0.0674 / 1.2452 |
| logistic-4 | 0.2882 / 0.2882 | 0.2726 / 1.6721 | 0.2883 / 1.8768 | 0.3011 / 2.1225 | 0.2869 / 1.8824 |
| drawn | 0.0000 / -0.0000 | 0.0004 / 0.0004 | 0.0024 / 0.0024 | 0.0057 / 0.0057 | 0.0025 / 0.0025 |

## Oracle checks

- **Flat schedule.** On every world and variant the best rate held flat, scored as a schedule, is worth its plan to 1e-13 relative (asserted); largest difference 6.8e-16.
- **chc's schedule read by the bench.** Inside the box, on the budget, and worth what chc says to 1e-09 relative, on every world and variant (asserted).
- **Kernel 1, hill-2.** Over 13 weeks chc closed its gap on 40 of 40 worlds. Over 4 weeks the bench's oracle gave up on 0; on the rest chc closed on 40, and gains 0.0093 [0.0019, 0.0168]; the bench's Falk-Soland oracle on the 12 week-by-channel cells gains 0.0093 [0.0019, 0.0168]; worlds where they differ by more than the two certified gaps and a tie: 0; where the oracle is above chc's bound: 0; oracle less chc from -4.5e-12 to 7.3e-16 a euro.
- **Kernel 1, weibull-2.** Over 13 weeks chc closed its gap on 40 of 40 worlds. Over 4 weeks the bench's oracle gave up on 0; on the rest chc closed on 40, and gains 0.0379 [0.0243, 0.0516]; the bench's Falk-Soland oracle on the 12 week-by-channel cells gains 0.0379 [0.0243, 0.0516]; worlds where they differ by more than the two certified gaps and a tie: 0; where the oracle is above chc's bound: 0; oracle less chc from -2.9e-12 to 1.1e-12 a euro.
- **Kernel 1, logistic-4.** Over 13 weeks chc closed its gap on 40 of 40 worlds. Over 4 weeks the bench's oracle gave up on 0; on the rest chc closed on 40, and gains 0.2447 [0.2090, 0.2804]; the bench's Falk-Soland oracle on the 12 week-by-channel cells gains 0.2447 [0.2090, 0.2804]; worlds where they differ by more than the two certified gaps and a tie: 0; where the oracle is above chc's bound: 0; oracle less chc from -1.6e-12 to 1.8e-16 a euro.
- **Kernel 1, drawn.** Over 13 weeks chc closed its gap on 40 of 40 worlds. Over 4 weeks the bench's oracle gave up on 0; on the rest chc closed on 40, and gains -0.0000 [-0.0000, 0.0000]; the bench's Falk-Soland oracle on the 12 week-by-channel cells gains 0.0000 [-0.0000, 0.0000]; worlds where they differ by more than the two certified gaps and a tie: 0; where the oracle is above chc's bound: 0; oracle less chc from -2e-13 to 2.4e-13 a euro.
- **Family 0, kernel 1.** The bench's exact best schedule gains -0.0000 [-0.0000, 0.0000]; worlds where it falls outside chc's [floor, bound]: 0.
- **Family 0, retention 0.2.** The bench's exact best schedule gains 0.0004 [0.0003, 0.0006]; worlds where it falls outside chc's [floor, bound]: 0.
- **Family 0, retention 0.45.** The bench's exact best schedule gains 0.0024 [0.0018, 0.0030]; worlds where it falls outside chc's [floor, bound]: 0.
- **Family 0, retention 0.7.** The bench's exact best schedule gains 0.0057 [0.0044, 0.0070]; worlds where it falls outside chc's [floor, bound]: 0.
- **Family 0, world.** The bench's exact best schedule gains 0.0025 [0.0017, 0.0033]; worlds where it falls outside chc's [floor, bound]: 0.
- **chc's ascent below the bench's best rate** (the floor is then the rate's): hill-2 0, weibull-2 0, logistic-4 0, drawn 0.

## M3's flighting arm on family 0 (post hoc)

`scores.jsonl` of M3's side root `xd-f0` (SHA-256 `c22f2936351235db2242fed94c318233878234be4c5f5339e0ba1740602a65cf`): 60 records, family [0], ['drawn'], k = [4], 0 failed. The planner said "flighted" on **0 of 60**. The true gain its records' schedule score holds, the bench's exact best schedule over the best plan: 0.0026 [0.0020, 0.0032] a euro, largest 0.0094.

## Kill K1

**GO: the floor reaches delta on weibull-2, logistic-4** (delta = 0.05 a euro, means over the worlds).
