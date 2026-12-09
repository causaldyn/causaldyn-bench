# causaldyn-bench leaderboard

Frozen seeds 1..20 (20) in `results/leaderboard_seeds.json` (SHA-256 `ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d`, committed in d316eab and signed in tag `leaderboard-seeds-v1`), fixed before the first was run and leaving out what was seen before: seed 0. Each arm of a seeded track reads its mean over the seeds with a 95% percentile interval from 10000 paired bootstrap resamples of seeds, one resample shared by every arm, difference and in-sample score of the track, and its paired difference from the track's baseline: the arm less the baseline, seed by seed. Track L brings its own seeds. "single instance, no interval" marks a track with one deterministic instance, or Track E, whose latencies are the previous snapshot's, not re-timed: a timing needs a quiet machine. The last column is the previous snapshot, one run at seed 0 (`results/leaderboard_seed0.json`), beside for one release; Track A's is in-sample, the score the held-out one replaced.

## A-onestep  (metric: rmse, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the plant's own RK4 step); data generator: bench; seeds: 20

seeds 1..20 (20); baseline dlm

| rank | method | mean [95%] | minus baseline [95%] | in-sample mean [95%] | seed 0, previous snapshot |
|---|---|---|---|---|---|
| 1 | hybrid-CHC **(best)** | 0.0036 [0.0024, 0.0050] | -0.0380 [-0.0392, -0.0368] | 0.0008 [0.0005, 0.0012] | 0.0021 |
| 2 | dlm | 0.0417 [0.0407, 0.0426] | baseline | 0.0417 [0.0400, 0.0434] | 0.0447 |
| 3 | tree-surrogate | 0.0580 [0.0558, 0.0601] | 0.0163 [0.0140, 0.0185] | 0.0312 [0.0294, 0.0334] | 0.0335 |
| 4 | known-only | 0.0668 [0.0656, 0.0680] | 0.0252 [0.0246, 0.0257] | 0.0666 [0.0643, 0.0689] | 0.0701 |

## B-rollout  (metric: rmse, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the plant's own rollout); data generator: bench; seeds: 20

seeds 1..20 (20); baseline tree-surrogate

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | hybrid-CHC **(best)** | 0.0112 [0.0068, 0.0169] | -0.1829 [-0.2473, -0.1317] | 0.0317 |
| 2 | tree-surrogate | 0.1940 [0.1416, 0.2588] | baseline | 0.4652 |
| 3 | dlm | 0.2999 [0.2895, 0.3104] | 0.1059 [0.0490, 0.1512] | 0.3563 |
| 4 | known-only | 0.3008 [0.2677, 0.3372] | 0.1068 [0.0701, 0.1400] | 0.4676 |

## C-effect  (metric: ate_error, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the system's known `b_true`); data generator: chc; seeds: 20

seeds 1..20 (20); baseline naive

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | backdoor-CHC **(best)** | 0.0012 [0.0009, 0.0015] | -1.1973 [-1.1985, -1.1960] | 0.0015 |
| 2 | double-ml-CHC | 0.0012 [0.0009, 0.0015] | -1.1973 [-1.1985, -1.1960] | 0.0015 |
| 3 | naive | 1.1985 [1.1972, 1.1996] | baseline | 1.1998 |

## D-control  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: reference on pricing, monte-carlo on inventory, exact on support-shift (pricing: the controllers' own one-step rule at the true effect, a heuristic reference that two arms beat; inventory: the critical fractile of the true demand, scored on 5000 common draws; support-shift: the planner's descent on the true plant, convex there); data generator: chc; seeds: 20

seeds 1..20 (20); baseline pricing/predictive-all, inventory/predictive-all, support-shift/greedy

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | pricing/causal-CHC **(best)** | -0.0006 [-0.0014, 0.0003] | -0.0000 [-0.0000, 0.0000] | -0.0025 |
| 2 | pricing/predictive-all | -0.0006 [-0.0014, 0.0003] | baseline | -0.0025 |
| 3 | pricing/oracle | 0.0000 [0.0000, 0.0000] | 0.0006 [-0.0003, 0.0014] | 0.0000 |
| 4 | inventory/oracle | 0.0000 [0.0000, 0.0000] | -0.0000 [-0.0000, 0.0000] | 0.0000 |
| 5 | support-shift/oracle | 0.0000 [0.0000, 0.0000] | -7.4206 [-7.4206, -7.4206] | 0.0000 |
| 6 | inventory/predictive-all | 0.0000 [-0.0000, 0.0000] | baseline | 0.0000 |
| 7 | inventory/causal-CHC | 0.0000 [-0.0000, 0.0000] | 0.0000 [-0.0000, 0.0000] | 0.0000 |
| 8 | inventory/predictive-omitted | 1.1289 [1.1185, 1.1394] | 1.1289 [1.1185, 1.1394] | 1.0977 |
| 9 | support-shift/pessimistic | 2.3588 [2.3075, 2.4119] | -5.0618 [-5.1131, -5.0087] | 2.4284 |
| 10 | support-shift/greedy | 7.4206 [7.4206, 7.4206] | baseline | 7.4206 |
| 11 | pricing/predictive-omitted | 13792.7017 [13774.4135, 13811.2142] | 13792.7023 [13774.4145, 13811.2144] | 13735.4927 |

## D-planner  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: best-of-arms (the cheapest cell's realised cost, so the best arm reads 0); data generator: bench; seeds: 20

seeds 1..20 (20); baseline known_only/gradient

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | plant/gradient **(best)** | 0.0000 [0.0000, 0.0000] | -1.7168 [-1.7168, -1.7168] | 0.0000 |
| 2 | hybrid/gradient | 0.0013 [0.0007, 0.0021] | -1.7154 [-1.7161, -1.7146] | 0.0029 |
| 3 | plant/cem | 0.0018 [0.0007, 0.0032] | -1.7150 [-1.7161, -1.7136] | 0.0021 |
| 4 | hybrid/cem | 0.0031 [0.0019, 0.0047] | -1.7136 [-1.7149, -1.7121] | 0.0038 |
| 5 | known_only/gradient | 1.7168 [1.7168, 1.7168] | baseline | 1.7168 |
| 6 | known_only/cem | 1.7175 [1.7161, 1.7185] | 0.0007 [-0.0006, 0.0017] | 1.7179 |

## D-interference  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: self (the same bilevel ascent run for three times the steps, so equilibrium-CHC's reading holds by construction); data generator: bench; seeds: 20

seeds 1..20 (20); baseline no-incentive

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | equilibrium-CHC **(best)** | 0.0691 [0.0072, 0.1468] | -0.9898 [-1.1471, -0.8199] | 0.0000 |
| 2 | no-incentive | 1.0588 [0.8582, 1.2522] | baseline | 1.1451 |
| 3 | naive-uplift | 1.5463 [1.2984, 1.7847] | 0.4874 [0.2069, 0.7550] | 1.9274 |

## H-marketplace  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the market's optimum at equilibrium, found exactly with the vertex that certifies it); data generator: chc; seeds: 20

seeds 1..20 (20); baseline naive-causal

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | equilibrium-CHC expected **(best)** | 0.0346 [0.0143, 0.0585] | -1.4157 [-1.7601, -1.0718] | 0.1029 |
| 2 | equilibrium-CHC | 0.0974 [0.0750, 0.1193] | -1.3529 [-1.7018, -1.0020] | 0.1020 |
| 3 | naive-causal | 1.4503 [1.1003, 1.8010] | baseline | 3.4957 |
| 4 | predictive-MOPO | 1.9283 [1.7177, 2.1278] | 0.4780 [0.1956, 0.7640] | 3.2436 |

The markets are `SharedStateMarket(seed=s)` at the leaderboard's 20 seeds, 20 of the 30 that `results/track_h_markets_v4.md` scores in float32 (`just track-h`). **Not fresh:** that report published these markets before the leaderboard's seeds were frozen, scored on causal-hybrid-control 1.5.0; the rows above rescore them on causal-hybrid-control 1.6.0. Over the 30, equilibrium-CHC expected has less regret than both SUTVA planners on every one, and equilibrium-CHC on every one; the regrets run equilibrium-CHC expected from -0.000 to 0.175 (median 0.008), equilibrium-CHC from 0.001 to 0.225 (median 0.108), naive-causal from 0.303 to 3.496 (median 1.273), predictive-MOPO from 1.093 to 3.244 (median 2.168). On 30 markets drawn under `JAX_ENABLE_X64=1` (`results/track_h_markets_v4_x64.md`) equilibrium-CHC expected has less regret than both SUTVA planners on every one, and equilibrium-CHC on every one.

## I-sensitivity  (metric: worst-case closed-loop cost, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: none (a cost level, not a regret: the track scores an assumed sensitivity); data generator: chc; seeds: 20

seeds 1..20 (20); baseline certainty-equivalence

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | robust-CHC (Gamma=2.5) **(best)** | 4.8108 [4.7931, 4.8275] | -13.9818 [-13.9914, -13.9719] | 4.8401 |
| 2 | robust-CHC (Gamma=6.0, over) | 6.6814 [6.6775, 6.6851] | -12.1112 [-12.1372, -12.0843] | 6.6907 |
| 3 | robust-CHC (Gamma=1.3, under) | 14.5957 [14.5686, 14.6219] | -4.1968 [-4.1973, -4.1963] | 14.6428 |
| 4 | certainty-equivalence | 18.7925 [18.7653, 18.8190] | baseline | 18.8399 |

## F-structure  (metric: edge_f1, higher is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the VAR's known edge set); data generator: bench; seeds: 20

seeds 1..20 (20); baseline naive-correlation

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | chc-discovery **(best)** | 0.9771 [0.9608, 0.9933] | 0.6625 [0.6438, 0.6794] | 0.9333 |
| 2 | naive-correlation | 0.3146 [0.3034, 0.3258] | baseline | 0.2745 |

## F-payoff  (metric: ate_error, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the generator's effect, 1.0); data generator: bench; seeds: 20

seeds 1..20 (20); baseline naive-unadjusted

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | chc-discovery-adjusted **(best)** | 0.0022 [0.0015, 0.0030] | -1.2262 [-1.2278, -1.2248] | 0.0010 |
| 2 | naive-unadjusted | 1.2285 [1.2274, 1.2296] | baseline | 1.2276 |

## G-effect  (metric: irf_error, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the analytic response b a^(h-1)); data generator: bench; seeds: 20

seeds 1..20 (20); baseline local-projections

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | structured-toeplitz **(best)** | 0.0195 [0.0164, 0.0225] | -0.0067 [-0.0099, -0.0037] | 0.0145 |
| 2 | local-projections | 0.0261 [0.0227, 0.0297] | baseline | 0.0315 |
| 3 | naive-static | 0.6000 [0.6000, 0.6000] | 0.5739 [0.5703, 0.5773] | 0.6000 |

## G-payoff  (metric: track_error, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the target itself, reached through the known kernel); data generator: bench; seeds: 20

seeds 1..20 (20); baseline one-step

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | chc-irf **(best)** | 0.0280 [0.0214, 0.0351] | -0.9693 [-0.9791, -0.9585] | 0.0326 |
| 2 | one-step | 0.9974 [0.9919, 1.0029] | baseline | 1.0049 |

## K-delay  (metric: |tau_hat - tau|, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the plant's delay, 1.0); data generator: bench; seeds: 20

seeds 1..20 (20); baseline local-projection

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | adjusted-LP-refined **(best)** | 0.0450 [0.0374, 0.0524] | -0.3550 [-0.3626, -0.3476] | 0.0672 |
| 2 | adjusted-LP | 0.1000 [0.1000, 0.1000] | -0.3000 [-0.3000, -0.3000] | 0.1000 |
| 3 | cross-correlation | 0.4000 [0.4000, 0.4000] | 0.0000 [0.0000, 0.0000] | 0.4000 |
| 4 | local-projection | 0.4000 [0.4000, 0.4000] | baseline | 0.4000 |

## K-payoff  (metric: closed-loop regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (exact on a grid: the cheapest gain at the true delay on the 400-point grid every arm picks its gain from); data generator: bench; seeds: 20

seeds 1..20 (20); baseline local-projection

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | oracle **(best)** | 0.0000 [0.0000, 0.0000] | -0.6768 [-0.6768, -0.6768] | 0.0000 |
| 2 | adjusted-LP-refined | 0.0031 [0.0022, 0.0041] | -0.6737 [-0.6747, -0.6727] | 0.0067 |
| 3 | adjusted-LP | 0.0162 [0.0162, 0.0162] | -0.6606 [-0.6606, -0.6606] | 0.0162 |
| 4 | cross-correlation | 0.6768 [0.6768, 0.6768] | 0.0000 [0.0000, 0.0000] | 0.6768 |
| 5 | local-projection | 0.6768 [0.6768, 0.6768] | baseline | 0.6768 |
| 6 | delay-blind | 18953.5046 [18953.5046, 18953.5046] | 18952.8277 [18952.8277, 18952.8277] | 18953.5046 |

## N-fold-direct  (metric: MSE / random unit folds (2 clusters), lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the generator's coefficient, 1.0); data generator: chc; seeds: 20

seeds 1..20 (20); baseline random units

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | random rows **(best)** | 0.8800 [0.8395, 0.9207] | -0.1200 [-0.1605, -0.0793] | 0.8396 |
| 2 | designed folds (chc) | 0.9295 [0.8849, 0.9767] | -0.0705 [-0.1151, -0.0233] | 0.8832 |
| 3 | random units | 1.0000 [1.0000, 1.0000] | baseline | 1.0000 |
| 4 | contiguous folds | 1.2601 [1.1879, 1.3338] | 0.2601 [0.1879, 0.3338] | 1.2837 |
| 5 | neighbour exclusion | 1.6183 [1.5146, 1.7265] | 0.6183 [0.5146, 0.7265] | 1.6077 |

## N-fold-spillover  (metric: MSE / random unit folds (2 clusters), lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: exact (the generator's coefficient, 0.6); data generator: chc; seeds: 20

seeds 1..20 (20); baseline random units

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | random rows **(best)** | 0.9330 [0.9147, 0.9505] | -0.0670 [-0.0853, -0.0495] | 0.9232 |
| 2 | designed folds (chc) | 0.9895 [0.9655, 1.0141] | -0.0105 [-0.0345, 0.0141] | 1.0034 |
| 3 | random units | 1.0000 [1.0000, 1.0000] | baseline | 1.0000 |
| 4 | contiguous folds | 1.2709 [1.2302, 1.3116] | 0.2709 [0.2302, 0.3116] | 1.3304 |
| 5 | neighbour exclusion | 1.5360 [1.4745, 1.5984] | 0.5360 [0.4745, 0.5984] | 1.6310 |

## M-allocation  (metric: lift, higher is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: none (a lift, not a regret: no optimum is computed); data generator: chc; seeds: 20

seeds 1..20 (20); baseline myopic-greedy

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | CHC-adjusted **(best)** | 48.7969 [48.3082, 49.3147] | 0.5410 [0.1669, 0.8782] | 48.4308 |
| 2 | myopic-greedy | 48.2559 [47.6450, 48.8872] | baseline | 47.7267 |
| 3 | equal-split | 45.7800 [45.1987, 46.3505] | -2.4758 [-2.6132, -2.3571] | 45.3731 |
| 4 | naive-MMM | 35.1207 [33.8304, 36.3167] | -13.1352 [-14.4695, -11.8697] | 37.1418 |

## D-adaptive-cv  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: self (the same MPC run for three times the steps, so CHC-MPC's reading holds by construction); data generator: bench; seeds: 1

single instance, no interval; baseline myopic

| rank | method | value | minus baseline | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | CHC-MPC **(best)** | 0.0000 | -166.0176 | 0.0000 |
| 2 | myopic | 166.0176 | baseline | 166.0176 |
| 3 | uniform | 330.3924 | 164.3748 | 330.3924 |

## L-dcbo-stat  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: independent (the best response to the arm's own history, a grid search refined past the reference's 100-point grid on the noise-free SCM, with no bound on its gap); data generator: third-party; seeds: 10

seeds 0..9 (10) (the track's own); baseline DCBO

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | ABO **(best)** | 0.0635 [0.0285, 0.1034] | -0.4340 [-0.6101, -0.2501] | 0.0635 |
| 2 | BO | 0.2678 [0.1698, 0.3694] | -0.2296 [-0.4471, 0.0051] | 0.2678 |
| 3 | CBO | 0.3946 [0.2726, 0.5425] | -0.1029 [-0.2009, 0.0006] | 0.3946 |
| 4 | DCBO | 0.4975 [0.3202, 0.6740] | baseline | 0.4975 |
| 5 | CHC-prescribe | 0.5420 [0.3312, 0.7227] | 0.0446 [-0.2160, 0.3170] | 0.5420 |

CHC-prescribe fitted at float32, the precision this page ran at; `results/track_l.md` fits it at float64 (`just track-l`) and reads 0.5119.

## L-dcbo-ind  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: independent (the best response to the arm's own history, a grid search refined past the reference's 100-point grid on the noise-free SCM, with no bound on its gap); data generator: third-party; seeds: 10

seeds 0..9 (10) (the track's own); baseline DCBO

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | ABO **(best)** | 1.1738 [0.8297, 1.5019] | -1.3711 [-1.8786, -0.8403] | 1.1738 |
| 2 | BO | 1.9343 [1.5176, 2.3597] | -0.6105 [-1.2110, -0.0282] | 1.9343 |
| 3 | CBO | 2.4026 [2.0546, 2.8101] | -0.1423 [-0.5925, 0.3842] | 2.4026 |
| 4 | DCBO | 2.5448 [2.1229, 2.9033] | baseline | 2.5448 |
| 5 | CHC-prescribe | 5.9656 [5.9400, 5.9913] | 3.4208 [3.0683, 3.8328] | 5.9656 |

CHC-prescribe fitted at float32, the precision this page ran at; `results/track_l.md` fits it at float64 (`just track-l`) and reads 5.9656.

## L-dcbo-nonstat  (metric: regret, lower is better)

pre-registration results/leaderboard_seeds.json, SHA-256 ec079a6611c6e4445a2ade577142484d6294eff4f8c51ccec8e650000e55d67d, frozen in d316eab, signed tag leaderboard-seeds-v1

oracle: independent (the best response to the arm's own history, a grid search refined past the reference's 100-point grid on the noise-free SCM, with no bound on its gap); data generator: third-party; seeds: 10

seeds 0..9 (10) (the track's own); baseline DCBO

| rank | method | mean [95%] | minus baseline [95%] | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | DCBO **(best)** | 1.3945 [0.8323, 2.0640] | baseline | 1.3945 |
| 2 | CBO | 1.5363 [1.2704, 1.8372] | 0.1418 [-0.5086, 0.8017] | 1.5363 |
| 3 | ABO | 4.1100 [3.3372, 4.9551] | 2.7155 [2.0672, 3.4243] | 4.1100 |
| 4 | BO | 4.1599 [3.3472, 5.0685] | 2.7654 [2.1943, 3.3309] | 4.1599 |
| 5 | CHC-prescribe | 8.7150 [6.4965, 10.9335] | 7.3205 [4.8057, 9.8333] | 8.7150 |

CHC-prescribe fitted at float32, the precision this page ran at; `results/track_l.md` fits it at float64 (`just track-l`) and reads 8.7150.

## E-systems  (metric: solve_ms, lower is better)

not pre-registered (exploratory)

oracle: none (a latency, not a regret); data generator: bench; seeds: 1

single instance, no interval; baseline known-only

| rank | method | value | minus baseline | seed 0, previous snapshot |
|---|---|---|---|---|
| 1 | known-only **(best)** | 0.6366 | baseline | 0.6366 |
| 2 | hybrid-CHC | 5.9378 | 5.3012 | 5.9378 |

