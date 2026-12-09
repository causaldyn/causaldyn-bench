# Float32 against x64 on one pinned instance

causaldyn-bench `causaldyn_bench.precision` (`just precision`), causal-hybrid-control 1.6.0, jax 0.12.1, CPU. Seed 1, the first frozen seed of `results/leaderboard_seeds.json`, for every seeded track of the board, seed 1 of their own seeds for Track L and Track J, and the adaptive-CV task's one instance. Each instance is drawn once at float64; the float32 run reads its cast (`pin_draws`), and each instance's draws hash alike at the two precisions, so a gap is the precision's, not another draw's. x64 is the reference: gap is float32 less x64. Fit and plan run at each precision in a process of its own (`results/precision_runs/`). The board's own seed-1 row, float32 on its own float32 draw, is beside for scale where the board has the arm. A rank is 1 plus the arms strictly better, so a tie shares it.

## Per track

| track | metric | draws pinned | max abs gap | rank changes |
|---|---|---|---|---|
| A-onestep | rmse | 10 | 1.96e-05 | none |
| B-rollout | rmse | 12 | 6.19e-03 | none |
| C-effect | ate_error | 6 | 2.91e-07 | none |
| D-control | regret | 13 | 6.02e-02 | none |
| D-planner | regret | 100 | 1.75e-03 | none |
| D-interference | regret | 2439 | 1.43e-06 | none |
| H-marketplace | regret | 1248 | 5.69e-06 | equilibrium-CHC expected: 1 -> 2; equilibrium-CHC: 2 -> 1 |
| I-sensitivity | worst-case closed-loop cost | 0 | 0.00e+00 | none |
| F-structure | edge_f1 | 0 | 0.00e+00 | none |
| F-payoff | ate_error | 0 | 2.36e-06 | none |
| G-effect | irf_error | 0 | 1.71e-07 | none |
| G-payoff | track_error | 0 | 3.36e-07 | none |
| K-delay | \|tau_hat - tau\| | 0 | 5.13e-08 | none |
| K-payoff | closed-loop regret | 0 | 2.99e-04 | none |
| N-fold-direct | MSE / random unit folds (2 clusters) | 1200 | 1.04e-06 | none |
| N-fold-spillover | MSE / random unit folds (2 clusters) | 1200 | 1.02e-06 | none |
| M-allocation | regret | 15 | 4.71e-02 | none |
| D-adaptive-cv | regret | 0 | 1.12e-03 | none |
| L-dcbo-stat | regret | 23 | 0.00e+00 | none |
| L-dcbo-ind | regret | 23 | 0.00e+00 | none |
| L-dcbo-nonstat | regret | 23 | 0.00e+00 | none |
| J-causal-identification-pendulum | control_gain_error | 14 | 5.10e-06 | random-adjusted: 1 -> 2; reactive-adjusted: 2 -> 1 |

Draws pinned counts the instance's `jax.random` draws; A, B and D-planner add the 10 of the dynamics fit they share. Zero means the instance is drawn in numpy, float64 at both precisions, or draws nothing.

## Error against the exact truth

| track | method | x64 | float32 |
|---|---|---|---|
| C-effect | backdoor-CHC | 1.885e-04 | 1.882e-04 |
| C-effect | double-ml-CHC | 2.019e-04 | 2.019e-04 |
| C-effect | naive | 1.201e+00 | 1.201e+00 |
| G-effect | structured-toeplitz | 1.101e-02 | 1.101e-02 |
| G-effect | local-projections | 2.311e-02 | 2.311e-02 |
| G-effect | naive-static | 6.000e-01 | 6.000e-01 |
| G-payoff | chc-irf | 4.736e-03 | 4.736e-03 |
| G-payoff | one-step | 1.003e+00 | 1.003e+00 |
| J-causal-identification-pendulum | random-adjusted | 9.436e-10 | 3.099e-06 |
| J-causal-identification-pendulum | reactive-adjusted | 2.896e-09 | 1.192e-06 |
| J-causal-identification-pendulum | random-naive | 1.361e-01 | 1.361e-01 |
| J-causal-identification-pendulum | reactive-naive | 3.973e+00 | 3.973e+00 |

## Arms

### A-onestep  (metric: rmse, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| hybrid-CHC | 0.00712759 | 0.00714724 | 1.96e-05 | 1 | 1 | 0.000930773 |
| dlm | 0.047132 | 0.047132 | 6.97e-09 | 2 | 2 | 0.0419782 |
| tree-surrogate | 0.0630374 | 0.0630374 | 6.68e-09 | 3 | 3 | 0.0599299 |
| known-only | 0.0706006 | 0.0706006 | 9.99e-09 | 4 | 4 | 0.0671391 |

### B-rollout  (metric: rmse, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| hybrid-CHC | 0.0150564 | 0.00886758 | -6.19e-03 | 1 | 1 | 0.00816846 |
| tree-surrogate | 0.137737 | 0.137737 | 6.21e-08 | 2 | 2 | 0.181243 |
| dlm | 0.300046 | 0.300046 | 6.26e-09 | 3 | 3 | 0.298434 |
| known-only | 0.334315 | 0.334315 | 6.22e-08 | 4 | 4 | 0.2639 |

### C-effect  (metric: ate_error, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| backdoor-CHC | 0.000188463 | 0.000188172 | -2.91e-07 | 1 | 1 | 0.000513077 |
| double-ml-CHC | 0.000201932 | 0.000201881 | -5.10e-08 | 2 | 2 | 0.000556111 |
| naive | 1.20078 | 1.20078 | 1.31e-07 | 3 | 3 | 1.19873 |

### D-control  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| inventory/causal-CHC | -3.39233e-06 | -3.39746e-06 | -5.14e-09 | 1 | 1 | -5.36442e-07 |
| inventory/predictive-all | -3.22804e-06 | -3.21865e-06 | 9.39e-09 | 2 | 2 | -5.36442e-07 |
| inventory/oracle | 0 | 0 | 0.00e+00 | 3 | 3 | 0 |
| support-shift/oracle | 0 | 0 | 0.00e+00 | 3 | 3 | 0 |
| pricing/oracle | 7.10543e-15 | 7.10543e-15 | 0.00e+00 | 5 | 5 | 7.10543e-15 |
| pricing/true-effect-rule | 0.00102764 | 0.00102764 | 0.00e+00 | 6 | 6 | 0.00102764 |
| pricing/predictive-all | 0.00109353 | 0.00109331 | -2.17e-07 | 7 | 7 | 0.000850462 |
| pricing/causal-CHC | 0.00109694 | 0.00109683 | -1.09e-07 | 8 | 8 | 0.000850969 |
| inventory/predictive-omitted | 1.1358 | 1.1358 | -5.35e-07 | 9 | 9 | 1.1324 |
| support-shift/pessimistic | 2.45096 | 2.45091 | -5.48e-05 | 10 | 10 | 2.2522 |
| support-shift/greedy | 7.36041 | 7.42059 | 6.02e-02 | 11 | 11 | 7.42059 |
| pricing/predictive-omitted | 13800.7 | 13800.7 | -3.08e-04 | 12 | 12 | 13803.1 |

### D-planner  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| plant/gradient | 0 | 0 | 0.00e+00 | 1 | 1 | 0 |
| plant/cem | 3.41538e-06 | 3.8147e-06 | 3.99e-07 | 2 | 2 | 2.86102e-06 |
| hybrid/cem | 0.000815558 | 0.000596046 | -2.20e-04 | 3 | 3 | 0.000144958 |
| hybrid/gradient | 0.00082653 | 0.000629425 | -1.97e-04 | 4 | 4 | 0.000159264 |
| known_only/cem | 1.69535 | 1.6953 | -4.94e-05 | 5 | 5 | 1.71878 |
| known_only/gradient | 1.71851 | 1.71676 | -1.75e-03 | 6 | 6 | 1.71676 |

### D-interference  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| equilibrium-CHC | -8.88178e-16 | -1.43051e-06 | -1.43e-06 | 1 | 1 | 0.0196733 |
| naive-uplift | 1.41977 | 1.41977 | 3.00e-07 | 2 | 2 | 2.26359 |
| no-incentive | 1.42688 | 1.42688 | -3.71e-07 | 3 | 3 | 1.19908 |

### H-marketplace  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| equilibrium-CHC expected | 0.0277413 | 0.0277395 | -1.77e-06 | 1 | 2 | 9.53674e-07 |
| equilibrium-CHC | 0.0277443 | 0.0277386 | -5.69e-06 | 2 | 1 | 0.120241 |
| naive-causal | 1.41786 | 1.41786 | 5.85e-07 | 3 | 3 | 1.06095 |
| predictive-MOPO | 2.74188 | 2.74189 | 9.34e-07 | 4 | 4 | 1.60993 |

### I-sensitivity  (metric: worst-case closed-loop cost, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| robust-CHC (Gamma=2.5) | 4.75039 | 4.75039 | 0.00e+00 | 1 | 1 | 4.75039 |
| robust-CHC (Gamma=6.0, over) | 6.69106 | 6.69106 | 0.00e+00 | 2 | 2 | 6.69106 |
| robust-CHC (Gamma=1.3, under) | 14.506 | 14.506 | 0.00e+00 | 3 | 3 | 14.506 |
| certainty-equivalence | 18.702 | 18.702 | 0.00e+00 | 4 | 4 | 18.702 |

### F-structure  (metric: edge_f1, higher is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| chc-discovery | 0.875 | 0.875 | 0.00e+00 | 1 | 1 | 0.875 |
| naive-correlation | 0.318182 | 0.318182 | 0.00e+00 | 2 | 2 | 0.318182 |

### F-payoff  (metric: ate_error, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| chc-discovery-adjusted | 0.0042359 | 0.00423354 | -2.36e-06 | 1 | 1 | 0.00423354 |
| naive-unadjusted | 1.22791 | 1.22791 | -3.75e-08 | 2 | 2 | 1.22791 |

### G-effect  (metric: irf_error, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| structured-toeplitz | 0.0110066 | 0.0110068 | 1.71e-07 | 1 | 1 | 0.0110068 |
| local-projections | 0.0231078 | 0.0231079 | 5.08e-08 | 2 | 2 | 0.0231079 |
| naive-static | 0.6 | 0.6 | 0.00e+00 | 3 | 3 | 0.6 |

### G-payoff  (metric: track_error, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| chc-irf | 0.00473624 | 0.00473612 | -1.18e-07 | 1 | 1 | 0.00473612 |
| one-step | 1.00321 | 1.00321 | -3.36e-07 | 2 | 2 | 1.00321 |

### K-delay  (metric: |tau_hat - tau|, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| adjusted-LP-refined | 0.0528831 | 0.0528831 | 5.13e-08 | 1 | 1 | 0.0528831 |
| adjusted-LP | 0.1 | 0.1 | 0.00e+00 | 2 | 2 | 0.1 |
| cross-correlation | 0.4 | 0.4 | 0.00e+00 | 3 | 3 | 0.4 |
| local-projection | 0.4 | 0.4 | 0.00e+00 | 3 | 3 | 0.4 |

### K-payoff  (metric: closed-loop regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| oracle | 0 | 0 | 0.00e+00 | 1 | 1 | 0 |
| adjusted-LP-refined | 0.00274775 | 0.00274821 | 4.56e-07 | 2 | 2 | 0.00274821 |
| adjusted-LP | 0.0162079 | 0.0162099 | 2.00e-06 | 3 | 3 | 0.0162099 |
| cross-correlation | 0.676838 | 0.676839 | 9.22e-07 | 4 | 4 | 0.676839 |
| local-projection | 0.676838 | 0.676839 | 9.22e-07 | 4 | 4 | 0.676839 |
| delay-blind | 18953.5 | 18953.5 | 2.99e-04 | 6 | 6 | 18953.5 |

### N-fold-direct  (metric: MSE / random unit folds (2 clusters), lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| random rows | 0.891747 | 0.891748 | 1.04e-06 | 1 | 1 | 0.893142 |
| random units | 1 | 1 | 0.00e+00 | 2 | 2 | 1 |
| designed folds (chc) | 1.00678 | 1.00678 | 3.35e-07 | 3 | 3 | 0.926358 |
| contiguous folds | 1.18586 | 1.18586 | 4.18e-07 | 4 | 4 | 1.20884 |
| neighbour exclusion | 1.45625 | 1.45625 | 7.57e-07 | 5 | 5 | 1.55705 |

### N-fold-spillover  (metric: MSE / random unit folds (2 clusters), lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| random rows | 0.904331 | 0.90433 | -1.64e-07 | 1 | 1 | 0.847899 |
| random units | 1 | 1 | 0.00e+00 | 2 | 2 | 1 |
| designed folds (chc) | 1.03946 | 1.03946 | -5.76e-07 | 3 | 3 | 1.03495 |
| contiguous folds | 1.30513 | 1.30513 | -1.02e-06 | 4 | 4 | 1.14252 |
| neighbour exclusion | 1.49573 | 1.49573 | -8.30e-07 | 5 | 5 | 1.402 |

### M-allocation  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| CHC-adjusted | 2.25212 | 2.2597 | 7.58e-03 | 1 | 1 | 2.2597 |
| myopic-greedy | 3.80425 | 3.79534 | -8.92e-03 | 2 | 2 | 3.79534 |
| equal-split | 6.49383 | 6.49225 | -1.58e-03 | 3 | 3 | 6.49225 |
| naive-MMM | 7.35255 | 7.39969 | 4.71e-02 | 4 | 4 | 7.39969 |

### D-adaptive-cv  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| CHC-MPC | 1.07014 | 1.07126 | 1.12e-03 | 1 | 1 |  |
| myopic | 167.089 | 167.089 | 5.52e-06 | 2 | 2 |  |
| uniform | 331.464 | 331.464 | -4.54e-05 | 3 | 3 |  |

### L-dcbo-stat  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| ABO | 0.00837307 | 0.00837307 | 0.00e+00 | 1 | 1 |  |
| DCBO | 0.0150457 | 0.0150457 | 0.00e+00 | 2 | 2 |  |
| CBO | 0.181096 | 0.181096 | 0.00e+00 | 3 | 3 |  |
| BO | 0.308663 | 0.308663 | 0.00e+00 | 4 | 4 |  |
| CHC-prescribe | 0.903379 | 0.903379 | 0.00e+00 | 5 | 5 |  |

### L-dcbo-ind  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| ABO | 1.50463 | 1.50463 | 0.00e+00 | 1 | 1 |  |
| BO | 1.63382 | 1.63382 | 0.00e+00 | 2 | 2 |  |
| CBO | 2.10451 | 2.10451 | 0.00e+00 | 3 | 3 |  |
| DCBO | 2.41349 | 2.41349 | 0.00e+00 | 4 | 4 |  |
| CHC-prescribe | 5.98393 | 5.98393 | 0.00e+00 | 5 | 5 |  |

### L-dcbo-nonstat  (metric: regret, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| DCBO | 0.300522 | 0.300522 | 0.00e+00 | 1 | 1 |  |
| CBO | 1.53789 | 1.53789 | 0.00e+00 | 2 | 2 |  |
| ABO | 2.77635 | 2.77635 | 0.00e+00 | 3 | 3 |  |
| BO | 3.14045 | 3.14045 | 0.00e+00 | 4 | 4 |  |
| CHC-prescribe | 5.15551 | 5.15551 | 0.00e+00 | 5 | 5 |  |

### J-causal-identification-pendulum  (metric: control_gain_error, lower is better)

| method | x64 | float32 | gap | rank x64 | rank float32 | board seed 1, float32 |
|---|---|---|---|---|---|---|
| random-adjusted | 9.43609e-10 | 3.09944e-06 | 3.10e-06 | 1 | 2 |  |
| reactive-adjusted | 2.89573e-09 | 1.19209e-06 | 1.19e-06 | 2 | 1 |  |
| random-naive | 0.136102 | 0.136107 | 5.10e-06 | 3 | 3 |  |
| reactive-naive | 3.97345 | 3.97345 | 2.23e-07 | 4 | 4 |  |

## Not pinned

- **E-systems**: a latency, not a draw: the precision changes the compiled kernels being timed, and a timing needs a quiet machine, so the board keeps its old latencies.
- **D-causal and the BOPTEST tracks**: the instance is a live emulator's trajectory served by BOPTEST-Service: no seed draws it, the service is outside this process, and its float32 run was retracted (README).
- **M v2's external arms (Meridian, PyMC-Marketing, Robyn, Orbit)**: each is fitted in an environment of its own at its own precision; the bench's JAX flag reaches neither the arm's sampler nor its arithmetic.
- **Tracks O, P, Q, M v2 and the paper tables**: pinnable, not pinned here: each is a report of its own, 64-bit by its recipe, over hundreds of replicates rather than one instance.
