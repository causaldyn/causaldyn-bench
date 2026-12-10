delta: 27526 cents. One look, one-sided alpha 0.025, power 0.8. 8 scored days a world. A world costs 0.493 core-hours (0.5714 of the CPU time of a pilot world, over 8); the cap of 820 core-hours buys 1662 worlds.

| hypothesis | margin / delta | sd of world means / delta | its 80% upper bound | worlds needed | at its 80% upper bound | power at the cap | Hall's reader at the cap |
|---|---|---|---|---|---|---|---|
| chc - status_quo | 1 | 11.46 | 15.51 | 1032 | 1889 | 0.945 | 0.946 |
| chc - predictive | 0 | 5.21 | 7.05 | 213 | 390 | 1.000 | 1.000 |
| chc - naive_causal | 0 | 5.66 | 7.65 | 252 | 460 | 1.000 | 1.000 |

The run's worlds: 1032, 509 core-hours. Power there, by the distance of the truth from the margin (Hall's reader at 1 delta, 20000 draws):

| hypothesis | 0.5 delta | 1.0 delta | 2.0 delta | Hall's reader |
|---|---|---|---|---|
| chc - status_quo | 0.288 | 0.800 | 1.000 | 0.803 |
| chc - predictive | 0.870 | 1.000 | 1.000 | 1.000 |
| chc - naive_causal | 0.811 | 1.000 | 1.000 | 1.000 |

K2 (a hypothesis needs more worlds than the cap buys): does not fire.
