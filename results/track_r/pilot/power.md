delta: 27724 cents. One look, one-sided alpha 0.025, power 0.8. 16 scored days a world. A world costs 0.863 core-hours (1 of the CPU time of a pilot world, over 8); the cap of 820 core-hours buys 950 worlds.

| hypothesis | margin / delta | sd of world means / delta | its 80% upper bound | worlds needed | at its 80% upper bound | power at the cap | Hall's reader at the cap |
|---|---|---|---|---|---|---|---|
| chc - status_quo | 1 | 11.34 | 15.35 | 1010 | 1849 | 0.776 | 0.775 |
| chc - predictive | 0 | 5.22 | 7.07 | 215 | 393 | 1.000 | 1.000 |
| chc - naive_causal | 0 | 5.76 | 7.79 | 261 | 477 | 1.000 | 1.000 |

The run's worlds: 1010, 872 core-hours. Power there, by the distance of the truth from the margin (Hall's reader at 1 delta, 20000 draws):

| hypothesis | 0.5 delta | 1.0 delta | 2.0 delta | Hall's reader |
|---|---|---|---|---|
| chc - status_quo | 0.288 | 0.800 | 1.000 | 0.800 |
| chc - predictive | 0.860 | 1.000 | 1.000 | 1.000 |
| chc - naive_causal | 0.788 | 1.000 | 1.000 | 1.000 |

K2 (a hypothesis needs more worlds than the cap buys): fires: no freeze.
