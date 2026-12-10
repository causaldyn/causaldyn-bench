pilot: read under no pre-registration

8 worlds, 128 days every arm finished. delta, 1 % of the status quo's mean revenue a day: 27724 cents. Hall's reader, one look, one-sided alpha 0.025.

| hypothesis | margin (cents) | mean (cents) | sd of world differences (cents) | interval (cents) | verdict | rival better, by Holm |
|---|---|---|---|---|---|---|
| chc - status_quo | 27724 | 612235 | 314429 | [400081, 808623] | CONFIRMED | no (level 1) |
| chc - predictive | 0 | -58633 | 144806 | [-187635, 18984] | INCONCLUSIVE | no (level 0.0752) |
| chc - naive_causal | 0 | 143497 | 159685 | [31490, 240196] | NOT REACHED | no (level 0.993) |

CHC's gain over the status quo is 1.395 of the reference's.

| arm | mean revenue (cents) | guardrail failures (days) | played |
|---|---|---|---|
| status_quo | 2772360 | 0 | rule 128 |
| list_fare | 3239150 | 0 | rule 128 |
| predictive | 3443229 | 0 | planned 128 |
| naive_causal | 3241099 | 0 | planned 128 |
| chc | 3384596 | 0 | planned 128 |
| reference | 3211392 | 0 | planned 128 |

Compute: 2.0 core-hours of CPU time, the runs at bench leaderboard-seeds-v1-26-g5ae8e42f2b5191a639d18e026281b6f6a70997e1-dirty and chc v1.7.0-43-g5649d282c62ea5b08d42584ad91c44392730acef.
