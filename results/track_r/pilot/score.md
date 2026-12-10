Days every arm finished: 128. delta, 1 % of the status quo's mean revenue a day: 27724 cents.

| arm | mean revenue (cents) | mean accepted share | guardrail failures | below best-of-arms (cents) | best-of-arms days | played |
|---|---|---|---|---|---|---|
| status_quo | 2772360 | 0.2093 | 0 | 739326 | 0 | rule 128 |
| list_fare | 3239150 | 0.3927 | 0 | 272536 | 10 | rule 128 |
| predictive | 3443229 | 0.3472 | 0 | 68457 | 60 | planned 128 |
| naive_causal | 3241099 | 0.3489 | 0 | 270587 | 3 | planned 128 |
| chc | 3384596 | 0.3244 | 0 | 127091 | 48 | planned 128 |
| reference (reference) | 3211392 | 0.3949 | 0 | 300294 | 7 | planned 128 |

| difference | days | worlds | mean (cents) | sd (cents) | sd of world means (cents) | mean / delta |
|---|---|---|---|---|---|---|
| chc - status_quo | 128 | 8 | 612235 | 378875 | 314429 | +22.08 |
| chc - predictive | 128 | 8 | -58633 | 213257 | 144806 | -2.11 |
| chc - naive_causal | 128 | 8 | 143497 | 209661 | 159685 | +5.18 |
| reference - status_quo | 128 | 8 | 439032 | 310536 | 225697 | +15.84 |
| reference - predictive | 128 | 8 | -231837 | 205958 | 53886 | -8.36 |
| reference - naive_causal | 128 | 8 | -29707 | 176928 | 75419 | -1.07 |
