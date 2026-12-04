# Track L -- what `prescribe`'s certificate said on each log

Written by `scripts/track_l_certificates.py` (its docstring has the method). The 30 logs of `track_l.md`, the CHC arm at its own settings: no `tolerance`, so no tube. Then the same fit with `tolerance` = 1 log-range of `Y`, its tube read against the SCM's structural equations, which are DCBO's, not CHC's. CHC fitted at float64.

## Summary

- Reproduction: 30 of 30 logs give the committed schedule and regret of `track_l.json` exactly.
- Losses to DCBO: 24 of 30 logs (stat 4, ind 10, nonstat 10).
- At the arm's settings: refused (not identified) 0; warned 23; any step certified 0. Certificate status: not_evaluated.
- With the tube: certified 1, partial 5, uncertified 24. Steps whose noise-free outcome lies outside the tube: 1 of 90; of them certified at 1 log-range 0, certifiable at any tolerance 0.
- Outcome by plan 39's TC1 rule: **scope limit**.

## The certificate at the arm's settings

| scm | seed | regret (committed) | CHC - DCBO | identification | certificate | certified horizon | trustworthy steps | lever_range_step | estimability | regret_status | warnings | explain() |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stat | 0 | 0.6023 (0.6023) | -0.3166 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | X +2.199; Z +0.008607 |
| stat | 1 | 0.9034 (0.9034) | +0.8883 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -1.595; X +0.01855 |
| stat | 2 | 0.6023 (0.6023) | +0.1607 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | X +2.079; Z +0.00766 |
| stat | 3 | 0.0000 (0.0000) | -0.6370 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | X -0.267; Z +0.0144 |
| stat | 4 | 0.9034 (0.9034) | -0.0083 | identified | not_evaluated | - | 0 | 1 | estimable | refused | lever_range | X -0.4586; Z -0.2276 |
| stat | 5 | 0.6023 (0.6023) | -0.0016 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | Z -1.303; X +0.2382 |
| stat | 6 | 0.0000 (0.0000) | -0.3036 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | X -1.648; Z +0.05285 |
| stat | 7 | 0.6023 (0.6023) | +0.2835 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | Z +0.5832; X +0.2746 |
| stat | 8 | 0.6023 (0.6023) | +0.4233 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | X +2.321; Z +0.3749 |
| stat | 9 | 0.3011 (0.3011) | -0.3443 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | X +2.422; Z +0.08759 |
| ind | 0 | 5.9473 (5.9473) | +3.0848 | identified | not_evaluated | - | 0 | - | estimable | refused | none | Z -0.4925; X +0.2511 |
| ind | 1 | 5.9839 (5.9839) | +3.5704 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -0.756; X -0.7444 |
| ind | 2 | 6.0206 (6.0206) | +2.5385 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | Z -1.381; X +0.4968 |
| ind | 3 | 5.9107 (5.9107) | +3.6371 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | X -1.038; Z -0.9603 |
| ind | 4 | 6.0206 (6.0206) | +3.4466 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | X +1.971; Z -0.3852 |
| ind | 5 | 5.9839 (5.9839) | +3.3062 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -2.11; X -0.8216 |
| ind | 6 | 5.9473 (5.9473) | +4.9205 | identified | not_evaluated | - | 0 | - | estimable | refused | none | X -2.294; Z +0.7816 |
| ind | 7 | 5.9107 (5.9107) | +2.7601 | identified | not_evaluated | - | 0 | - | estimable | refused | none | Z -0.593; X -0.0461 |
| ind | 8 | 5.9107 (5.9107) | +3.7862 | identified | not_evaluated | - | 0 | - | estimable | refused | none | Z -1.377; X -0.4774 |
| ind | 9 | 6.0206 (6.0206) | +3.1576 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -0.9112; X +0.7792 |
| nonstat | 0 | 11.3569 (11.3569) | +9.9986 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -3.291; X +0.04087 |
| nonstat | 1 | 5.1555 (5.1555) | +4.8550 | identified | not_evaluated | - | 0 | 1 | estimable | refused | lever_range x2 | Z -2.417; X +0.2081 |
| nonstat | 2 | 5.3569 (5.3569) | +4.0053 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -5.89; X +4.799 |
| nonstat | 3 | 11.3569 (11.3569) | +10.9677 | identified | not_evaluated | - | 0 | - | estimable | refused | none | Z -2.78; X +0.6887 |
| nonstat | 4 | 5.1555 (5.1555) | +2.1151 | identified | not_evaluated | - | 0 | 1 | estimable | refused | lever_range | X -12.6; Z +3.869 |
| nonstat | 5 | 5.3569 (5.3569) | +4.1439 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range x2 | X +9.209; Z -7.194 |
| nonstat | 6 | 11.3569 (11.3569) | +10.1154 | identified | not_evaluated | - | 0 | 0 | estimable | refused | lever_range | Z -1.571; X +0.2186 |
| nonstat | 7 | 15.3402 (15.3402) | +14.3057 | identified | not_evaluated | - | 0 | 1 | estimable | refused | lever_range | X -2.96; Z -0.7802 |
| nonstat | 8 | 11.3569 (11.3569) | +10.8342 | identified | not_evaluated | - | 0 | - | estimable | refused | none | Z -2.619; X +0.346 |
| nonstat | 9 | 5.3569 (5.3569) | +1.8641 | identified | not_evaluated | - | 0 | - | estimable | refused | none | X +5.677; Z -3.661 |

## The tube at `tolerance` = 1 log-range, against the SCM

Steps t = 0, 1, 2. `radius` is the tube at the state step t leads to; `|true - pred|` the noise-free outcome's distance from the predicted path; `coverage` the share of 4000 simulated plant paths inside the radius (the tube claims 0.95); `certifiable from` the least tolerance that certifies the step, `-` where `lever_range_step` ends the certificate first.

| scm | seed | tolerance | same plan | certificate | certified horizon | radius | |true - pred| | outside | coverage | certifiable from | warnings |
|---|---|---|---|---|---|---|---|---|---|---|---|
| stat | 0 | 5.242 | yes | uncertified | 0 | 20.62, 72.08, 162.38 | 0.37, 0.44, 0.93 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| stat | 1 | 7.410 | yes | uncertified | 0 | 15.99, 47.37, 94.99 | 0.51, 1.22, 2.09 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| stat | 2 | 5.979 | yes | uncertified | 0 | 7.58, 29.37, 67.55 | 0.13, 0.65, 1.01 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| stat | 3 | 9.094 | yes | uncertified | 0 | 5.36, 11.77, 19.95 | 1.76, 3.45, 5.05 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| stat | 4 | 5.162 | yes | uncertified | 0 | 8.43, 29.02, 93.19 | 0.85, 0.71, 2.34 | 0 | 1.000, 1.000, 1.000 | 8.43, -, - | lever_range |
| stat | 5 | 9.277 | yes | uncertified | 0 | 7.32, 19.37, 38.13 | 2.76, 2.26, 3.22 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| stat | 6 | 7.562 | yes | uncertified | 0 | 11.65, 26.38, 82.48 | 1.03, 1.57, 0.57 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| stat | 7 | 6.973 | yes | uncertified | 0 | 7.26, 18.39, 35.41 | 0.48, 1.49, 2.48 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| stat | 8 | 7.146 | yes | uncertified | 0 | 5.67, 20.14, 44.95 | 0.83, 0.15, 0.17 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| stat | 9 | 8.071 | yes | uncertified | 0 | 10.01, 27.05, 59.82 | 0.85, 0.10, 0.07 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| ind | 0 | 5.632 | yes | uncertified | 0 | 9.42, 32.39, 118.57 | 0.86, 3.05, 9.49 | 0 | 1.000, 1.000, 1.000 | 9.42, 32.39, 118.57 | none |
| ind | 1 | 5.767 | yes | uncertified | 0 | 5.94, 14.58, 30.31 | 1.19, 2.02, 3.09 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| ind | 2 | 7.351 | yes | uncertified | 0 | 6.57, 20.30, 55.23 | 1.26, 2.19, 4.28 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range x2 |
| ind | 3 | 7.885 | yes | uncertified | 0 | 9.60, 32.33, 76.15 | 0.97, 2.27, 4.01 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| ind | 4 | 6.571 | yes | uncertified | 0 | 8.63, 28.29, 70.91 | 2.62, 4.31, 6.92 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| ind | 5 | 6.108 | yes | uncertified | 0 | 9.51, 31.27, 79.99 | 1.71, 2.99, 5.46 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| ind | 6 | 6.473 | yes | uncertified | 0 | 6.50, 21.90, 64.99 | 1.41, 3.13, 6.28 | 0 | 1.000, 1.000, 1.000 | 6.50, 21.90, 64.99 | none |
| ind | 7 | 5.964 | yes | uncertified | 0 | 8.09, 15.75, 24.83 | 0.93, 2.16, 3.77 | 0 | 1.000, 1.000, 1.000 | 8.09, 15.75, 24.83 | none |
| ind | 8 | 5.784 | yes | uncertified | 0 | 9.41, 8.76, 8.90 | 1.24, 1.34, 1.32 | 0 | 1.000, 1.000, 1.000 | 9.41, 9.41, 9.41 | none |
| ind | 9 | 6.390 | yes | uncertified | 0 | 6.45, 13.93, 26.52 | 1.71, 2.46, 3.53 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| nonstat | 0 | 27.229 | yes | uncertified | 0 | 15.20, 37.61, 62.84 | 5.03, 6.46, 11.17 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| nonstat | 1 | 42.242 | yes | partial | 1 | 26.17, 67.27, 74.96 | 1.75, 5.17, 9.92 | 0 | 1.000, 1.000, 1.000 | 26.17, -, - | lever_range x2 |
| nonstat | 2 | 26.241 | yes | uncertified | 0 | 16.44, 43.90, 98.73 | 10.57, 0.49, 25.87 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| nonstat | 3 | 25.388 | yes | partial | 2 | 10.89, 23.49, 36.79 | 5.24, 6.71, 11.68 | 0 | 1.000, 1.000, 1.000 | 10.89, 23.49, 36.79 | none |
| nonstat | 4 | 323.498 | yes | partial | 1 | 163.75, 1405.96, 14151.77 | 8.01, 42.45, 337.46 | 0 | 1.000, 1.000, 1.000 | 163.75, -, - | lever_range |
| nonstat | 5 | 27.665 | yes | uncertified | 0 | 14.63, 46.12, 61.10 | 15.12, 0.80, 20.58 | 1 | 0.300, 1.000, 1.000 | -, -, - | lever_range x2 |
| nonstat | 6 | 27.325 | yes | uncertified | 0 | 13.87, 30.57, 58.58 | 4.57, 4.88, 9.42 | 0 | 1.000, 1.000, 1.000 | -, -, - | lever_range |
| nonstat | 7 | 325.004 | yes | partial | 1 | 15.22, 55.84, 128.33 | 3.86, 5.06, 9.66 | 0 | 1.000, 1.000, 1.000 | 15.22, -, - | lever_range |
| nonstat | 8 | 29.730 | yes | partial | 1 | 15.62, 31.68, 58.61 | 4.30, 6.20, 10.95 | 0 | 1.000, 1.000, 1.000 | 15.62, 31.68, 58.61 | none |
| nonstat | 9 | 33.319 | yes | certified | 3 | 14.63, 21.76, 21.69 | 9.99, 6.58, 12.75 | 0 | 1.000, 1.000, 1.000 | 14.63, 21.76, 21.76 | none |

## The regret against the four facade properties

`restriction` is property 2 (every lever at every step) along the arm's own path; `within do(X, Z)` the rest of its regret, properties 1, 3 and 4 together. `facade floor` is the regret of a plan that knows the SCM and minimises `sum_t Y_t` over `do(X, Z)`: properties 1 and 2 alone. `beyond floor` is the regret less the floor: what the log-only fit (3) in one control-affine, time-invariant class (4) costs. Property 3 is active on every log by design: the arm reads the log and runs no experiment. `corner`: every planned level on a bound of its box.

| facade plan | levels (X, Z) at t = 0, 1, 2 | regret | of it, restriction (2) |
|---|---|---|---|
| stat | (-4, -3); (-4, -3); (-4, -3) | 0.0000 | 0.0000 |
| ind | (0.993, 0.9965); (0.993, 0.9965); (0.993, 0.9965) | 0.0000 | 0.0000 |
| nonstat | (-4, -3); (-4, 3); (-4, 0) | 2.1555 | 2.1555 |

| scm | seed | regret | restriction (2) | within do(X, Z) (1, 3, 4) | facade floor (1, 2) | beyond floor (3, 4) | corner |
|---|---|---|---|---|---|---|---|
| stat | 0 | 0.6023 | 0.0000 | 0.6023 | 0.0000 | 0.6023 | yes |
| stat | 1 | 0.9034 | 0.0000 | 0.9034 | 0.0000 | 0.9034 | yes |
| stat | 2 | 0.6023 | 0.0000 | 0.6023 | 0.0000 | 0.6023 | yes |
| stat | 3 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | yes |
| stat | 4 | 0.9034 | 0.0000 | 0.9034 | 0.0000 | 0.9034 | yes |
| stat | 5 | 0.6023 | 0.0000 | 0.6023 | 0.0000 | 0.6023 | yes |
| stat | 6 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | yes |
| stat | 7 | 0.6023 | 0.0000 | 0.6023 | 0.0000 | 0.6023 | yes |
| stat | 8 | 0.6023 | 0.0000 | 0.6023 | 0.0000 | 0.6023 | yes |
| stat | 9 | 0.3011 | 0.0000 | 0.3011 | 0.0000 | 0.3011 | yes |
| ind | 0 | 5.9473 | 0.0000 | 5.9473 | 0.0000 | 5.9473 | yes |
| ind | 1 | 5.9839 | 0.0000 | 5.9839 | 0.0000 | 5.9839 | yes |
| ind | 2 | 6.0206 | 0.0000 | 6.0206 | 0.0000 | 6.0206 | yes |
| ind | 3 | 5.9107 | 0.0000 | 5.9107 | 0.0000 | 5.9107 | yes |
| ind | 4 | 6.0206 | 0.0000 | 6.0206 | 0.0000 | 6.0206 | yes |
| ind | 5 | 5.9839 | 0.0000 | 5.9839 | 0.0000 | 5.9839 | yes |
| ind | 6 | 5.9473 | 0.0000 | 5.9473 | 0.0000 | 5.9473 | yes |
| ind | 7 | 5.9107 | 0.0000 | 5.9107 | 0.0000 | 5.9107 | yes |
| ind | 8 | 5.9107 | 0.0000 | 5.9107 | 0.0000 | 5.9107 | yes |
| ind | 9 | 6.0206 | 0.0000 | 6.0206 | 0.0000 | 6.0206 | yes |
| nonstat | 0 | 11.3569 | 1.1722 | 10.1847 | 2.1555 | 9.2014 | yes |
| nonstat | 1 | 5.1555 | 2.1555 | 3.0000 | 2.1555 | 3.0000 | yes |
| nonstat | 2 | 5.3569 | 1.1722 | 4.1847 | 2.1555 | 3.2014 | yes |
| nonstat | 3 | 11.3569 | 1.1722 | 10.1847 | 2.1555 | 9.2014 | yes |
| nonstat | 4 | 5.1555 | 2.1555 | 3.0000 | 2.1555 | 3.0000 | yes |
| nonstat | 5 | 5.3569 | 1.1722 | 4.1847 | 2.1555 | 3.2014 | yes |
| nonstat | 6 | 11.3569 | 1.1722 | 10.1847 | 2.1555 | 9.2014 | yes |
| nonstat | 7 | 15.3402 | 5.1555 | 10.1847 | 2.1555 | 13.1847 | yes |
| nonstat | 8 | 11.3569 | 1.1722 | 10.1847 | 2.1555 | 9.2014 | yes |
| nonstat | 9 | 5.3569 | 1.1722 | 4.1847 | 2.1555 | 3.2014 | yes |

## Warnings at the arm's settings, verbatim

- stat seed 0, `lever_range`: the plan sets 'X' outside the range the panel logged, [-1.976, 2.234], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 0, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-1.798, 15.91], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 1, `lever_range`: the plan sets 'X' outside the range the panel logged, [-1.303, 2.518], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 2, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.441, 2.66], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 2, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.1459, 21.87], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 3, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.2645, 201], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 4, `lever_range`: the plan sets 'X' outside the range the panel logged, [-3.181, 1.818], first at step 1 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 5, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.161, 1.635], first at step 1 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 5, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.836, 15.09], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 6, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.553, 2.328], first at step 2 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 6, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-1.058, 19.43], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 7, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.887, 3.37], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 7, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.4026, 24.89], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 8, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.7086, 113.6], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- stat seed 9, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-0.1207, 178.7], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 1, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-1.594, 2.48], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 2, `lever_range`: the plan sets 'X' outside the range the panel logged, [-3.269, 3.164], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 2, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-2.323, 2.354], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 3, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-3.03, 1.754], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 4, `lever_range`: the plan sets 'X' outside the range the panel logged, [-3.148, 4.207], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 5, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-3.064, 2.2], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- ind seed 9, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.607, 3.637], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 0, `lever_range`: the plan sets 'X' outside the range the panel logged, [-1.976, 2.234], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 1, `lever_range`: the plan sets 'X' outside the range the panel logged, [-1.303, 2.518], first at step 2 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 1, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-7.982, 1.618], first at step 1 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 2, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.441, 2.66], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 4, `lever_range`: the plan sets 'X' outside the range the panel logged, [-3.181, 1.818], first at step 1 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 5, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.161, 1.635], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 5, `lever_range`: the plan sets 'Z' outside the range the panel logged, [-10.11, 2.494], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 6, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.553, 2.328], first at step 0 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there
- nonstat seed 7, `lever_range`: the plan sets 'X' outside the range the panel logged, [-2.887, 3.37], first at step 1 of 3; the fitted channel is extrapolated there, and the tube's error, read at the log's actions, does not price that, so the certified horizon ends there

## Scope statement

At the arm's settings `prescribe` is asked for no tolerance, so its certificate evaluates no tube: 30 of 30 logs read `not_evaluated` and `trustworthy_steps` 0. It identifies the effect from the SCM's within-slice graph on 30 of 30 logs and refuses none. A schedule with no certified step is the library's statement that nothing bounds its predicted path, not a claim that the plan is good.

Asked for a tube at 1 log-range, it certifies 9 steps on 6 logs, 6 of them losses, and every certified step holds the SCM's true outcome (simulated plant paths inside: at least 1.000). The true outcome leaves the tube at 1 step(s), each at or past `lever_range_step`, where the certificate ends: nonstat seed 5 step 0 (coverage 0.300, `lever_range_step` 0). The tube bounds the error of the predicted path, not the regret against DCBO's per-step optimum, which no certificate field bounds here (`regret_status` `refused` on 30 of 30). A certified plan can lose.

Of the losing logs' regret, 86% lies beyond what a plan that knew the SCM would lose under the facade's objective and its every-lever-every-step schedule: the cost of a log-only fit (property 3) in one control-affine, time-invariant class (property 4), whose plan is a vertex of the levers' box on 24 of 24 losing logs.
