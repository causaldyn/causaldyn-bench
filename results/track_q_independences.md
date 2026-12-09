# Track Q — the independences the wrong graph asserts

200 panels a world (`causaldyn_bench.graph_independence`), Track Q version 3's fitted panels (seed 20261026), on each the graphs' lists of conditional independences among the columns at two adjacent periods, each statement one `gcm_test` (degree 2, the units as clusters, 9999 sign changes), Holm over a list at 0.05 familywise. Rates are the share of panels on which Holm rejects any statement of the list, Clopper-Pearson 95%. By construction, the worlds are CHC's (R19): the track measures whether these tests see what these graph errors leave in a panel, not how common the errors are.

**The d-separation oracle.** `CausalGraph.d_separated` against brute force over the skeleton's simple paths, on 400 random DAGs of 2 to 7 nodes: 0 disagreements in 9063 queries.

## The gate

Kill if the attributed list stops no world beyond the logger check's and the dither contrast's, or if the size passes 0.07. A world is stopped where its rate's lower end is above 0.07.

* The logger check stops confounder AR (`results/track_q.json`, its gate); the dither contrast confounder AR, mediator, collider latent (`results/track_q_v3.json`).
* The attributed list stops chase, sticky, confounder AR, collider observed, collider latent, non-ancestor; beyond both: chase, sticky, collider observed, non-ancestor. The wrong graph's full list stops chase, sticky, confounder AR, collider observed, collider latent, non-ancestor.
* **The size**, the full list on each world's own graph, pooled over the nine worlds: 0.053 [0.043, 0.065] over 1800 panels, SE 0.0053; at most 0.07: yes.
* **Each statement alone** on the null lists, the share of panels where its p is at most 0.05: 0.0510 on average over 250 statements and the nine worlds, from 0.010 to 0.115.

**Step 1, read as the plan states it (a world is stopped where the attributed list rejects): pass. Read as Track Q counts the earlier stops (the stop beats a random one): kill.**

**What the pass does not say.** The two earlier counts are of worlds where the stop removed the plans' failures more often than it refused sound claims (one-sided Fisher exact p at 0.05, version 3's stop table); the count above is of worlds where the test rejects. Version 3's plans in the worlds beyond fail on chase 24/400, sticky 16/200, collider observed 23/400, non-ancestor 44/400 of the replicates with a claim (the true and the wrong graph's, as its stop table counts them), the control none on 18/200. Read as Track Q's stop, the full list removes failures beyond chance in collider latent (the table's last column).

## By world

Statements per list: attributed (the wrong graph's that the world breaks), the wrong graph's full list, Track Q's true graph's, the world's own graph's. Rates are each list's on the same panels. The gate column is version 3's stop table (failed, removed / sound, refused / one-sided Fisher p) with the full list's rejection as the stop, the true graph's list on the true graph's plans and the wrong graph's on the wrong one's.

| world | statements | attributed | wrong, full | Track Q true, full | own graph (null) | full list as the stop |
|---|---|---|---|---|---|---|
| none | 0/21/21/21 | 0.000 [0.000, 0.018] | 0.055 [0.028, 0.096] | 0.055 [0.028, 0.096] | 0.055 [0.028, 0.096] | 18, 1 / 182, 10 / 0.66 |
| chase | 2/21/19/19 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.050 [0.024, 0.090] | 0.050 [0.024, 0.090] | 24, 12 / 376, 198 / 0.68 |
| sticky | 5/21/21/18 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.065 [0.035, 0.109] | 16, 16 / 184, 184 / 1 |
| confounder | 0/21/35/35 | 0.000 [0.000, 0.018] | 0.050 [0.024, 0.090] | 0.055 [0.028, 0.096] | 0.055 [0.028, 0.096] | 159, 10 / 241, 11 / 0.3 |
| confounder AR | 6/21/35/32 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.050 [0.024, 0.090] | 5, 5 / 395, 395 / 1 |
| mediator | 0/35/35/35 | 0.000 [0.000, 0.018] | 0.050 [0.024, 0.090] | 0.055 [0.028, 0.096] | 0.055 [0.028, 0.096] | 222, 14 / 178, 7 / 0.2 |
| collider observed | 2/34/34/34 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.055 [0.028, 0.096] | 0.055 [0.028, 0.096] | 23, 12 / 377, 199 / 0.61 |
| collider latent | 1/36/35/35 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.035 [0.014, 0.071] | 0.035 [0.014, 0.071] | 216, 200 / 184, 7 / 9.5e-84 |
| non-ancestor | 1/22/21/21 | 1.000 [0.982, 1.000] | 1.000 [0.982, 1.000] | 0.060 [0.031, 0.102] | 0.060 [0.031, 0.102] | 44, 24 / 356, 188 / 0.48 |

## The attributed statements

* **none**: none; the wrong graph asserts nothing this world breaks.
* **chase**, omits the logger's reading of demand: `demand[t-1] _||_ incentive[t-1]` 1.000; `demand[t] _||_ incentive[t]` 1.000.
* **sticky**, cannot state that the logger keeps half its last incentive: `incentive[t-1] _||_ supply[t-1]` 1.000; `incentive[t-1] _||_ wait[t-1]` 1.000; `incentive[t] _||_ incentive[t-1]` 1.000; `incentive[t] _||_ supply[t-1]` 0.990 (and 1 more).
* **confounder**: none; the wrong graph asserts nothing this world breaks.
* **confounder AR**, omits the same promotion, persistent: `incentive[t-1] _||_ supply[t-1]` 1.000; `incentive[t-1] _||_ wait[t-1]` 1.000; `incentive[t] _||_ incentive[t-1]` 1.000; `incentive[t] _||_ supply[t-1]` 1.000 (and 2 more).
* **mediator**: none; the wrong graph asserts nothing this world breaks.
* **collider observed**, makes sessions, moved by the incentive and demand, a parent of the incentive: `demand[t-1] _||_ incentive[t-1] | sessions[t-1]` 1.000; `demand[t] _||_ incentive[t] | sessions[t]` 1.000.
* **collider latent**, makes sessions, moved by the incentive and a latent that moves supply, a parent: `sessions[t-1] _||_ supply[t] | demand[t-1], incentive[t-1], supply[t-1], wait[t-1]` 1.000.
* **non-ancestor**, says the incentive does not move supply: `incentive[t-1] _||_ supply[t] | demand[t-1], supply[t-1], wait[t-1]` 1.000.

Wall-clock per world is recorded in `track_q_independences.json` and quoted nowhere: it was not measured on a clean machine.
