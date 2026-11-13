# Answer-change analysis: check

- 6 debates, 4 agents, 3 rounds

## Does debate help?

| round | individual acc | majority acc |
|---|---|---|
| 1 | 0.167 | 0.083 |
| 2 | 0.167 | 0.000 |
| 3 | 0.292 | 0.292 |

Round-1 answers are independent samples, so round-1 majority = self-consistency.

| self-consistency k | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| acc | 0.000 | 0.083 | 0.222 | 0.083 |

- debate (round-3 majority) − single agent (round-1 individual): +0.125 [-0.167, +0.458] (paired bootstrap 95% CI)
- debate (round-3 majority) − self-consistency (round-1 majority): +0.208 [-0.083, +0.583] (paired bootstrap 95% CI)
- individual acc round 3 − round 1: +0.125 [-0.083, +0.333] (paired bootstrap 95% CI)

## By round-1 agreement pattern

| round-1 split | n | majority acc r1 | majority acc r3 | individual acc r1 | individual acc r3 |
|---|---|---|---|---|---|
| 2-1-1 | 3 | 0.000 | 0.167 | 0.083 | 0.250 |
| 2-2 | 2 | 0.250 | 0.125 | 0.250 | 0.250 |
| 3-1 | 1 | 0.000 | 1.000 | 0.250 | 0.500 |

## Answer transitions (agent level; C = correct, W = wrong)

| into round | n | C→C | C→W | W→C | W→W same | W→W other | change rate |
|---|---|---|---|---|---|---|---|
| 2 | 24 | 0 | 4 | 4 | 6 | 10 | 0.750 |
| 3 | 24 | 1 | 3 | 6 | 2 | 12 | 0.875 |

## Where do changed answers go? (39 changes)

| destination | count |
|---|---|
| to an answer nobody held | 21 |
| to an answer held by some other agent | 12 |
| to others' plurality | 6 |

## Change rate by support in the previous round

| other agents with the same answer | n | change rate | n (was correct) | change rate (was correct) | n (was wrong) | change rate (was wrong) |
|---|---|---|---|---|---|---|
| 0 | 17 | 0.824 | 6 | 0.833 | 11 | 0.818 |
| 1 | 22 | 0.727 | 2 | 1.000 | 20 | 0.700 |
| 2 | 9 | 1.000 | 0 | nan | 9 | 1.000 |
