# Answer-change analysis: q3_4b_n3000_s0

- 3000 debates, 4 agents, 3 rounds

## Does debate help?

| round | individual acc | majority acc |
|---|---|---|
| 1 | 0.732 | 0.737 |
| 2 | 0.744 | 0.746 |
| 3 | 0.750 | 0.753 |

Round-1 answers are independent samples, so round-1 majority = self-consistency.

| self-consistency k | k=1 | k=2 | k=3 | k=4 |
|---|---|---|---|---|
| acc | 0.727 | 0.728 | 0.736 | 0.737 |

- debate (round-3 majority) − single agent (round-1 individual): +0.021 [+0.015, +0.028] (paired bootstrap 95% CI)
- debate (round-3 majority) − self-consistency (round-1 majority): +0.016 [+0.009, +0.023] (paired bootstrap 95% CI)
- individual acc round 3 − round 1: +0.018 [+0.012, +0.024] (paired bootstrap 95% CI)

## By round-1 agreement pattern

| round-1 split | n | majority acc r1 | majority acc r3 | individual acc r1 | individual acc r3 |
|---|---|---|---|---|---|
| 4-0 | 2443 | 0.806 | 0.809 | 0.806 | 0.808 |
| 3-1 | 366 | 0.454 | 0.514 | 0.423 | 0.502 |
| 2-2 | 130 | 0.408 | 0.546 | 0.408 | 0.537 |
| 2-1-1 | 57 | 0.351 | 0.386 | 0.294 | 0.355 |
| 1-1-1-1 | 4 | 0.438 | 0.250 | 0.188 | 0.312 |

## Answer transitions (agent level; C = correct, W = wrong)

| into round | n | C→C | C→W | W→C | W→W same | W→W other | change rate |
|---|---|---|---|---|---|---|---|
| 2 | 12000 | 8533 | 248 | 395 | 2621 | 203 | 0.070 |
| 3 | 12000 | 8740 | 188 | 254 | 2679 | 139 | 0.048 |

## Where do changed answers go? (1427 changes)

| destination | count |
|---|---|
| to others' plurality | 784 |
| to an answer held by some other agent | 473 |
| to an answer nobody held | 170 |

## Change rate by support in the previous round

| other agents with the same answer | n | change rate | n (was correct) | change rate (was correct) | n (was wrong) | change rate (was wrong) |
|---|---|---|---|---|---|---|
| 0 | 825 | 0.589 | 260 | 0.492 | 565 | 0.634 |
| 1 | 1114 | 0.360 | 440 | 0.266 | 674 | 0.421 |
| 2 | 1941 | 0.213 | 849 | 0.164 | 1092 | 0.252 |
| 3 | 20120 | 0.006 | 16160 | 0.003 | 3960 | 0.019 |
