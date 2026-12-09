# Reasons for answer changes: q3_4b_n3000_s0

- annotator: `Qwen/Qwen3-4B` (prompt-only), 1427 answer changes
- labels are the annotator's reading of the reason the agent STATES; they have not been checked by a human

Cells are count (share of the column).

## By transition type (W = wrong, C = correct)

| reason | all | W->C | C->W | W->W other |
|---|---|---|---|---|
| ARGUMENT | 1098 (0.77) | 492 (0.76) | 340 (0.78) | 266 (0.78) |
| MAJORITY | 178 (0.12) | 91 (0.14) | 40 (0.09) | 47 (0.14) |
| SELF_CORRECTION | 112 (0.08) | 45 (0.07) | 41 (0.09) | 26 (0.08) |
| OTHER | 8 (0.01) | 3 (0.00) | 4 (0.01) | 1 (0.00) |
| PARSE_FAIL | 31 (0.02) | 18 (0.03) | 11 (0.03) | 2 (0.01) |
| total | 1427 | 649 | 436 | 342 |

## By where the new answer came from

| reason | to an answer held by some other agent | to an answer nobody held | to others' plurality |
|---|---|---|---|
| ARGUMENT | 413 (0.87) | 141 (0.83) | 544 (0.69) |
| MAJORITY | 18 (0.04) | 6 (0.04) | 154 (0.20) |
| SELF_CORRECTION | 31 (0.07) | 18 (0.11) | 63 (0.08) |
| OTHER | 2 (0.00) | 5 (0.03) | 1 (0.00) |
| PARSE_FAIL | 9 (0.02) | 0 (0.00) | 22 (0.03) |
| total | 473 | 170 | 784 |

Source agent named by the annotator: {'named an agent': 1166, 'none': 261}
