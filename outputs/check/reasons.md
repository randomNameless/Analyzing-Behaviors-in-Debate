# Reasons for answer changes: check

- annotator: `Qwen/Qwen3-4B` (prompt-only), 39 answer changes
- labels are the annotator's reading of the reason the agent STATES; they have not been checked by a human

Cells are count (share of the column).

## By transition type (W = wrong, C = correct)

| reason | all | W->C | C->W | W->W other |
|---|---|---|---|---|
| ARGUMENT | 5 (0.13) | 1 (0.10) | 2 (0.29) | 2 (0.09) |
| MAJORITY | 5 (0.13) | 3 (0.30) | 0 (0.00) | 2 (0.09) |
| SELF_CORRECTION | 10 (0.26) | 1 (0.10) | 1 (0.14) | 8 (0.36) |
| DEFERENCE | 9 (0.23) | 4 (0.40) | 1 (0.14) | 4 (0.18) |
| UNEXPLAINED | 10 (0.26) | 1 (0.10) | 3 (0.43) | 6 (0.27) |
| total | 39 | 10 | 7 | 22 |

## By where the new answer came from

| reason | to an answer held by some other agent | to an answer nobody held | to others' plurality |
|---|---|---|---|
| ARGUMENT | 2 (0.17) | 2 (0.10) | 1 (0.17) |
| MAJORITY | 2 (0.17) | 3 (0.14) | 0 (0.00) |
| SELF_CORRECTION | 2 (0.17) | 5 (0.24) | 3 (0.50) |
| DEFERENCE | 5 (0.42) | 3 (0.14) | 1 (0.17) |
| UNEXPLAINED | 1 (0.08) | 8 (0.38) | 1 (0.17) |
| total | 12 | 21 | 6 |

Source agent named by the annotator: {'named an agent': 39}
