# Predicting good vs bad answer changes (baselines): q3_4b_n3000_s0

- 1427 answer changes; train 1138 (522 good), test 289 (127 good); split by question, seed 0
- good = the new answer is correct; bad precision/recall = quality of flagging bad changes at threshold 0.5

| model | accuracy | AUROC | bad precision | bad recall |
|---|---|---|---|---|
| majority | 0.561 | 0.500 | 0.561 | 1.000 |
| support | 0.491 | 0.500 | 0.560 | 0.432 |
| text | 0.526 | 0.534 | 0.580 | 0.562 |
| support+text | 0.554 | 0.548 | 0.609 | 0.568 |
