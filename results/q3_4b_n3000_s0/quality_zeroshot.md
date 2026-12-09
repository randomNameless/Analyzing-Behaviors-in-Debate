# Good vs bad answer changes, prompted (zero-shot): q3_4b_n3000_s0

- model `Qwen/Qwen3-4B`; 1427 answer changes; train 1006 / val 132 / test 289 (127 good); split by question, seed 0

Test questions (threshold 0.5; bad precision/recall = quality of flagging bad changes):

| model | accuracy | majority baseline | AUROC | bad precision | bad recall |
|---|---|---|---|---|---|
| prompted (zero-shot) | 0.529 | 0.561 | 0.591 | 0.667 | 0.321 |
