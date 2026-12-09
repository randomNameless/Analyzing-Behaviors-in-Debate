# Good vs bad answer changes, LoRA fine-tuned: q3_4b_n3000_s0

- model `Qwen/Qwen3-4B`; 1427 answer changes; train 1006 / val 132 / test 289 (127 good); split by question, seed 0
- LoRA r=16, lr 0.0001, batch 1x16, 3 epochs; epoch 1 chosen on validation AUROC

| epoch | train loss | val AUROC | val accuracy |
|---|---|---|---|
| 1 | 0.9883 | 0.476 | 0.530 |
| 2 | 0.6403 | 0.464 | 0.470 |
| 3 | 0.5333 | 0.468 | 0.492 |

Test questions (threshold 0.5; bad precision/recall = quality of flagging bad changes):

| model | accuracy | majority baseline | AUROC | bad precision | bad recall |
|---|---|---|---|---|---|
| LoRA fine-tuned | 0.616 | 0.561 | 0.602 | 0.618 | 0.827 |
