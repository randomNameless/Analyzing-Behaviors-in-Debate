# When does multi-agent debate help, and why do agents change their answers?

Course project. Several LLM agents answer an MMLU question, read each other's messages and revise for a few rounds; the system answer is the majority vote. We compare debate with a single agent and with self-consistency, count every answer change, and label the stated reason for each change with a prompted LLM.

## Install

```bash
pip install -r requirements.txt
pip install vllm        # or: transformers torch accelerate (backend: hf), or openai (backend: openai)
```

## Run

```bash
# 0) pipeline check without a model (random answers)
python run_debate.py --backend mock --local_path sample_mmlu.jsonl --run_name mock_test
python analyze_changes.py --run outputs/mock_test
python annotate_reasons.py --run outputs/mock_test --backend mock

# 1) debates: 100 MMLU questions, 4 agents, 3 rounds, Qwen3-4B on vLLM (settings in config.yaml)
python run_debate.py --config config.yaml

# 2) accuracy and answer-change statistics (no model)
python analyze_changes.py --run outputs/qwen3_4b_mmlu_n4_r3

# 3) label the reason for each answer change with a prompted LLM
python annotate_reasons.py --run outputs/qwen3_4b_mmlu_n4_r3

# 4) can a change be recognised as good (new answer correct) or bad (new answer wrong)?
python predict_baselines.py --run outputs/qwen3_4b_mmlu_n4_r3              # CPU: majority, support counts, TF-IDF
python train_classifier.py --run outputs/qwen3_4b_mmlu_n4_r3 --zero_shot   # prompted Qwen3-4B, no training
python train_classifier.py --run outputs/qwen3_4b_mmlu_n4_r3               # LoRA fine-tuned Qwen3-4B (pip install peft)

# 5) hand-check the reason annotator on 60 sampled changes
python check_annotator.py export --run outputs/qwen3_4b_mmlu_n4_r3 --n 60  # fill `human_label` in handcheck.csv
python check_annotator.py score --run outputs/qwen3_4b_mmlu_n4_r3
```

Step 4 needs a larger run (the 100-question run has only 42 answer changes), e.g. `python run_debate.py --n_questions 3000 --run_name q3_4b_n3000_s0`.

Useful flags for `run_debate.py`: `--n_questions`, `--n_agents`, `--rounds`, `--seed`, `--model`, `--run_name`, `--local_path file.jsonl` (if MMLU cannot be downloaded; fields `question`, `choices`, `answer`, optional `subject`).

## What the scripts report

- **Single agent / self-consistency / debate.** Round-1 answers are independent samples of the same model, so the mean round-1 individual accuracy is the single-agent baseline, the round-1 majority is self-consistency with n samples, and the last-round majority is debate. Differences come with a paired bootstrap 95% CI.
- **By round-1 agreement pattern** (4-0, 3-1, 2-2, ...).
- **Transitions** per agent and round: correct→correct, correct→wrong, wrong→correct, wrong→wrong.
- **Where changed answers go** and the **change rate by how many other agents held the same answer**.
- **Good vs bad changes** (`predict_baselines.py`, `train_classifier.py`): a change is good if the new answer is correct. Labels come from the gold answer; the classifiers never see it. Questions are split 70/10/20 into train/validation/test, and all changes of one question stay in the same part.
- **Reasons** (`annotate_reasons.py`): ARGUMENT, MAJORITY, SELF_CORRECTION, DEFERENCE, UNEXPLAINED, OTHER. Labels describe the reason the agent states; `check_annotator.py` measures agreement with hand labels.

## Files

```
config.yaml           settings
run_debate.py         runs the debates, writes outputs/<run>/debates.jsonl
analyze_changes.py    writes analysis.md, analysis.json, changes.jsonl
annotate_reasons.py   writes reasons.md, reasons.jsonl
predict_baselines.py  writes quality_baselines.md
train_classifier.py   writes quality_lora.md / quality_zeroshot.md and test predictions
check_annotator.py    writes handcheck.csv, handcheck.md
mad/                  prompts, debate loop, model backends, data loading, statistics
report/               milestone report (LaTeX, ACL style)
```

If vLLM fails with "Could not find nvcc", the code already sets `VLLM_USE_FLASHINFER_SAMPLER=0`, which avoids the need for the CUDA toolkit.
