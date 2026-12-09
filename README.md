# Analyzing Behaviors in Multi-agent Debate

Course project. Several LLM agents answer an MMLU question, read each other's messages and revise for a few rounds; the system answer is the majority vote. We ask three questions:

1. **Does debate help?** We compare debate with a single agent and with self-consistency (majority vote of independent samples), using the same model.
2. **Why do agents change their answers?** We count every answer change, relate it to how many other agents share an answer, and label the reason the agent gives with a prompted LLM.
3. **Can a good change be told from a bad one?** A change is good if the new answer is correct. We train and prompt classifiers to predict this without seeing the correct answer.

Final setting: Qwen3-4B (thinking off, temperature 0.7) on vLLM, 3,000 MMLU test questions, 4 agents, 3 rounds, at most 150 words per message.

- Final report: `report/final_report.tex` (ACL style). Milestone report: `report/report.tex` / `report/report.pdf`.
- **TODO (bj):** add the compiled final report PDF as `report/final_report.pdf` and the slides as `slides/presentation.pdf`, then link them here.

## Results (3,000 questions, `results/q3_4b_n3000_s0/`)

### Q1: debate vs single agent vs self-consistency

| system | model calls per question | accuracy |
|---|---|---|
| single agent (round-1 individual answers) | 1 | .732 |
| self-consistency, 4 samples (round-1 majority) | 4 | .737 |
| debate, round-2 majority | 8 | .746 |
| debate, round-3 majority | 12 | .753 |

Debate − self-consistency: +.016 (95% paired bootstrap CI [+.009, +.023]). Debate − single agent: +.021 [+.015, +.028].

The gain comes only from questions on which the agents disagree in round 1 (majority-vote accuracy):

| round-1 split | questions | round 1 | round 3 |
|---|---|---|---|
| 4-0 | 2,443 | .806 | .809 |
| 3-1 | 366 | .454 | .514 |
| 2-2 | 130 | .408 | .546 |
| 2-1-1 | 57 | .351 | .386 |
| 1-1-1-1 | 4 | .438 | .250 |

### Q2: answer changes

Agents change their answer in 1,427 of 24,000 agent-rounds (5.9%): 649 wrong → correct, 436 correct → wrong, 342 wrong → another wrong answer. Of the changes, 784 go to the other agents' plurality answer, 473 to an answer held by some other agent, and 170 to an answer nobody held.

Probability of changing, by how many of the other 3 agents held the same answer in the previous round:

| others with the same answer | all | agent was wrong | agent was correct |
|---|---|---|---|
| 0 | .589 | .634 | .492 |
| 1 | .360 | .421 | .266 |
| 2 | .213 | .252 | .164 |
| 3 | .006 | .019 | .003 |

Reason the agent gives for a change, as labeled by a prompted Qwen3-4B annotator (not yet validated against human labels):

| reason | all (1,427) | wrong → correct (649) | correct → wrong (436) | wrong → wrong (342) |
|---|---|---|---|---|
| ARGUMENT | .77 | .76 | .78 | .78 |
| MAJORITY | .12 | .14 | .09 | .14 |
| SELF_CORRECTION | .08 | .07 | .09 | .08 |
| OTHER | .01 | .00 | .01 | .00 |
| could not be parsed | .02 | .03 | .03 | .01 |

### Q3: predicting good vs bad changes

Split by question into train / validation / test (1,006 / 132 / 289 changes). Test set: 289 changes, 162 of them bad.

| method | accuracy | AUROC |
|---|---|---|
| always predict "bad" (majority class) | .561 | .500 |
| supporter counts + logistic regression | .491 | .500 |
| TF-IDF of the new message + logistic regression | .526 | .534 |
| supporter counts + TF-IDF + logistic regression | .554 | .548 |
| Qwen3-4B, prompted (no training) | .529 | .591 |
| Qwen3-4B, LoRA fine-tuned | .616 | .602 |

The LoRA result is not reliable: its validation AUROC was .476 / .464 / .468 in epochs 1–3 while the training loss fell from .99 to .53, so the model fits the training changes without generalizing.

## Install

Tested with Python 3.13, vLLM 0.23.0, torch 2.11 and transformers 5.12 on one NVIDIA RTX 5090 (32 GB).

```bash
pip install -r requirements.txt
pip install vllm        # or: transformers torch accelerate (backend: hf), or openai (backend: openai)
pip install peft        # only for the LoRA classifier
```

## Demo

`demo.py` replays a saved debate round by round: the question, each agent's answer and message in every round, which agents changed, and the majority vote per round. Replaying needs no GPU and no extra packages.

```bash
python demo.py                    # the medical example from the report (qid 12389): a wrong 3-1 majority becomes a correct 4-0
python demo.py --list             # the five saved debates in examples/sample_debates.jsonl
python demo.py --id 10356         # debate turns a correct majority into a wrong one
python demo.py --id 12389 --full  # whole messages instead of the first 220 characters
python demo.py --file outputs/q3_4b_n3000_s0/debates.jsonl --id 513   # any debate from your own run
python demo.py --live --backend mock          # a fresh debate on sample_mmlu.jsonl with random answers
python demo.py --live --backend vllm --id s3  # a fresh debate with the model in config.yaml (GPU)
```

## Reproduce the final run

```bash
# 0) pipeline check without a model (random answers)
python run_debate.py --backend mock --local_path sample_mmlu.jsonl --run_name mock_test
python analyze_changes.py --run outputs/mock_test
python annotate_reasons.py --run outputs/mock_test --backend mock

# 1) debates: 3,000 MMLU questions, 4 agents, 3 rounds, Qwen3-4B on vLLM (other settings in config.yaml)
python run_debate.py --n_questions 3000 --run_name q3_4b_n3000_s0

# 2) accuracy and answer-change statistics (no model)
python analyze_changes.py --run outputs/q3_4b_n3000_s0

# 3) label the reason for each answer change with a prompted LLM
python annotate_reasons.py --run outputs/q3_4b_n3000_s0

# 4) good vs bad changes
python predict_baselines.py --run outputs/q3_4b_n3000_s0              # CPU: majority, supporter counts, TF-IDF
python train_classifier.py --run outputs/q3_4b_n3000_s0 --zero_shot   # prompted Qwen3-4B, no training
python train_classifier.py --run outputs/q3_4b_n3000_s0 --bs 1 --grad_accum 16 --max_len 1536   # LoRA

# 5) hand-check the reason annotator on 60 sampled changes
python check_annotator.py export --run outputs/q3_4b_n3000_s0 --n 60  # fill `human_label` in handcheck.csv
python check_annotator.py score --run outputs/q3_4b_n3000_s0
```

On the RTX 5090, step 1 (36,000 generations) took 1,074 s. The LoRA settings in step 4 are the ones that fit in 32 GB; the default batch size and length ran out of memory. `outputs/` is not tracked by git; the summary files of the final run are copied to `results/q3_4b_n3000_s0/`.

Useful flags for `run_debate.py`: `--n_questions`, `--n_agents`, `--rounds`, `--seed`, `--model`, `--backend`, `--run_name`, `--local_path file.jsonl` (if MMLU cannot be downloaded; fields `question`, `choices`, `answer`, optional `subject`).

If vLLM fails with "Could not find nvcc", the code already sets `VLLM_USE_FLASHINFER_SAMPLER=0`, which avoids the need for the CUDA toolkit.

## Tests

```bash
pip install pytest
python -m pytest tests
```

The tests cover majority vote with tie credit, answer parsing, answer-change extraction and supporter counts, the question-level train/validation/test split, AUROC, and an end-to-end run of the pipeline and the demo with the mock backend (no GPU).

## How the numbers are computed

- **Single agent / self-consistency / debate.** Round-1 answers are independent samples of the same model, so the mean round-1 individual accuracy is the single-agent baseline, the round-1 majority is self-consistency with 4 samples, and the last-round majority is debate. A tie among k answers gives credit 1/k. Differences come with a paired bootstrap 95% CI.
- **By round-1 agreement pattern** (4-0, 3-1, 2-2, ...).
- **Transitions** per agent and round: correct→correct, correct→wrong, wrong→correct, wrong→wrong.
- **Where changed answers go** and the **change rate by how many other agents held the same answer**.
- **Good vs bad changes** (`predict_baselines.py`, `train_classifier.py`): a change is good if the new answer is correct. Labels come from the gold answer; the classifiers never see it. Questions are split 70/10/20 into train/validation/test, and all changes of one question stay in the same part.
- **Reasons** (`annotate_reasons.py`): ARGUMENT, MAJORITY, SELF_CORRECTION, DEFERENCE, UNEXPLAINED, OTHER. Labels describe the reason the agent states; `check_annotator.py` measures agreement with hand labels.

## Files

```
config.yaml           settings (model, sampling, debate size)
run_debate.py         runs the debates, writes outputs/<run>/debates.jsonl
analyze_changes.py    writes analysis.md, analysis.json, changes.jsonl
annotate_reasons.py   writes reasons.md, reasons.jsonl
predict_baselines.py  writes quality_baselines.md
train_classifier.py   writes quality_lora.md / quality_zeroshot.md and test predictions
check_annotator.py    writes handcheck.csv, handcheck.md
demo.py               replays a saved debate, or runs a fresh one (--live)
mad/                  prompts, debate loop, model backends, data loading, statistics, classifier helpers
examples/             five debates from the final run, used by demo.py
results/              summary files of the final run (q3_4b_n3000_s0)
tests/                pytest tests
report/               report.tex (milestone) and final_report.tex (final), ACL style
sample_mmlu.jsonl     six toy questions for the mock pipeline
```
