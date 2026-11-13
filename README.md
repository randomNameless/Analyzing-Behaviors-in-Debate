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
```

Useful flags for `run_debate.py`: `--n_questions`, `--n_agents`, `--rounds`, `--seed`, `--model`, `--run_name`, `--local_path file.jsonl` (if MMLU cannot be downloaded; fields `question`, `choices`, `answer`, optional `subject`).

## What the scripts report

- **Single agent / self-consistency / debate.** Round-1 answers are independent samples of the same model, so the mean round-1 individual accuracy is the single-agent baseline, the round-1 majority is self-consistency with n samples, and the last-round majority is debate. Differences come with a paired bootstrap 95% CI.
- **By round-1 agreement pattern** (4-0, 3-1, 2-2, ...).
- **Transitions** per agent and round: correct→correct, correct→wrong, wrong→correct, wrong→wrong.
- **Where changed answers go** and the **change rate by how many other agents held the same answer**.
- **Reasons** (`annotate_reasons.py`): ARGUMENT, MAJORITY, SELF_CORRECTION, DEFERENCE, UNEXPLAINED, OTHER. Labels describe the reason the agent states and have not been validated by humans.

## Files

```
config.yaml           settings
run_debate.py         runs the debates, writes outputs/<run>/debates.jsonl
analyze_changes.py    writes analysis.md, analysis.json, changes.jsonl
annotate_reasons.py   writes reasons.md, reasons.jsonl
mad/                  prompts, debate loop, model backends, data loading, statistics
report/               milestone report (LaTeX, ACL style)
```

If vLLM fails with "Could not find nvcc", the code already sets `VLLM_USE_FLASHINFER_SAMPLER=0`, which avoids the need for the CUDA toolkit.
