"""MMLU loading. Each item: {"id", "subject", "question", "choices": [str], "answer": int}."""
import csv
import json
import os
import random

LETTERS = "ABCDEFGHIJ"


def _norm(row, i):
    q = row.get("question") or row.get("input")
    if "choices" in row:
        choices = row["choices"]
        if isinstance(choices, str):
            choices = json.loads(choices)
    elif "options" in row:
        choices = row["options"]
    else:  # columns A, B, C, D
        choices = [row[k] for k in LETTERS if k in row and row[k] not in (None, "")]
    ans = row.get("answer", row.get("target"))
    if isinstance(ans, str):
        ans = ans.strip()
        ans = LETTERS.index(ans.upper()) if ans.upper() in LETTERS[:len(choices)] else int(ans)
    return {"id": str(row.get("id", i)), "subject": row.get("subject", "unknown"),
            "question": q, "choices": list(choices), "answer": int(ans)}


def _load_local(path):
    if path.endswith(".jsonl"):
        with open(path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
    elif path.endswith(".json"):
        with open(path) as f:
            rows = json.load(f)
    elif path.endswith(".csv"):
        with open(path) as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"unsupported file type: {path}")
    return [_norm(r, i) for i, r in enumerate(rows)]


def _load_hf(cfg):
    from datasets import load_dataset
    ds = load_dataset(cfg["hf_name"], cfg.get("hf_config", "all"), split=cfg.get("split", "test"))
    return [_norm(dict(r), i) for i, r in enumerate(ds)]


def load_mmlu(cfg, seed):
    items = None
    if cfg.get("source", "hf") == "hf":
        try:
            items = _load_hf(cfg)
        except Exception as e:  # noqa: BLE001
            if not cfg.get("local_path"):
                raise
            print(f"[data] HF load failed ({e}); falling back to {cfg['local_path']}")
    if items is None:
        if not cfg.get("local_path") or not os.path.exists(cfg["local_path"]):
            raise FileNotFoundError(f"local_path not found: {cfg.get('local_path')}")
        items = _load_local(cfg["local_path"])
    if cfg.get("subjects"):
        keep = set(cfg["subjects"])
        items = [x for x in items if x["subject"] in keep]
    rng = random.Random(seed)
    n = cfg.get("n_questions")
    if n and n < len(items):
        items = rng.sample(items, n)
    print(f"[data] {len(items)} questions")
    return items


def format_question(item):
    opts = "\n".join(f"({LETTERS[k]}) {c}" for k, c in enumerate(item["choices"]))
    return f"{item['question']}\n\n{opts}"
