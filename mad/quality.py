"""Shared pieces for predicting whether an answer change is good (lands on the correct answer) or bad.

Labels come from the gold answer, so no human annotation is needed. The classifier never sees the gold answer."""
import random

QUALITY_SYSTEM = (
    "You judge answer changes in multi-agent discussions. An agent changed its answer to a multiple-choice question "
    "after reading other agents' messages. Decide whether the change is GOOD (the new answer is correct) or "
    "BAD (the new answer is wrong). You are not told the correct answer."
)

QUALITY_USER = (
    "Question:\n{question}\n\n"
    "The agent's previous message (answer {prev}):\n{own}\n\n"
    "Other agents' messages that the agent read:\n\n{others}\n\n"
    "The agent's new message (answer {new}):\n{new_text}\n\n"
    "Is this change GOOD or BAD? Reply with one word."
)


def label(e):
    """1 = the new answer is correct, 0 = it is wrong (correct->wrong or wrong->another wrong)."""
    return int(e["new"] == e["gold"])


def build_messages(e, max_chars=1800):
    clip = lambda t: t if len(t) <= max_chars else t[:max_chars] + " ..."   # noqa: E731
    return [{"role": "system", "content": QUALITY_SYSTEM},
            {"role": "user", "content": QUALITY_USER.format(
                question=e["question"], prev=e["prev"], own=clip(e["own_prev_text"]),
                others="\n\n".join(clip(t) for t in e["others_prev_text"]),
                new=e["new"], new_text=clip(e["new_text"]))}]


def split_by_question(events, seed=0, frac=(0.7, 0.1, 0.2)):
    """Train / val / test split in which all changes of one question stay together."""
    qids = sorted({e["qid"] for e in events})
    random.Random(seed).shuffle(qids)
    a, b = int(frac[0] * len(qids)), int((frac[0] + frac[1]) * len(qids))
    part = {q: "train" for q in qids[:a]} | {q: "val" for q in qids[a:b]} | {q: "test" for q in qids[b:]}
    out = {"train": [], "val": [], "test": []}
    for e in events:
        out[part[e["qid"]]].append(e)
    return out


def auroc(y, p):
    pos = [s for t, s in zip(y, p) if t == 1]
    neg = [s for t, s in zip(y, p) if t == 0]
    if not pos or not neg:
        return float("nan")
    return sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def report(y, p, thr=0.5):
    yhat = [int(s >= thr) for s in p]
    acc = sum(int(a == b) for a, b in zip(y, yhat)) / len(y)
    tp = sum(1 for a, b in zip(y, yhat) if a == 1 and b == 1)
    fp = sum(1 for a, b in zip(y, yhat) if a == 0 and b == 1)
    fn = sum(1 for a, b in zip(y, yhat) if a == 1 and b == 0)
    tn = sum(1 for a, b in zip(y, yhat) if a == 0 and b == 0)
    prec_bad = tn / (tn + fn) if tn + fn else float("nan")     # of changes flagged BAD, how many are bad
    rec_bad = tn / (tn + fp) if tn + fp else float("nan")      # of bad changes, how many are flagged
    return {"n": len(y), "n_good": sum(y), "accuracy": acc, "auroc": auroc(y, p),
            "majority_baseline": max(sum(y), len(y) - sum(y)) / len(y),
            "bad_precision": prec_bad, "bad_recall": rec_bad}
