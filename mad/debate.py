"""Round-synchronous debate. In round r every agent sees only messages from round r-1.
All questions are generated together, one batched call per round."""
import re

from .data import LETTERS, format_question
from . import prompts as P

ANS_RES = [re.compile(r"Answer\s*[:：]\s*\**\s*\(?([A-J])\)?", re.I),
           re.compile(r"answer is\s*\**\s*\(?([A-J])\)", re.I)]


def parse_answer(text, n_choices):
    for rx in ANS_RES:
        hits = rx.findall(text or "")
        if hits:
            a = hits[-1].upper()
            return a if a in LETTERS[:n_choices] else None
    return None


def make_debates(items):
    return [{"qid": it["id"], "subject": it["subject"], "question": format_question(it),
             "n_choices": len(it["choices"]), "gold": LETTERS[it["answer"]],
             "rounds": []} for it in items]   # rounds[r][seat] = {"text", "answer"}


def _user(d, seat, r):
    if r == 0:
        return P.ROUND1_USER.format(question=d["question"])
    prev = d["rounds"][r - 1]
    others = "\n\n".join(f"Agent {j + 1}: {prev[j]['text']}" for j in range(len(prev)) if j != seat)
    return P.LATER_USER.format(question=d["question"], prev=r, own=prev[seat]["text"], others=others)


def run_round(debates, r, backend, mcfg, dcfg):
    n = dcfg["n_agents"]
    convs, idx = [], []
    for di, d in enumerate(debates):
        for s in range(n):
            sys = P.AGENT_SYSTEM.format(aid=s + 1, n=n, max_words=dcfg["max_words"])
            convs.append([{"role": "system", "content": sys}, {"role": "user", "content": _user(d, s, r)}])
            idx.append((di, s))
    outs = backend.chat(convs, mcfg["temperature"], mcfg.get("top_p", 1.0), mcfg["max_tokens"])
    for d in debates:
        d["rounds"].append([None] * n)
    for (di, s), text in zip(idx, outs):
        d = debates[di]
        d["rounds"][r][s] = {"text": text, "answer": parse_answer(text, d["n_choices"])}
