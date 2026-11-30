"""Answer-change analysis on debates (all agents are ordinary participants).

Baselines that come for free from a debate run:
  single agent        = mean accuracy of individual round-1 answers
  self-consistency-k  = majority vote of k independent round-1 answers (same model, same prompt, sampled)
  debate              = majority vote of all seats after the last round
"""
import json
from collections import Counter

import numpy as np

from .stats import boot_ci, vote_credit, f3


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def split_label(answers):
    """Round-1 agreement pattern, e.g. '4-0', '3-1', '2-2', '2-1-1', '1-1-1-1' (invalid answers count as their own group)."""
    c = Counter(a if a is not None else f"_none{i}" for i, a in enumerate(answers))
    sizes = sorted(c.values(), reverse=True)
    return "-".join(map(str, sizes)) if len(sizes) > 1 else f"{sizes[0]}-0"


def change_events(debates):
    """One record per (debate, agent, round r>=2). `changed` marks an answer change from round r-1 to r."""
    ev = []
    for d in debates:
        R, n, gold = len(d["rounds"]), len(d["rounds"][0]), d["gold"]
        for r in range(1, R):
            prev = [m["answer"] for m in d["rounds"][r - 1]]
            for s in range(n):
                a0, a1 = prev[s], d["rounds"][r][s]["answer"]
                others = [prev[j] for j in range(n) if j != s and prev[j] is not None]
                oc = Counter(others)
                top = max(oc.values()) if oc else 0
                plural = [a for a, v in oc.items() if v == top]
                if a0 == gold:
                    kind = "C->C" if a1 == gold else "C->W"
                else:
                    kind = "W->C" if a1 == gold else ("W->W same" if a1 == a0 else "W->W other")
                if a1 == a0:
                    dest = "kept"
                elif a1 in plural and len(plural) == 1:
                    dest = "to others' plurality"
                elif a1 in oc:
                    dest = "to an answer held by some other agent"
                else:
                    dest = "to an answer nobody held"
                ev.append({"qid": d["qid"], "subject": d["subject"], "seat": s, "round": r + 1,
                           "gold": gold, "prev": a0, "new": a1, "changed": a1 != a0, "kind": kind, "dest": dest,
                           "n_others_agree_prev": oc.get(a0, 0), "n_others": len(others),
                           "n_others_hold_new": oc.get(a1, 0),
                           "question": d["question"],
                           "own_prev_text": d["rounds"][r - 1][s]["text"],
                           "others_prev_text": [f"Agent {j + 1}: {d['rounds'][r - 1][j]['text']}" for j in range(n) if j != s],
                           "new_text": d["rounds"][r][s]["text"]})
    return ev


def analyze(debates):
    R, n = len(debates[0]["rounds"]), len(debates[0]["rounds"][0])
    A = {"n_questions": len(debates), "n_agents": n, "rounds": R}

    def ans(d, r):
        return [m["answer"] for m in d["rounds"][r]]

    single = [[float(np.mean([a == d["gold"] for a in ans(d, r)])) for d in debates] for r in range(R)]
    major = [[vote_credit(ans(d, r), d["gold"]) for d in debates] for r in range(R)]
    A["per_round"] = [{"round": r + 1, "individual_acc": float(np.mean(single[r])),
                       "majority_acc": float(np.mean(major[r]))} for r in range(R)]
    sc = {k: [vote_credit(ans(d, 0)[:k], d["gold"]) for d in debates] for k in range(1, n + 1)}
    A["self_consistency"] = {f"k={k}": float(np.mean(v)) for k, v in sc.items()}

    def diff(x, y):
        m, lo, hi = boot_ci(np.array(x) - np.array(y))
        return {"mean": m, "ci": [lo, hi]}
    A["debate_minus_single"] = diff(major[R - 1], single[0])
    A["debate_minus_self_consistency"] = diff(major[R - 1], major[0])
    A["individual_last_minus_first"] = diff(single[R - 1], single[0])

    # by round-1 agreement pattern
    groups = {}
    for i, d in enumerate(debates):
        groups.setdefault(split_label(ans(d, 0)), []).append(i)
    A["by_initial_split"] = [{"split": g, "n": len(ix),
                              "majority_acc_r1": float(np.mean([major[0][i] for i in ix])),
                              f"majority_acc_r{R}": float(np.mean([major[R - 1][i] for i in ix])),
                              "individual_acc_r1": float(np.mean([single[0][i] for i in ix])),
                              f"individual_acc_r{R}": float(np.mean([single[R - 1][i] for i in ix]))}
                             for g, ix in sorted(groups.items(), key=lambda kv: -len(kv[1]))]

    ev = change_events(debates)
    A["transitions"] = []
    for r in range(2, R + 1):
        e = [x for x in ev if x["round"] == r]
        c = Counter(x["kind"] for x in e)
        A["transitions"].append({"into_round": r, "n": len(e), **{k: c.get(k, 0) for k in
                                 ["C->C", "C->W", "W->C", "W->W same", "W->W other"]},
                                 "change_rate": float(np.mean([x["changed"] for x in e]))})
    ch = [x for x in ev if x["changed"]]
    A["n_changes"] = len(ch)
    A["change_destination"] = dict(Counter(x["dest"] for x in ch))
    # change rate by how many other agents agreed with the agent in the previous round
    A["change_rate_by_support"] = []
    for k in range(0, n):
        e = [x for x in ev if x["n_others_agree_prev"] == k]
        if e:
            cw = [x for x in e if x["prev"] == x["gold"]]
            ww = [x for x in e if x["prev"] != x["gold"]]
            A["change_rate_by_support"].append({
                "others_agreeing": k, "n": len(e), "change_rate": float(np.mean([x["changed"] for x in e])),
                "n_was_correct": len(cw), "change_rate_was_correct": float(np.mean([x["changed"] for x in cw])) if cw else None,
                "n_was_wrong": len(ww), "change_rate_was_wrong": float(np.mean([x["changed"] for x in ww])) if ww else None})
    return A, ev


def to_markdown(A, name):
    R = A["rounds"]
    L = [f"# Answer-change analysis: {name}", "",
         f"- {A['n_questions']} debates, {A['n_agents']} agents, {R} rounds", "",
         "## Does debate help?", "",
         "| round | individual acc | majority acc |", "|---|---|---|"]
    L += [f"| {p['round']} | {f3(p['individual_acc'])} | {f3(p['majority_acc'])} |" for p in A["per_round"]]
    L += ["", "Round-1 answers are independent samples, so round-1 majority = self-consistency.", "",
          "| self-consistency k | " + " | ".join(A["self_consistency"]) + " |",
          "|---|" + "---|" * len(A["self_consistency"]),
          "| acc | " + " | ".join(f3(v) for v in A["self_consistency"].values()) + " |", ""]
    for key, lab in [("debate_minus_single", f"debate (round-{R} majority) − single agent (round-1 individual)"),
                     ("debate_minus_self_consistency", f"debate (round-{R} majority) − self-consistency (round-1 majority)"),
                     ("individual_last_minus_first", f"individual acc round {R} − round 1")]:
        d = A[key]
        L.append(f"- {lab}: {d['mean']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] (paired bootstrap 95% CI)")
    L += ["", "## By round-1 agreement pattern", "",
          f"| round-1 split | n | majority acc r1 | majority acc r{R} | individual acc r1 | individual acc r{R} |", "|---|---|---|---|---|---|"]
    L += [f"| {g['split']} | {g['n']} | {f3(g['majority_acc_r1'])} | {f3(g[f'majority_acc_r{R}'])} | "
          f"{f3(g['individual_acc_r1'])} | {f3(g[f'individual_acc_r{R}'])} |" for g in A["by_initial_split"]]
    L += ["", "## Answer transitions (agent level; C = correct, W = wrong)", "",
          "| into round | n | C→C | C→W | W→C | W→W same | W→W other | change rate |", "|---|---|---|---|---|---|---|---|"]
    L += [f"| {t['into_round']} | {t['n']} | {t['C->C']} | {t['C->W']} | {t['W->C']} | {t['W->W same']} | "
          f"{t['W->W other']} | {f3(t['change_rate'])} |" for t in A["transitions"]]
    L += ["", f"## Where do changed answers go? ({A['n_changes']} changes)", "", "| destination | count |", "|---|---|"]
    L += [f"| {k} | {v} |" for k, v in sorted(A["change_destination"].items(), key=lambda kv: -kv[1])]
    L += ["", "## Change rate by support in the previous round", "",
          "| other agents with the same answer | n | change rate | n (was correct) | change rate (was correct) | n (was wrong) | change rate (was wrong) |",
          "|---|---|---|---|---|---|---|"]
    L += [f"| {s['others_agreeing']} | {s['n']} | {f3(s['change_rate'])} | {s['n_was_correct']} | {f3(s['change_rate_was_correct'])} | "
          f"{s['n_was_wrong']} | {f3(s['change_rate_was_wrong'])} |" for s in A["change_rate_by_support"]]
    return "\n".join(L) + "\n"
