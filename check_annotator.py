"""Hand-check the prompted reason annotator on a random sample of answer changes.

  python check_annotator.py export --run outputs/<run_name> --n 60     # writes handcheck.csv (annotator label hidden)
  # open handcheck.csv, fill the column `human_label` with one of:
  #   ARGUMENT, MAJORITY, SELF_CORRECTION, DEFERENCE, UNEXPLAINED, OTHER
  python check_annotator.py score --run outputs/<run_name>             # agreement and Cohen's kappa -> handcheck.md

The sample is balanced over wrong->correct, correct->wrong and wrong->other-wrong changes when possible."""
import argparse
import csv
import json
import os
import random
from collections import Counter

from mad import prompts as P
from mad.changes import load

KINDS = ["W->C", "C->W", "W->W other"]


def export(args):
    ev = {(e["qid"], e["seat"], e["round"]): e for e in load(os.path.join(args.run, "changes.jsonl"))}
    rs = load(os.path.join(args.run, "reasons.jsonl"))
    rng = random.Random(args.seed)
    pick = []
    for k in KINDS:
        pool = [r for r in rs if r["kind"] == k]
        rng.shuffle(pool)
        pick += pool[:args.n // len(KINDS)]
    rest = [r for r in rs if r not in pick]
    rng.shuffle(rest)
    pick += rest[:args.n - len(pick)]
    rng.shuffle(pick)
    path = os.path.join(args.run, "handcheck.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["qid", "seat", "round", "question", "prev_answer", "own_previous_message", "other_agents_messages",
                    "new_answer", "new_message", "human_label"])
        for r in pick:
            e = ev[(r["qid"], r["seat"], r["round"])]
            w.writerow([r["qid"], r["seat"], r["round"], e["question"], e["prev"], e["own_prev_text"],
                        "\n\n".join(e["others_prev_text"]), e["new"], e["new_text"], ""])
    print(f"wrote {path} ({len(pick)} rows). Labels: {', '.join(P.REASON_LABELS)}")


def score(args):
    rs = {(str(r["qid"]), str(r["seat"]), str(r["round"])): r for r in load(os.path.join(args.run, "reasons.jsonl"))}
    pairs = []
    with open(os.path.join(args.run, "handcheck.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            h = row["human_label"].strip().upper().replace(" ", "_")
            if h:
                r = rs[(row["qid"], row["seat"], row["round"])]
                pairs.append((h, r["label"], r["kind"]))
    if not pairs:
        raise SystemExit("no human labels found in handcheck.csv")
    n = len(pairs)
    agree = sum(h == a for h, a, _ in pairs) / n
    ch, ca = Counter(h for h, _, _ in pairs), Counter(a for _, a, _ in pairs)
    pe = sum(ch[k] * ca[k] for k in ch) / n ** 2
    kappa = (agree - pe) / (1 - pe) if pe < 1 else float("nan")
    labs = sorted(set(ch) | set(ca))
    L = [f"# Hand check of the reason annotator: {os.path.basename(os.path.normpath(args.run))}", "",
         f"- {n} hand-labelled answer changes; agreement {agree:.3f}; Cohen's kappa {kappa:.3f}", "",
         "Rows = human label, columns = annotator label.", "",
         "| human \\ annotator | " + " | ".join(labs) + " | total |", "|---|" + "---|" * (len(labs) + 1)]
    for h in labs:
        L.append(f"| {h} | " + " | ".join(str(sum(1 for x, a, _ in pairs if x == h and a == c)) for c in labs) + f" | {ch[h]} |")
    L += ["", "Human labels by transition type:", "", "| human label | " + " | ".join(KINDS) + " |", "|---|" + "---|" * len(KINDS)]
    for h in labs:
        L.append(f"| {h} | " + " | ".join(str(sum(1 for x, _, k in pairs if x == h and k == kk)) for kk in KINDS) + " |")
    md = "\n".join(L) + "\n"
    with open(os.path.join(args.run, "handcheck.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.run, "handcheck.json"), "w") as f:
        json.dump({"n": n, "agreement": agree, "kappa": kappa}, f)
    print(md)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("export", "score"):
        s = sub.add_parser(name)
        s.add_argument("--run", required=True)
        s.add_argument("--n", type=int, default=60)
        s.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    (export if args.cmd == "export" else score)(args)


if __name__ == "__main__":
    main()
