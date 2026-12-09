"""Replay a debate round by round in the terminal, or run a fresh one.

    python demo.py                      # replay the default saved debate (examples/sample_debates.jsonl)
    python demo.py --list               # list the saved debates
    python demo.py --id 10356 --full    # another debate, with whole messages
    python demo.py --file outputs/q3_4b_n3000_s0/debates.jsonl --id 513   # any debate from a run
    python demo.py --live --backend mock                    # fresh debate on sample_mmlu.jsonl, no model
    python demo.py --live --backend vllm --id s3            # fresh debate with the model in config.yaml

Replay needs only the Python standard library; --live uses mad/debate.py and the chosen backend."""
import argparse
import json
import textwrap
from collections import Counter

DEFAULT_FILE = "examples/sample_debates.jsonl"
DEFAULT_ID = "12389"


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def vote(answers):
    """Majority answer(s) among valid answers; several letters means a tie."""
    c = Counter(a for a in answers if a is not None)
    if not c:
        return []
    top = max(c.values())
    return sorted(a for a, v in c.items() if v == top)


def clip(text, n):
    text = " ".join((text or "").split())
    return text if n is None or len(text) <= n else text[:n].rstrip() + " ..."


def show(d, full=False, width=100):
    gold, rounds = d["gold"], d["rounds"]
    n = len(rounds[0])
    print("=" * width)
    print(f"Question {d['qid']} ({d['subject']})")
    print("=" * width)
    for line in d["question"].split("\n"):
        print(textwrap.fill(line, width) if line else "")
    print()
    prev = None
    for r, msgs in enumerate(rounds):
        answers = [m["answer"] for m in msgs]
        head = "Round 1: every agent answers alone" if r == 0 else \
            f"Round {r + 1}: every agent reads the others' round-{r} messages and answers again"
        print("-" * width)
        print(head)
        print("-" * width)
        for s, m in enumerate(msgs):
            a = m["answer"] or "?"
            mark = "correct" if a == gold else "wrong"
            changed = prev is not None and prev[s] != m["answer"]
            tag = f"  <- changed from {prev[s] or '?'}" if changed else ""
            print(f"Agent {s + 1}: {a} ({mark}){tag}")
            body = clip(m["text"], None if full else 220)
            print(textwrap.indent(textwrap.fill(body, width - 4), "    "))
        w = vote(answers)
        counts = ", ".join(f"{k}:{v}" for k, v in sorted(Counter(a or "?" for a in answers).items()))
        if len(w) == 1:
            res = "correct" if w[0] == gold else "wrong"
            print(f"\nMajority vote: {w[0]} ({res})   [{counts}]\n")
        else:
            print(f"\nMajority vote: tie between {', '.join(w)}   [{counts}]\n")
        prev = answers
    print("=" * width)
    print(f"{'Summary':<12}" + "".join(f"R{r + 1:<4}" for r in range(len(rounds))))
    for s in range(n):
        print(f"{'  Agent ' + str(s + 1):<12}" + "".join(f"{rounds[r][s]['answer'] or '?':<5}" for r in range(len(rounds))))
    final = vote([m["answer"] for m in rounds[-1]])
    first = vote([m["answer"] for m in rounds[0]])
    print(f"Correct answer: {gold}")
    print(f"Self-consistency (round-1 vote): {'/'.join(first) or '?'}   Debate (round-{len(rounds)} vote): "
          f"{'/'.join(final) or '?'}")


def live(args):
    import yaml
    from mad.backends import build_backends
    from mad.data import _load_local
    from mad.debate import make_debates, run_round

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    acfg = dict(cfg["models"]["agents"])
    acfg["backend"] = args.backend
    if args.model:
        acfg["model"] = args.model
    items = _load_local(args.local_path)
    if args.id:
        items = [x for x in items if x["id"] == args.id]
        if not items:
            raise SystemExit(f"no question with id {args.id} in {args.local_path}")
    items = items[:1]
    dcfg = dict(cfg["debate"])
    if args.rounds:
        dcfg["rounds"] = args.rounds
    backend, mcfg = build_backends({"agents": acfg}, cfg.get("seed", 0))["agents"]
    debates = make_debates(items)
    for r in range(dcfg["rounds"]):
        run_round(debates, r, backend, mcfg, dcfg)
    show(debates[0], full=args.full)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=DEFAULT_FILE, help="debates.jsonl to replay")
    ap.add_argument("--id", help="question id (qid) to show; default: the first example")
    ap.add_argument("--list", action="store_true", help="list the debates in --file")
    ap.add_argument("--full", action="store_true", help="print whole messages instead of the first 220 characters")
    ap.add_argument("--live", action="store_true", help="run a fresh debate instead of replaying one")
    ap.add_argument("--backend", default="mock", help="for --live: mock | vllm | hf | openai")
    ap.add_argument("--model", help="for --live: model name (default: config.yaml)")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--local_path", default="sample_mmlu.jsonl", help="for --live: questions in MMLU format")
    ap.add_argument("--rounds", type=int, help="for --live: number of rounds (default: config.yaml)")
    args = ap.parse_args()

    if args.live:
        live(args)
        return
    debates = load(args.file)
    if args.list:
        for d in debates:
            first, last = vote([m["answer"] for m in d["rounds"][0]]), vote([m["answer"] for m in d["rounds"][-1]])
            q = clip(d["question"].split("\n")[0], 70)
            print(f"{d['qid']:>6}  {d['subject']:<24} gold {d['gold']}  vote R1 {'/'.join(first):<3} "
                  f"R{len(d['rounds'])} {'/'.join(last):<3} {q}")
        return
    want = args.id or (DEFAULT_ID if args.file == DEFAULT_FILE else debates[0]["qid"])
    match = [d for d in debates if d["qid"] == want]
    if not match:
        raise SystemExit(f"no debate with id {want} in {args.file}; try --list")
    show(match[0], full=args.full)


if __name__ == "__main__":
    main()
