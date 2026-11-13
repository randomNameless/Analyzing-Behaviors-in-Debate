"""Label WHY an agent changed its answer, with a prompt-based LLM annotator.

  python analyze_changes.py --run outputs/<run_name>          # first: writes changes.jsonl
  python annotate_reasons.py --run outputs/<run_name>         # then: writes reasons.jsonl, reasons.md

The annotator uses the `models.annotator` entry of the config (same model as the agents by default)."""
import argparse
import json
import os
import re
from collections import Counter

import yaml

from mad import prompts as P
from mad.backends import build_backends
from mad.changes import load

KINDS = ["W->C", "C->W", "W->W other"]


def parse(text):
    obj = None
    for b in reversed(re.findall(r"\{.*\}", text or "", re.S)):
        try:
            obj = json.loads(b)
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(obj, dict):
        return {"label": "PARSE_FAIL", "source_agent": None, "evidence": "", "explanation": ""}
    lab = str(obj.get("label", "")).strip().upper().replace(" ", "_")
    if lab not in P.REASON_LABELS:
        lab = "OTHER"
    return {"label": lab, "source_agent": obj.get("source_agent"), "evidence": str(obj.get("evidence", "")),
            "explanation": str(obj.get("explanation", ""))}


def table(rows, cols, title):
    labels = list(P.REASON_LABELS) + ["PARSE_FAIL"]
    L = [f"| reason | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for lab in labels:
        counts = [sum(1 for r in rows[c] if r["label"] == lab) for c in cols]
        if sum(counts) == 0:
            continue
        cells = [f"{k} ({k / len(rows[c]):.2f})" if rows[c] else "0" for k, c in zip(counts, cols)]
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    L.append("| total | " + " | ".join(str(len(rows[c])) for c in cols) + " |")
    return [f"## {title}", ""] + L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--backend", help="override backend (vllm|hf|openai|mock)")
    ap.add_argument("--model", help="override annotator model")
    ap.add_argument("--changes", default="changes.jsonl")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    m = cfg["models"]
    acfg = {**m[m["annotator"]["same_as"]], **{k: v for k, v in m["annotator"].items() if k != "same_as"}} \
        if "same_as" in m["annotator"] else dict(m["annotator"])
    if args.backend: acfg["backend"] = args.backend
    if args.model: acfg["model"] = args.model
    backend, acfg = build_backends({"annotator": acfg}, cfg["seed"])["annotator"]

    path = os.path.join(args.run, args.changes)
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found; run analyze_changes.py --run {args.run} first")
    ev = load(path)
    labels = "\n".join(f"- {k}: {v}" for k, v in P.REASON_LABELS.items())
    convs = [[{"role": "system", "content": P.ANNOTATOR_SYSTEM},
              {"role": "user", "content": P.ANNOTATOR_USER.format(
                  question=e["question"], prev=e["prev"], own=e["own_prev_text"],
                  others="\n\n".join(e["others_prev_text"]), new=e["new"], new_text=e["new_text"], labels=labels)}]
             for e in ev]
    print(f"[annotate] {len(convs)} answer changes")
    outs = backend.chat(convs, acfg.get("temperature", 0.0), acfg.get("top_p", 1.0), acfg.get("max_tokens", 600))
    rows = []
    for e, o in zip(ev, outs):
        rows.append({**{k: e[k] for k in ("qid", "seat", "round", "gold", "prev", "new", "kind", "dest", "new_text")},
                     **parse(o), "raw": o})
    with open(os.path.join(args.run, "reasons.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    by_kind = {"all": rows, **{k: [r for r in rows if r["kind"] == k] for k in KINDS}}
    dests = sorted({r["dest"] for r in rows})
    by_dest = {d: [r for r in rows if r["dest"] == d] for d in dests}
    L = [f"# Reasons for answer changes: {os.path.basename(os.path.normpath(args.run))}", "",
         f"- annotator: `{acfg.get('model')}` (prompt-only), {len(rows)} answer changes",
         "- labels are the annotator's reading of the reason the agent STATES; they have not been checked by a human", "",
         "Cells are count (share of the column)."]
    L += [""] + table(by_kind, ["all"] + KINDS, "By transition type (W = wrong, C = correct)")
    L += table(by_dest, dests, "By where the new answer came from")
    src = Counter("named an agent" if re.search(r"\d", str(r["source_agent"])) else "none" for r in rows)
    L += [f"Source agent named by the annotator: {dict(src)}", ""]
    md = "\n".join(L)
    with open(os.path.join(args.run, "reasons.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"[annotate] wrote reasons.jsonl and reasons.md in {args.run}/")


if __name__ == "__main__":
    main()
