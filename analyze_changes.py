"""No model needed.  python analyze_changes.py --run outputs/<run_name>
Writes analysis.md, analysis.json and changes.jsonl (one line per answer change) into the run folder."""
import argparse
import json
import os

from mad.changes import analyze, load, to_markdown


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run folder, e.g. outputs/qwen3_4b_mmlu_n4_r3")
    ap.add_argument("--file", default="debates.jsonl", help="debate transcripts inside the run folder")
    args = ap.parse_args()
    debates = load(os.path.join(args.run, args.file))
    A, ev = analyze(debates)
    suffix = ""
    with open(os.path.join(args.run, f"analysis{suffix}.json"), "w") as f:
        json.dump(A, f, indent=2)
    with open(os.path.join(args.run, f"changes{suffix}.jsonl"), "w") as f:
        for x in ev:
            if x["changed"]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    md = to_markdown(A, os.path.basename(os.path.normpath(args.run)))
    with open(os.path.join(args.run, f"analysis{suffix}.md"), "w") as f:
        f.write(md)
    print(md)
    print(f"[analyze] wrote analysis{suffix}.md / .json and changes{suffix}.jsonl in {args.run}/")


if __name__ == "__main__":
    main()
