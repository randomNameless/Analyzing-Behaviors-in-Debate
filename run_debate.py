"""Run the debates.  python run_debate.py --config config.yaml [--n_questions 20] [--backend mock] ..."""
import argparse
import json
import os
import random
import time

import numpy as np
import yaml

from mad.backends import build_backends
from mad.data import load_mmlu
from mad.debate import make_debates, run_round


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--n_questions", type=int)
    ap.add_argument("--rounds", type=int)
    ap.add_argument("--n_agents", type=int)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--model")
    ap.add_argument("--backend", help="vllm|hf|openai|mock")
    ap.add_argument("--run_name")
    ap.add_argument("--local_path", help="local MMLU file; forces data.source=local")
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.n_questions: cfg["data"]["n_questions"] = args.n_questions
    if args.rounds: cfg["debate"]["rounds"] = args.rounds
    if args.n_agents: cfg["debate"]["n_agents"] = args.n_agents
    if args.seed is not None: cfg["seed"] = args.seed
    if args.model: cfg["models"]["agents"]["model"] = args.model
    if args.backend: cfg["models"]["agents"]["backend"] = args.backend
    if args.run_name: cfg["run_name"] = args.run_name
    if args.local_path: cfg["data"].update(source="local", local_path=args.local_path)

    seed = cfg["seed"]
    random.seed(seed); np.random.seed(seed)
    out = os.path.join(cfg["out_dir"], cfg["run_name"])
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    items = load_mmlu(cfg["data"], seed)
    backend, mcfg = build_backends({"agents": cfg["models"]["agents"]}, seed)["agents"]
    debates = make_debates(items)
    t0 = time.time()
    for r in range(cfg["debate"]["rounds"]):
        print(f"[run] round {r + 1}/{cfg['debate']['rounds']}: {len(debates)} debates x {cfg['debate']['n_agents']} agents")
        run_round(debates, r, backend, mcfg, cfg["debate"])
    print(f"[run] generation done in {time.time() - t0:.0f}s")
    with open(os.path.join(out, "debates.jsonl"), "w") as f:
        for d in debates:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"[run] wrote {out}/debates.jsonl ; next: python analyze_changes.py --run {out}")


if __name__ == "__main__":
    main()
