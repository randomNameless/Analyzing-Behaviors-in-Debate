"""Train an LLM to classify an answer change as GOOD (new answer correct) or BAD (new answer wrong).

  python analyze_changes.py --run outputs/<run_name>                 # first: writes changes.jsonl
  python train_classifier.py --run outputs/<run_name>                # LoRA fine-tuning of Qwen/Qwen3-4B
  python train_classifier.py --run outputs/<run_name> --zero_shot    # same prompt, no training (prompted baseline)

The classifier reads the question, the agent's previous message, the other agents' messages and the agent's new
message. It never sees the gold answer. Labels come from the gold answer, so no human annotation is needed.
The score is p(GOOD) = softmax over the next-token logits of "GOOD" and "BAD" after the prompt.
Questions are split 70/10/20 into train/val/test (same split as predict_baselines.py); the epoch with the best
validation AUROC is evaluated on the test questions.

Needs: torch, transformers, peft (pip install peft)."""
import argparse
import json
import os
import random

import torch

from mad.changes import load
from mad.quality import build_messages, label, report, split_by_question
from mad.stats import f3


def encode(tok, events, max_len, thinking_kw):
    texts = []
    for e in events:
        msgs = build_messages(e)
        if tok.chat_template:
            try:
                t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **thinking_kw)
            except TypeError:
                t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        else:
            t = msgs[0]["content"] + "\n\n" + msgs[1]["content"] + "\nAnswer:"
        texts.append(t)
    return texts


def batches(n, bs, shuffle, rng):
    idx = list(range(n))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def two_logits(model, tok, texts, max_len, ids, device):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_len).to(device)
    out = model(**enc).logits[:, -1, :]            # left padding: last position is the end of the prompt
    return out[:, ids].float()                     # columns: [BAD, GOOD]


@torch.no_grad()
def predict(model, tok, texts, max_len, ids, device, bs):
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    p = [0.0] * len(texts)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        lg = two_logits(model, tok, [texts[j] for j in b], max_len, ids, device)
        for j, v in zip(b, torch.softmax(lg, -1)[:, 1].tolist()):
            p[j] = v
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--changes", default="changes.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--zero_shot", action="store_true", help="no training; evaluate the prompted model")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--eval_bs", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_adapter", action="store_true", help="keep the best LoRA adapter in <run>/quality_lora")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    ev = load(os.path.join(args.run, args.changes))
    sp = split_by_question(ev, args.seed)
    y = {k: [label(e) for e in v] for k, v in sp.items()}
    print(f"[data] {len(ev)} changes; " + ", ".join(f"{k} {len(v)} ({sum(y[k])} good)" for k, v in sp.items()))
    if not sp["test"] or (not args.zero_shot and len(set(y["train"])) < 2):
        raise SystemExit("not enough answer changes; run more questions first")

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    tok.padding_side, tok.truncation_side = "left", "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True).to(device)
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in ("BAD", "GOOD")]
    if ids[0] == ids[1]:
        raise SystemExit("BAD and GOOD start with the same token for this tokenizer")
    X = {k: encode(tok, v, args.max_len, {"enable_thinking": False}) for k, v in sp.items()}

    log, best = [], None
    if args.zero_shot:
        name = "prompted (zero-shot)"
    else:
        from peft import LoraConfig, get_peft_model
        name = "LoRA fine-tuned"
        model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                                 task_type="CAUSAL_LM"))
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
        n_good = sum(y["train"])
        w = torch.tensor([len(y["train"]) / (2 * max(1, len(y["train"]) - n_good)),
                          len(y["train"]) / (2 * max(1, n_good))], device=device)      # balance the two classes
        steps = args.epochs * ((len(X["train"]) + args.bs - 1) // args.bs)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, 1 - s / max(1, steps)))
        best_state = None
        for ep in range(1, args.epochs + 1):
            model.train()
            tot, k = 0.0, 0
            for b in batches(len(X["train"]), args.bs, True, rng):
                lg = two_logits(model, tok, [X["train"][i] for i in b], args.max_len, ids, device)
                tgt = torch.tensor([y["train"][i] for i in b], device=device)
                loss = torch.nn.functional.cross_entropy(lg, tgt, weight=w)
                (loss / args.grad_accum).backward()
                tot, k = tot + loss.item(), k + 1
                if k % args.grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step(); opt.zero_grad()
                sched.step()
                if k % 50 == 0:
                    print(f"[train] epoch {ep} step {k} loss {tot / k:.4f}", flush=True)
            opt.step(); opt.zero_grad()
            rv = report(y["val"], predict(model, tok, X["val"], args.max_len, ids, device, args.eval_bs)) \
                if X["val"] else {"auroc": float("nan"), "accuracy": float("nan")}
            log.append({"epoch": ep, "train_loss": tot / max(1, k), "val_auroc": rv["auroc"], "val_accuracy": rv["accuracy"]})
            print(f"[val] epoch {ep} loss {tot / max(1, k):.4f} AUROC {f3(rv['auroc'])} acc {f3(rv['accuracy'])}", flush=True)
            score = rv["auroc"] if rv["auroc"] == rv["auroc"] else 0.0
            if best is None or score > best[1]:
                best = (ep, score)
                best_state = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.data.copy_(best_state[n].to(p.device))
        if args.save_adapter:
            model.save_pretrained(os.path.join(args.run, "quality_lora"))

    p_te = predict(model, tok, X["test"], args.max_len, ids, device, args.eval_bs)
    res = report(y["test"], p_te)
    tag = "zeroshot" if args.zero_shot else "lora"
    with open(os.path.join(args.run, f"quality_{tag}_predictions.jsonl"), "w") as f:
        for e, t, s in zip(sp["test"], y["test"], p_te):
            f.write(json.dumps({"qid": e["qid"], "seat": e["seat"], "round": e["round"], "kind": e["kind"],
                                "good": t, "p_good": s}) + "\n")
    L = [f"# Good vs bad answer changes, {name}: {os.path.basename(os.path.normpath(args.run))}", "",
         f"- model `{args.model}`; {len(ev)} answer changes; train {len(sp['train'])} / val {len(sp['val'])} / "
         f"test {len(sp['test'])} ({sum(y['test'])} good); split by question, seed {args.seed}"]
    if not args.zero_shot:
        L += [f"- LoRA r={args.lora_r}, lr {args.lr}, batch {args.bs}x{args.grad_accum}, {args.epochs} epochs; "
              f"epoch {best[0]} chosen on validation AUROC", "",
              "| epoch | train loss | val AUROC | val accuracy |", "|---|---|---|---|"]
        L += [f"| {r['epoch']} | {r['train_loss']:.4f} | {f3(r['val_auroc'])} | {f3(r['val_accuracy'])} |" for r in log]
    L += ["", "Test questions (threshold 0.5; bad precision/recall = quality of flagging bad changes):", "",
          "| model | accuracy | majority baseline | AUROC | bad precision | bad recall |", "|---|---|---|---|---|---|",
          f"| {name} | {f3(res['accuracy'])} | {f3(res['majority_baseline'])} | {f3(res['auroc'])} | "
          f"{f3(res['bad_precision'])} | {f3(res['bad_recall'])} |", ""]
    md = "\n".join(L)
    with open(os.path.join(args.run, f"quality_{tag}.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.run, f"quality_{tag}.json"), "w") as f:
        json.dump({"test": res, "log": log, "args": vars(args)}, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
