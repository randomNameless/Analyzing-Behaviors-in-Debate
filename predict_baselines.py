"""Can we tell a good answer change from a bad one WITHOUT a fine-tuned LLM?  (CPU only, needs scikit-learn)

  python predict_baselines.py --run outputs/<run_name>

Label: 1 if the new answer is correct, 0 otherwise (from the gold answer; never shown to the models).
Models, all evaluated on the same held-out questions as train_classifier.py:
  majority        always predict the more frequent class
  support         logistic regression on counts: how many other agents held the agent's old answer / its new answer, round
  text            logistic regression on TF-IDF of the agent's new message
  support+text    both"""
import argparse
import json
import os

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from mad.changes import load
from mad.quality import label, report, split_by_question
from mad.stats import f3


def support_features(E):
    return np.array([[e["n_others_agree_prev"], e.get("n_others_hold_new", 0), e["round"],
                      e.get("n_others_hold_new", 0) - e["n_others_agree_prev"]] for e in E], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--changes", default="changes.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ev = load(os.path.join(args.run, args.changes))
    sp = split_by_question(ev, args.seed)
    tr, te = sp["train"] + sp["val"], sp["test"]
    ytr, yte = [label(e) for e in tr], [label(e) for e in te]
    if len(set(ytr)) < 2 or len(te) == 0:
        raise SystemExit(f"not enough data: {len(tr)} train changes ({sum(ytr)} good), {len(te)} test changes")
    res = {"majority": report(yte, [float(np.mean(ytr) >= 0.5)] * len(yte))}

    Xs_tr, Xs_te = support_features(tr), support_features(te)
    m = LogisticRegression(max_iter=1000, class_weight="balanced").fit(Xs_tr, ytr)
    res["support"] = report(yte, m.predict_proba(Xs_te)[:, 1])

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xt_tr, Xt_te = tf.fit_transform([e["new_text"] for e in tr]), tf.transform([e["new_text"] for e in te])
    m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0).fit(Xt_tr, ytr)
    res["text"] = report(yte, m.predict_proba(Xt_te)[:, 1])

    Xc_tr, Xc_te = hstack([Xt_tr, csr_matrix(Xs_tr)]).tocsr(), hstack([Xt_te, csr_matrix(Xs_te)]).tocsr()
    m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xc_tr, ytr)
    res["support+text"] = report(yte, m.predict_proba(Xc_te)[:, 1])

    L = [f"# Predicting good vs bad answer changes (baselines): {os.path.basename(os.path.normpath(args.run))}", "",
         f"- {len(ev)} answer changes; train {len(tr)} ({sum(ytr)} good), test {len(te)} ({sum(yte)} good); split by question, seed {args.seed}",
         "- good = the new answer is correct; bad precision/recall = quality of flagging bad changes at threshold 0.5", "",
         "| model | accuracy | AUROC | bad precision | bad recall |", "|---|---|---|---|---|"]
    for k, r in res.items():
        L.append(f"| {k} | {f3(r['accuracy'])} | {f3(r['auroc'])} | {f3(r['bad_precision'])} | {f3(r['bad_recall'])} |")
    md = "\n".join(L) + "\n"
    with open(os.path.join(args.run, "quality_baselines.md"), "w") as f:
        f.write(md)
    with open(os.path.join(args.run, "quality_baselines.json"), "w") as f:
        json.dump(res, f, indent=2)
    print(md)


if __name__ == "__main__":
    main()
