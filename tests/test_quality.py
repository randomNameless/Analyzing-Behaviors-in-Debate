from mad.quality import auroc, label, split_by_question


def events(n_questions, per_question=3):
    return [{"qid": str(q), "new": "A", "gold": "A" if i % 2 else "B"}
            for q in range(n_questions) for i in range(per_question)]


def test_no_question_in_two_parts():
    ev = events(200)
    parts = split_by_question(ev, seed=0)
    qs = {k: {e["qid"] for e in v} for k, v in parts.items()}
    assert not (qs["train"] & qs["val"]) and not (qs["train"] & qs["test"]) and not (qs["val"] & qs["test"])
    assert sum(len(v) for v in parts.values()) == len(ev)
    assert len(qs["train"]) == 140 and len(qs["val"]) == 20 and len(qs["test"]) == 40


def test_split_is_deterministic():
    ev = events(50)
    a = split_by_question(ev, seed=0)
    b = split_by_question(ev, seed=0)
    assert [e["qid"] for e in a["test"]] == [e["qid"] for e in b["test"]]


def test_label():
    assert label({"new": "C", "gold": "C"}) == 1
    assert label({"new": "B", "gold": "C"}) == 0


def test_auroc():
    assert auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert auroc([0, 1], [0.5, 0.5]) == 0.5
