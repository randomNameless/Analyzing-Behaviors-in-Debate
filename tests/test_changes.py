from mad.changes import analyze, change_events, split_label


def msg(a):
    return {"text": f"Answer: {a}", "answer": a}


def debate(qid, gold, rounds):
    return {"qid": qid, "subject": "test", "question": "Q?\n\n(A) a\n(B) b\n(C) c\n(D) d", "n_choices": 4,
            "gold": gold, "rounds": [[msg(a) for a in r] for r in rounds]}


# the medical example from the report: B A B B -> A A A A -> A A A A, gold A
EXAMPLE = debate("12389", "A", ["BABB", "AAAA", "AAAA"])


def test_split_label():
    assert split_label(list("AAAA")) == "4-0"
    assert split_label(list("BABB")) == "3-1"
    assert split_label(list("AABB")) == "2-2"
    assert split_label(list("ABCC")) == "2-1-1"
    assert split_label(list("ABCD")) == "1-1-1-1"
    assert split_label(["A", "A", None, None]) == "2-1-1"   # each unparsed answer is its own group


def test_one_event_per_agent_and_later_round():
    ev = change_events([EXAMPLE])
    assert len(ev) == 4 * 2
    assert {e["round"] for e in ev} == {2, 3}


def test_changes_and_supporter_counts():
    ev = [e for e in change_events([EXAMPLE]) if e["round"] == 2]
    by_seat = {e["seat"]: e for e in ev}
    a1 = by_seat[0]                       # agent 1: B -> A
    assert a1["changed"] and a1["kind"] == "W->C"
    assert a1["n_others_agree_prev"] == 2  # agents 3 and 4 also said B
    assert a1["n_others_hold_new"] == 1    # only agent 2 said A
    # the others held A, B, B: the plurality is B, so moving to A is "held by some other agent"
    assert a1["dest"] == "to an answer held by some other agent"
    a2 = by_seat[1]                       # agent 2 keeps A
    assert not a2["changed"] and a2["kind"] == "C->C"
    assert a2["n_others_agree_prev"] == 0


def test_correct_to_wrong_and_destinations():
    d = debate("x", "D", ["CDDD", "CCCD", "DCCC"])
    ev = {(e["round"], e["seat"]): e for e in change_events([d])}
    e = ev[(2, 1)]                         # agent 2: D -> C, the answer only agent 1 held
    assert e["kind"] == "C->W"
    assert e["n_others_agree_prev"] == 2 and e["n_others_hold_new"] == 1
    assert ev[(3, 0)]["kind"] == "W->C"
    assert ev[(3, 1)]["dest"] == "kept"
    assert ev[(2, 2)]["dest"] == "to an answer held by some other agent"
    d3 = debate("z", "A", ["BAAD", "AAAD", "AAAD"])   # agent 1 moves to the others' clear plurality A
    assert {(e["round"], e["seat"]): e for e in change_events([d3])}[(2, 0)]["dest"] == "to others' plurality"
    d2 = debate("y", "A", ["BCDD", "ACDD", "ACDD"])
    e2 = {(e["round"], e["seat"]): e for e in change_events([d2])}[(2, 0)]
    assert e2["dest"] == "to an answer nobody held" and e2["kind"] == "W->C"


def test_analyze_accuracies():
    A, ev = analyze([EXAMPLE])
    assert A["n_changes"] == 3
    assert A["per_round"][0]["individual_acc"] == 0.25
    assert A["per_round"][0]["majority_acc"] == 0.0
    assert A["per_round"][-1]["majority_acc"] == 1.0
