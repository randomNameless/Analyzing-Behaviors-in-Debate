from mad.debate import parse_answer


def test_standard_format():
    assert parse_answer("Some reasoning.\n\nAnswer: C", 4) == "C"


def test_variants():
    assert parse_answer("answer: (b)", 4) == "B"
    assert parse_answer("Answer: **D**", 4) == "D"
    assert parse_answer("Answer：A", 4) == "A"            # full-width colon
    assert parse_answer("So the answer is (C).", 4) == "C"


def test_last_answer_line_wins():
    assert parse_answer("Answer: A was my first idea.\nAnswer: B", 4) == "B"


def test_out_of_range_or_missing():
    assert parse_answer("Answer: E", 4) is None
    assert parse_answer("I am not sure.", 4) is None
    assert parse_answer(None, 4) is None
