from mad.stats import boot_ci, vote_credit


def test_clear_majority():
    assert vote_credit(["A", "A", "A", "B"], "A") == 1.0
    assert vote_credit(["A", "A", "A", "B"], "B") == 0.0


def test_two_way_tie_gives_half_credit():
    assert vote_credit(["A", "A", "B", "B"], "A") == 0.5
    assert vote_credit(["A", "A", "B", "B"], "C") == 0.0


def test_three_way_tie():
    assert abs(vote_credit(["A", "A", "B", "B", "C", "C"], "C") - 1 / 3) < 1e-12


def test_unparsed_answers_are_ignored():
    assert vote_credit([None, None, None, "B"], "B") == 1.0
    assert vote_credit([None, None], "A") == 0.0


def test_boot_ci_contains_mean():
    m, lo, hi = boot_ci([0, 1, 1, 0, 1, 1, 1, 0], n_boot=2000)
    assert lo <= m <= hi
    assert abs(m - 5 / 8) < 1e-12
