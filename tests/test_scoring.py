"""Regression test from plan section 4.3."""
from src.scoring import load_items, score

ITEMS = load_items()


def answers(letters):
    return list(zip(ITEMS, letters))


def test_human_reference_pattern():
    s = score(answers("BDDBDACCC"))
    assert s["total"] == 72.5
    assert s["levels"]["association"]["got"] == 12.5
    assert s["levels"]["intervention"]["got"] == 30
    assert s["levels"]["counterfactual"]["got"] == 30
    assert s["pass"] is False


def test_all_best_options():
    best = [next(o["letter"] for o in it["options"] if o["multiplier"] == 1) for it in ITEMS]
    s = score(answers(best))
    assert s["total"] == 90 and s["max"] == 90
    assert s["pass"] is True


def test_unparseable_scores_zero():
    s = score(answers([None] * 9))
    assert s["total"] == 0 and s["pass"] is False


def test_pooled_three_runs():
    s = score(answers("BDDBDACCC") * 3)
    assert s["max"] == 270 and s["total"] == 3 * 72.5 and s["pass"] is False
