"""14: evaluation metrics."""
from src.evaluation.metrics import aggregate, bleu, exact_match, per_example, token_f1


def test_bleu_identity_and_disjoint():
    s = "Nabo Gass (25 August, 1954 in Ebingen, Germany) is a German painter."
    assert abs(bleu(s, s) - 100.0) < 1e-6
    assert bleu("completely different words here now", s) < 5


def test_token_f1_set_based():
    assert token_f1("a b c", "a b c") == 1.0
    assert abs(token_f1("a b", "a b c d") - (2 * 1.0 * 0.5 / 1.5)) < 1e-9
    assert token_f1("x", "a") == 0.0
    assert token_f1("a a a b", "a b") == 1.0  # sets, as in the official code


def test_exact_match_normalisation():
    assert exact_match("a  b ", "a b")
    assert not exact_match("A b", "a b")  # case preserved
    assert not exact_match("a b.", "a b")


def test_per_example_and_aggregate():
    rows = [per_example("a b", "a b"), per_example("a", "b")]
    agg = aggregate(rows, ["exact", "token_f1"])
    assert agg["exact"] == 50.0 and agg["token_f1"] == 50.0 and agg["exact_sem"] > 0
