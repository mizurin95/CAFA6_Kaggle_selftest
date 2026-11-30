"""Target vocabulary selection: observable behaviour of the three methods."""
import numpy as np

from cafa6.training import vocab as V

LABELS = {
    "p1": {"R", "A", "B"}, "p2": {"R", "A", "B"}, "p3": {"R", "A", "C"}, "p4": {"R", "A"}, "p5": {"R", "D"},
}
TERMS = {"R", "A", "B", "C", "D"}
IA = {"R": 0.0, "A": 1.0, "B": 2.0, "C": 9.0, "D": 3.0}


def test_frequency_picks_most_frequent_ties_by_id():
    c = V.term_counts(LABELS, TERMS)
    assert c["R"] == 5 and c["A"] == 4
    assert V.select_by_frequency(c, 3) == ["R", "A", "B"]


def test_term_counts_restricted_to_aspect():
    assert "X" not in V.term_counts({"p": {"R", "X"}}, {"R"})


def test_ia_coverage_ranks_by_ia_mass_and_ignores_roots():
    c = V.term_counts(LABELS, TERMS)  # masses: A 4, B 4, C 9, D 3, R 0
    assert V.select_by_ia_coverage(c, IA, 3) == ["C", "A", "B"]
    assert V.select_by_ia_coverage(c, IA, 99)[-1] == "R"


def test_ia_coverage_beats_frequency_in_mass_for_same_k():
    c = V.term_counts(LABELS, TERMS)
    f = V.ia_mass_coverage(V.select_by_frequency(c, 2), c, IA)
    m = V.ia_mass_coverage(V.select_by_ia_coverage(c, IA, 2), c, IA)
    assert m >= f and 0 <= m <= 1


def test_k_larger_than_available_returns_all():
    c = V.term_counts(LABELS, TERMS)
    assert len(V.select_by_frequency(c, 100)) == 5


def test_validation_gain_prefers_correct_terms_over_noise():
    rng = np.random.default_rng(0)
    truth = np.zeros((200, 3), dtype=np.uint8)
    truth[:100, 0] = 1                       # term 0: perfectly predicted
    truth[:, 1] = rng.random(200) < 0.3      # term 1: predicted at random
    probs = np.stack([truth[:, 0] * 0.9, rng.random(200) * 0.6, truth[:, 0] * 0.0 + 0.05], axis=1)
    g = V.validation_gain(["a", "b", "c"], probs, truth, {"a": 1, "b": 1, "c": 1})
    assert g["a"] > 0 and g["a"] > g["b"] and g["a"] > g["c"]
    assert V.select_by_validation(g, 1) == ["a"]


def test_selection_is_deterministic():
    c = V.term_counts(LABELS, TERMS)
    assert V.select_by_ia_coverage(c, IA, 4) == V.select_by_ia_coverage(c, IA, 4)
