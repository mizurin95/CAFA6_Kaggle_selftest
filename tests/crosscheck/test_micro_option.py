"""The `averaging="micro"` option reproduces cafaeval's `f_micro_w` convention (hand-computed)."""
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.metric import evaluate

# MF only: M0 (root, IA 0) <- M1 (IA 1) <- M2 (IA 2); M0 <- M3 (IA 3).
GRAPH = GoGraph(
    {"M0": frozenset(), "M1": frozenset({"M0"}), "M2": frozenset({"M1"}), "M3": frozenset({"M0"})},
    {t: "MF" for t in ("M0", "M1", "M2", "M3")},
)
IA = {"M0": 0.0, "M1": 1.0, "M2": 2.0, "M3": 3.0}
NO_KNOWN = pd.DataFrame(columns=["protein", "term"])


def _data():
    truth = pd.DataFrame([("P1", "M2"), ("P2", "M2")], columns=["protein", "term"])
    pred = pd.DataFrame([("P1", "M2", .9), ("P2", "M2", .9), ("P2", "M3", .9)],
                        columns=["protein", "term", "score"])
    return pred, truth


def test_macro_is_default_and_averages_per_protein():
    pred, truth = _data()
    g = evaluate(pred, truth, NO_KNOWN, IA, GRAPH).groups[("NK", "MF")]
    # P1 precision 3/3, P2 precision 3/6 -> macro 0.75; recall 1 -> F = 2*.75/1.75
    assert g.fmax == pytest.approx(2 * 0.75 / 1.75)


def test_micro_pools_sums_over_proteins():
    pred, truth = _data()
    g = evaluate(pred, truth, NO_KNOWN, IA, GRAPH, averaging="micro").groups[("NK", "MF")]
    # TP 6, predicted weight 9, truth weight 6 -> P = 2/3, R = 1 -> F = 0.8
    assert g.precision == pytest.approx(6 / 9)
    assert g.recall == pytest.approx(1.0)
    assert g.fmax == pytest.approx(0.8)


def test_unknown_averaging_is_rejected():
    pred, truth = _data()
    with pytest.raises(ValueError):
        evaluate(pred, truth, NO_KNOWN, IA, GRAPH, averaging="median")
