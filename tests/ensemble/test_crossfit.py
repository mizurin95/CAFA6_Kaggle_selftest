"""Cross-fitted weights on synthetic OOF data (ticket 18).  Toy ontology per Aspect letter X in M, B, C:
X0 (root, IA 0) <- X1 (IA 1);  X0 <- X3 (IA 3).  Every protein's only true term is X3."""
import numpy as np
import pandas as pd
import pytest

from cafa6.data import ASPECTS, GoGraph
from cafa6.ensemble.evaluate import select_cross_fitted
from cafa6.ensemble.oof import save_oof

LETTER = {"MF": "M", "BP": "B", "CC": "C"}
GRAPH = GoGraph({f"{l}{i}": frozenset() if i == 0 else frozenset({f"{l}0"}) for l in "MBC" for i in (0, 1, 3)},
                {f"{l}{i}": a for a, l in LETTER.items() for i in (0, 1, 3)})
IA = {f"{l}{i}": float(i) for l in "MBC" for i in (0, 1, 3)}
PROTEINS = {0: ["P0a", "P0b"], 1: ["P1a", "P1b"]}   # fold -> proteins


class FakeData:
    """Fold 0: Homology is right (X3) and the MLP wrong (X1).  Fold 1: the other way round."""

    def __init__(self, oof_root):
        self.oof_root, self.graph, self.ia = oof_root, GRAPH, IA
        self.folds = {p: f for f, ps in PROTEINS.items() for p in ps}
        self.labels = {p: set() for p in self.folds}
        self.ann = pd.DataFrame([(p, f"{l}3", a) for p in self.folds for a, l in LETTER.items()],
                                columns=["protein", "term", "aspect"])
        self.aspect_of = {t: GRAPH.aspect(t) for t in GRAPH.terms}

    def homology_frame(self, fold):
        t = "3" if fold == 0 else "1"
        return pd.DataFrame([(p, f"{l}{t}", 0.75) for p in PROTEINS[fold] for l in "MBC"],
                            columns=["protein", "term", "confidence"])

    def split_aspects(self, frame):
        asp = frame["term"].map(self.aspect_of)
        return {a: frame[(asp == a).to_numpy()] for a in ASPECTS}


@pytest.fixture
def data(tmp_path):
    for fold, ps in PROTEINS.items():
        for a, l in LETTER.items():
            term = f"{l}1" if fold == 0 else f"{l}3"
            save_oof(tmp_path / "m", fold, a, ps, [term], np.full((len(ps), 1), 0.75, dtype=np.float32))
    return FakeData(tmp_path)


def test_each_folds_weights_are_chosen_from_the_other_fold_only(data):
    w = select_cross_fitted(data, [0, 1], ["m"], per_fold=10, seed=0)
    for aspect in ASPECTS:
        # fold 0 is scored with weights from fold 1, where only the MLP is right -> no Homology weight
        assert w[0][aspect].homology == pytest.approx(0.0)
        # fold 1 is scored with weights from fold 0, where Homology is right -> smallest winning weight
        assert w[1][aspect].homology == pytest.approx(0.6)
        assert w[1][aspect].mlp == {"m": pytest.approx(0.4)}


def test_compare_records_lines_up_reference_and_cross_fitted_scores():
    from cafa6.ensemble.evaluate import compare_records

    def rec(mf, bp, cc):
        return {"results": {"macro": {"H+x": {"fmax": {"MF": mf, "BP": bp, "CC": cc}, "nk_mean": (mf + bp + cc) / 3},
                                      "only-old": {"fmax": {"MF": 0, "BP": 0, "CC": 0}, "nk_mean": 0.0}}}}
    old, new = rec(0.6, 0.4, 0.5), {"results": {"macro": {"H+x": rec(0.5, 0.4, 0.6)["results"]["macro"]["H+x"]}}}
    rows = compare_records(old, new)
    assert rows == [("macro", "H+x", {"MF": (0.6, 0.5), "BP": (0.4, 0.4), "CC": (0.5, 0.6)}, (pytest.approx(0.5), pytest.approx(0.5)))]
