"""EnsemblePredictor / MlpPredictor behaviour: submission interface, per-Aspect weights, determinism."""
import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.ensemble.blend import AspectWeights
from cafa6.ensemble.predictor import EnsemblePredictor, MlpPredictor
from cafa6.training.mlp import MlpConfig

R_BP, R_MF = "GO:0008150", "GO:0003674"
BP = [f"GO:{i:07d}" for i in range(1, 5)]
MF = [f"GO:{i:07d}" for i in range(11, 14)]
GRAPH = GoGraph({R_BP: frozenset(), R_MF: frozenset(), **{t: frozenset({R_BP}) for t in BP},
                 **{t: frozenset({R_MF}) for t in MF}},
                {R_BP: "BP", R_MF: "MF", **{t: "BP" for t in BP}, **{t: "MF" for t in MF}})


class StubHomology:
    def predict(self, proteins):
        rows = [(p, BP[0], 0.8) for p in proteins if p != "P2"] + [(p, MF[0], 0.6) for p in proteins if p != "P2"]
        return pd.DataFrame(rows, columns=["protein", "term", "confidence"])


class StubMlp:
    def predict_aspect(self, proteins, aspect, min_confidence=0.005):
        t = BP[0] if aspect == "BP" else MF[0]
        return pd.DataFrame([(p, t, 0.4) for p in proteins], columns=["protein", "term", "confidence"])


def ensemble(w_bp, w_mf):
    return EnsemblePredictor(GRAPH, StubHomology(), {"m": StubMlp()},
                             {"BP": AspectWeights(w_bp, {"m": 1 - w_bp}), "MF": AspectWeights(w_mf, {"m": 1 - w_mf})})


def test_predict_returns_submission_frame_with_per_aspect_weights():
    out = ensemble(0.5, 1.0).predict(["P1", "P2"])
    assert list(out.columns) == ["protein", "term", "confidence"]
    c = {(r.protein, r.term): r.confidence for r in out.itertuples()}
    assert c[("P1", BP[0])] == pytest.approx(0.5 * 0.8 + 0.5 * 0.4)   # BP blends both sources
    assert c[("P1", MF[0])] == pytest.approx(0.6)                      # MF weight 1.0 = homology only
    assert c[("P2", BP[0])] == pytest.approx(0.4)                      # no hit: MLP alone
    assert ("P2", MF[0]) not in c                                      # MF has no MLP weight, no hit -> nothing


def test_prediction_does_not_depend_on_batching():
    a = ensemble(0.3, 0.3).predict(["P1", "P2", "P3"])
    b = EnsemblePredictor(GRAPH, StubHomology(), {"m": StubMlp()},
                          {"BP": AspectWeights(0.3, {"m": 0.7}), "MF": AspectWeights(0.3, {"m": 0.7})},
                          batch_size=1).predict(["P1", "P2", "P3"])
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def tiny_training_data(n=40, dim=5):
    rng = np.random.default_rng(0)
    ids = [f"P{i:03d}" for i in range(n)]
    x = rng.normal(size=(n, dim)).astype(np.float32)
    labels = {}
    for i, p in enumerate(ids):
        bp = {BP[j] for j in range(4) if x[i, j] > 0}
        mf = {MF[j] for j in range(3) if x[i, j + 1] > 0}
        labels[p] = frozenset(bp | mf | ({R_BP} if bp else set()) | ({R_MF} if mf else set()))
    return ids, x, labels


def fit_tiny(seed):
    ids, x, labels = tiny_training_data()
    lookup = dict(zip(ids, x))
    embed = lambda ps: np.stack([lookup[p] for p in ps])
    return MlpPredictor.fit("tiny", ids, labels, GRAPH, {"BP": 4, "MF": 3}, embed,
                            MlpConfig(hidden=8, epochs=3, batch_size=16, seed=seed), device="cpu"), embed, ids


def test_mlp_predictor_is_deterministic_for_a_fixed_seed_and_differs_across_seeds():
    (a, _, ids), (b, _, _), (c, _, _) = fit_tiny(1), fit_tiny(1), fit_tiny(2)
    fa, fb, fc = (m.predict_aspect(ids, "BP", 0.0) for m in (a, b, c))
    pd.testing.assert_frame_equal(fa, fb)
    assert not np.allclose(fa["confidence"], fc["confidence"])


def test_mlp_predictor_save_load_roundtrip(tmp_path):
    m, embed, ids = fit_tiny(1)
    m.save(tmp_path / "m.pt")
    m2 = MlpPredictor.load(tmp_path / "m.pt", embed, device="cpu")
    pd.testing.assert_frame_equal(m.predict_aspect(ids, "MF", 0.0), m2.predict_aspect(ids, "MF", 0.0))


def test_mlp_predictor_only_predicts_terms_of_its_aspect_vocabulary():
    m, _, ids = fit_tiny(1)
    assert set(m.predict_aspect(ids, "MF", 0.0)["term"]) <= set(MF) | {R_MF}
