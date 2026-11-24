"""OOF cache round trip and the selector-fold invariant."""
import numpy as np
import pandas as pd
import pytest

from cafa6.ensemble.evaluate import FrameSource, selector_fold
from cafa6.ensemble.oof import load_oof, probs_to_frame, save_oof


def test_oof_cache_roundtrip_and_sparse_frame(tmp_path):
    probs = np.array([[0.9, 0.001, 0.2], [0.0, 0.5, 0.004]], dtype=np.float32)
    save_oof(tmp_path, 3, "MF", ["P1", "P2"], ["T1", "T2", "T3"], probs)
    ids, terms, back = load_oof(tmp_path, 3, "MF")
    assert ids == ["P1", "P2"] and terms == ["T1", "T2", "T3"]
    f = probs_to_frame(back, ids, terms, min_confidence=0.005)
    got = {(r.protein, r.term): r.confidence for r in f.itertuples()}
    assert got == pytest.approx({("P1", "T1"): 0.9, ("P1", "T3"): 0.2, ("P2", "T2"): 0.5}, abs=1e-3)  # float16


def test_selector_fold_is_never_the_scored_fold():
    for n in (2, 5):
        for k in range(n):
            assert selector_fold(k, n) != k and 0 <= selector_fold(k, n) < n


def test_frame_source_returns_only_requested_proteins():
    f = pd.DataFrame({"protein": ["B", "A", "B", "C"], "term": list("wxyz"), "confidence": [.1, .2, .3, .4]})
    out = FrameSource(f).predict(["B", "C"])
    assert sorted(zip(out.protein, out.term)) == [("B", "w"), ("B", "y"), ("C", "z")]
    assert len(FrameSource(f).predict(["Q"])) == 0
