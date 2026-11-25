"""Sigmoid scores -> postprocessed predictions -> Weighted F-max (macro and micro) for one Aspect."""
from __future__ import annotations

import numpy as np
import pandas as pd

from cafa6.metric import evaluate
from cafa6.postprocess import PostprocessConfig, postprocess

MIN_CONFIDENCE = 0.005  # below this the 3-decimal rounding of the submission gives 0
_EMPTY_KNOWN = pd.DataFrame({"protein": [], "term": []})


def probs_to_predictions(probs: np.ndarray, proteins: list[str], vocab: list[str], graph,
                         max_terms: int = 1500, ancestor_policy: str = "keep_ancestors",
                         round_decimals: int = 3, shard: int = 2000) -> pd.DataFrame:
    """Sigmoid outputs (n, K) -> Prediction propagation + max_terms cap -> rounded `score` frame."""
    cfg = PostprocessConfig(max_terms=max_terms, ancestor_policy=ancestor_policy)
    terms = np.asarray(vocab, dtype=object)
    prot = np.asarray(proteins, dtype=object)
    parts = []
    for lo in range(0, len(proteins), shard):
        p = probs[lo:lo + shard]
        r, c = np.nonzero(p >= MIN_CONFIDENCE)
        raw = pd.DataFrame({"protein": prot[lo:lo + shard][r], "term": terms[c],
                            "confidence": p[r, c].astype(np.float64)})
        if raw.empty:
            continue
        out = postprocess(raw, graph, cfg)
        conf = np.round(out["confidence"].to_numpy(np.float64), round_decimals)
        parts.append(out.assign(confidence=conf)[conf > 0].rename(columns={"confidence": "score"}))
    if not parts:
        return pd.DataFrame({"protein": [], "term": [], "score": []})
    return pd.concat(parts, ignore_index=True)


def score_aspect(probs: np.ndarray, proteins: list[str], vocab: list[str], aspect_truth: pd.DataFrame,
                 graph, ia, averagings=("macro", "micro"), aspect: str = "MF", **post_kw) -> dict:
    """Weighted F-max (NK, `aspect`) of the postprocessed predictions; truth = full Annotations
    of `proteins` in this Aspect (terms outside the vocabulary count as misses)."""
    preds = probs_to_predictions(probs, proteins, vocab, graph, **post_kw)
    truth = aspect_truth[aspect_truth["protein"].isin(set(proteins))]
    out = {}
    for avg in averagings:
        res = evaluate(preds, truth, _EMPTY_KNOWN, ia, graph, averaging=avg)
        out[avg] = float(res.groups[("NK", aspect)].fmax)
    return out
