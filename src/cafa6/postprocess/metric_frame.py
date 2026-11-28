"""The one place that turns Confidence predictions into the metric's input frame.

Everywhere else predictions carry a `confidence` column; only the metric (`cafa6.metric.evaluate`,
CAFA-evaluator format) wants `score`.  `to_metric_frame` applies Prediction propagation and the term
cap, rounds like the submission file and renames `confidence` -> `score`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .propagation import PostprocessConfig, postprocess
from .rounding import round_significant

_NO_CAP = 10**9


def confidence_to_score(preds: pd.DataFrame) -> pd.DataFrame:
    """The cafaeval boundary: rename `confidence` -> `score` (nothing else changes)."""
    return preds.rename(columns={"confidence": "score"})


def to_metric_frame(raw: pd.DataFrame, graph, max_terms: int = 1500,
                    ancestor_policy: str = "keep_ancestors",
                    significant_figures: int = 3) -> tuple[pd.DataFrame, int]:
    """(protein, term, confidence) -> (Prediction propagation + cap + rounding, `score` frame; terms the cap removed).

    Confidence is rounded to `significant_figures` (no floor, nothing becomes 0; monotone, so parent >=
    child survives).  The number of removed terms is the cap's effect only (propagated rows minus capped rows).
    """
    if raw.empty:
        return pd.DataFrame({"protein": [], "term": [], "score": []}), 0
    propagated = postprocess(raw, graph, PostprocessConfig(max_terms=_NO_CAP))
    capped = postprocess(propagated, graph, PostprocessConfig(max_terms=max_terms,
                                                              ancestor_policy=ancestor_policy))
    rounded = round_significant(capped["confidence"].to_numpy(np.float64), significant_figures)
    return confidence_to_score(capped.assign(confidence=rounded)), len(propagated) - len(capped)
