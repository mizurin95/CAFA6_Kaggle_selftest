"""Turn DIAMOND hits into per-term Confidence.

Each hit votes for every term of the hit protein's Label set (already Label-propagated).
With identity id in [0, 1] and per-hit weight w:

* ``max_identity``    Confidence(t) = max id over hits carrying t.
* ``identity_vote``   Confidence(t) = best_id * sum(w_h for hits with t) / sum(w_h), w = id.
* ``bitscore_vote``   same with w = bitscore.
* ``identity4_vote``  same with w = id**4 (sharper: the best hit dominates).

The vote variants are scaled by the best identity of the query so that a lone weak hit does not
get Confidence 1; all functions are monotone in hit quality and stay in (0, 1].
"""
from __future__ import annotations

from typing import Mapping

import numpy as np
import pandas as pd

AGGREGATIONS = {
    "max_identity": None,
    "identity_vote": lambda ident, bits: ident,
    "bitscore_vote": lambda ident, bits: bits,
    "identity4_vote": lambda ident, bits: ident ** 4,
}
_EMPTY = ["protein", "term", "confidence"]


def aggregate_hits(hits: pd.DataFrame, label_sets: Mapping[str, frozenset], aggregation: str) -> pd.DataFrame:
    """hits: columns query, subject, pident (percent), bitscore.  Returns protein, term, confidence."""
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"unknown aggregation {aggregation!r}; choose from {sorted(AGGREGATIONS)}")
    hits = hits[hits["subject"].isin(label_sets.keys())]
    if hits.empty:
        return pd.DataFrame(columns=_EMPTY)
    subjects = hits["subject"].unique()
    terms = sorted({t for s in subjects for t in label_sets[s]})
    tid = {t: i for i, t in enumerate(terms)}
    arrs = {s: np.fromiter((tid[t] for t in label_sets[s]), np.int64) for s in subjects}
    lens = np.array([len(arrs[s]) for s in hits["subject"]])
    qcodes, quniq = pd.factorize(hits["query"])
    ident = np.clip(hits["pident"].to_numpy(np.float64) / 100.0, 1e-6, 1.0)
    bits = hits["bitscore"].to_numpy(np.float64)
    rep = np.repeat(np.arange(len(hits)), lens)
    term = np.concatenate([arrs[s] for s in hits["subject"]])
    nq = len(quniq)
    best = np.zeros(nq)
    np.maximum.at(best, qcodes, ident)
    df = pd.DataFrame({"q": qcodes[rep], "t": term})
    if aggregation == "max_identity":
        df["v"] = ident[rep]
        g = df.groupby(["q", "t"], sort=False)["v"].max()
    else:
        w = AGGREGATIONS[aggregation](ident, bits)
        wsum = np.zeros(nq)
        np.add.at(wsum, qcodes, w)
        df["v"] = w[rep]
        g = df.groupby(["q", "t"], sort=False)["v"].sum()
        qi = g.index.get_level_values(0).to_numpy()
        g = g * best[qi] / wsum[qi]
    q = g.index.get_level_values(0).to_numpy()
    t = g.index.get_level_values(1).to_numpy()
    conf = np.clip(g.to_numpy(), 0.0, 1.0)
    out = pd.DataFrame({"protein": np.asarray(quniq, dtype=object)[q],
                        "term": np.asarray(terms, dtype=object)[t], "confidence": conf})
    return out[out["confidence"] > 0].reset_index(drop=True)
