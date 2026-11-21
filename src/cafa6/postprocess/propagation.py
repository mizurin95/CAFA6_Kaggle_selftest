"""Prediction propagation and the per-protein term limit (post-processor)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cafa6.data import GoGraph

COLUMNS = ("protein", "term", "confidence")
ANCESTOR_POLICIES = ("keep_ancestors", "drop_branch")


@dataclass(frozen=True)
class PostprocessConfig:
    """max_terms: limit per protein, measured after Prediction propagation (competition: 1500).

    ancestor_policy: what to do when the limit would cut ancestors of kept terms.
      - "keep_ancestors" (default): rank terms by (Confidence desc, number of ancestors asc,
        GO id asc) and keep the first max_terms. After Prediction propagation every ancestor
        has Confidence >= its descendants and strictly fewer ancestors, so it always ranks
        before them: the kept prefix is closed under ancestors (no orphan) and the limit is
        always feasible. If the ancestors of a deep term alone exceed max_terms, that term
        (and everything below it) is dropped, never its ancestors.
      - "drop_branch": rank by (Confidence desc, GO id asc), keep the first max_terms, then
        drop every kept term that lacks an ancestor, i.e. the whole branch below the first
        missing ancestor. May return fewer than max_terms terms.
    max_chunk_rows: soft bound on input rows processed at once (memory/speed trade-off only;
        never changes the result). Chunks are aligned to protein boundaries.
    """

    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    max_chunk_rows: int = 500_000

    def __post_init__(self):
        if self.ancestor_policy not in ANCESTOR_POLICIES:
            raise ValueError(f"ancestor_policy must be one of {ANCESTOR_POLICIES}, got {self.ancestor_policy!r}")
        if self.max_terms < 1:
            raise ValueError("max_terms must be >= 1")
        if self.max_chunk_rows < 1:
            raise ValueError("max_chunk_rows must be >= 1")


class _Vocab:
    """Terms of the input plus all their ancestors, coded in GO-id order, with a CSR ancestor table."""

    def __init__(self, graph: GoGraph, input_terms: np.ndarray):
        needed = set(input_terms.tolist())
        for t in input_terms.tolist():
            needed |= graph.ancestors(t)
        self.terms = np.array(sorted(needed), dtype=object)
        self.code = {t: i for i, t in enumerate(self.terms.tolist())}
        anc = [np.array(sorted(self.code[a] for a in graph.ancestors(t)), dtype=np.int64) for t in self.terms.tolist()]
        self.n_anc = np.array([len(a) for a in anc], dtype=np.int64)
        self.indptr = np.concatenate([[0], np.cumsum(self.n_anc)])
        # trailing 0 keeps indexing valid when no term has an ancestor
        self._padded = np.concatenate(anc + [np.zeros(1, dtype=np.int64)])

    def expand(self, row: np.ndarray, term: np.ndarray, include_self: bool):
        """Repeat each (row, term) once per ancestor (plus itself); returns (source row index, term code)."""
        extra = 1 if include_self else 0
        counts = self.n_anc[term] + extra
        src = np.repeat(np.arange(len(term)), counts)
        starts = np.cumsum(counts) - counts
        offset = np.arange(len(src)) - np.repeat(starts, counts)  # position inside the group
        if include_self:
            pos = np.maximum(self.indptr[term[src]] + offset - 1, 0)
            out = np.where(offset == 0, term[src], self._padded[pos])
        else:
            out = self._padded[self.indptr[term[src]] + offset]
        return src, out


def _propagate(vocab: _Vocab, prot: np.ndarray, term: np.ndarray, conf: np.ndarray, n_vocab: int):
    src, anc = vocab.expand(prot, term, include_self=True)
    key = prot[src] * n_vocab + anc
    order = np.argsort(key, kind="stable")
    key, c = key[order], conf[src][order]
    first = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    return key[first] // n_vocab, key[first] % n_vocab, np.maximum.reduceat(c, first)


def _cap(vocab: _Vocab, prot, term, conf, cfg: PostprocessConfig):
    n_vocab = len(vocab.terms)
    if cfg.ancestor_policy == "keep_ancestors":
        order = np.lexsort((term, vocab.n_anc[term], -conf, prot))
    else:
        order = np.lexsort((term, -conf, prot))
    prot, term, conf = prot[order], term[order], conf[order]
    start = np.flatnonzero(np.concatenate([[True], prot[1:] != prot[:-1]]))
    sizes = np.diff(np.concatenate([start, [len(prot)]]))
    pos = np.arange(len(prot)) - np.repeat(start, sizes)
    keep = pos < cfg.max_terms
    prot, term, conf = prot[keep], term[keep], conf[keep]
    if cfg.ancestor_policy == "drop_branch" and len(prot):
        # Ancestor sets are transitive, so one pass suffices: a term missing an ancestor
        # taints exactly the terms below it, and those are all removed here too.
        kept_key = np.sort(prot * n_vocab + term)
        src, anc = vocab.expand(prot, term, include_self=False)
        akey = prot[src] * n_vocab + anc
        idx = np.searchsorted(kept_key, akey)
        present = (idx < len(kept_key)) & (kept_key[np.minimum(idx, len(kept_key) - 1)] == akey)
        missing = np.bincount(src[~present], minlength=len(prot)) > 0
        prot, term, conf = prot[~missing], term[~missing], conf[~missing]
    return prot, term, conf


def postprocess(raw: pd.DataFrame, graph: GoGraph, config: PostprocessConfig | None = None) -> pd.DataFrame:
    """Prediction propagation, then the per-protein term limit.

    raw: columns protein, term, confidence; Confidence in (0, 1]. Rows whose term is not a valid
    GO term in graph are dropped (the competition drops them too); rows with Confidence <= 0 are
    dropped; duplicate (protein, term) rows keep the highest Confidence.
    Returns the same three columns, sorted by protein, Confidence descending, GO id; at most
    config.max_terms rows per protein, parent Confidence >= child Confidence, and (default
    policy) every kept term has all its ancestors kept. Deterministic for a fixed config.
    """
    cfg = config or PostprocessConfig()
    missing = [c for c in COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    conf_all = raw["confidence"].to_numpy(dtype=np.float64)
    if not np.isfinite(conf_all).all():
        raise ValueError("confidence contains NaN or Inf")
    if (conf_all > 1).any():
        raise ValueError("confidence must be <= 1")
    valid = raw["term"].isin(graph.terms).to_numpy() & (conf_all > 0)
    raw = raw.loc[valid, list(COLUMNS)]
    if raw.empty:
        return pd.DataFrame({c: pd.Series(dtype=object if c != "confidence" else float) for c in COLUMNS})

    prot_codes, proteins = pd.factorize(raw["protein"], sort=True)
    vocab = _Vocab(graph, raw["term"].unique().astype(object))
    term_codes = raw["term"].map(vocab.code).to_numpy(dtype=np.int64)
    conf = raw["confidence"].to_numpy(dtype=np.float64)
    order = np.argsort(prot_codes, kind="stable")
    prot_codes, term_codes, conf = prot_codes[order], term_codes[order], conf[order]

    bounds = np.flatnonzero(np.concatenate([[True], prot_codes[1:] != prot_codes[:-1]]))
    ends = np.concatenate([bounds[1:], [len(prot_codes)]])
    pieces, lo = [], 0
    while lo < len(bounds):
        hi = lo + 1
        while hi < len(bounds) and ends[hi] - bounds[lo] <= cfg.max_chunk_rows:
            hi += 1
        s, e = bounds[lo], ends[hi - 1]
        p, t, c = _propagate(vocab, prot_codes[s:e], term_codes[s:e], conf[s:e], len(vocab.terms))
        pieces.append(_cap(vocab, p, t, c, cfg))
        lo = hi
    p = np.concatenate([x[0] for x in pieces])
    t = np.concatenate([x[1] for x in pieces])
    c = np.concatenate([x[2] for x in pieces])
    return pd.DataFrame({"protein": proteins.to_numpy()[p], "term": vocab.terms[t], "confidence": c})
