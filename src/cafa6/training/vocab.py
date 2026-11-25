"""Target vocabulary selection (per Aspect): by frequency, by IA coverage, by validation Weighted F-max.

All three methods return a list of at most K GO terms of one Aspect, ordered by their own ranking
(best first), deterministic: ties are broken by GO id.

* frequency      rank = number of Label sets (training proteins) containing the term.
* ia_coverage    rank = count * IA, i.e. the term's share of the training IA mass (the cumulative IA
                 mass of the first K terms is the largest any K terms can reach).
* validation_fmax  rank = marginal gain of the term to the micro Weighted F-max of a reference
                 model on a *selector fold* (see `validation_gain`).  The selector fold must be
                 different from the fold that is later scored, otherwise the score is optimistic.
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

import numpy as np

METHODS = ("frequency", "ia_coverage", "validation_fmax")


def term_counts(label_sets: Mapping[str, Iterable[str]], aspect_terms: set[str] | frozenset[str]) -> Counter:
    """Number of Label sets containing each term of the Aspect."""
    c: Counter = Counter()
    for labels in label_sets.values():
        c.update(t for t in labels if t in aspect_terms)
    return c


def _top(scores: Mapping[str, float], k: int) -> list[str]:
    return [t for t, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:k]]


def select_by_frequency(counts: Mapping[str, int], k: int) -> list[str]:
    return _top(counts, k)


def select_by_ia_coverage(counts: Mapping[str, int], ia: Mapping[str, float], k: int) -> list[str]:
    """Terms with IA 0 (roots) carry no mass and rank last."""
    return _top({t: c * float(ia.get(t, 0.0)) for t, c in counts.items()}, k)


def ia_mass_coverage(vocab: Iterable[str], counts: Mapping[str, int], ia: Mapping[str, float]) -> float:
    """Fraction of the Aspect's total IA mass (sum over pairs of count*IA) that `vocab` holds."""
    total = sum(c * float(ia.get(t, 0.0)) for t, c in counts.items())
    got = sum(counts.get(t, 0) * float(ia.get(t, 0.0)) for t in set(vocab))
    return got / total if total else 0.0


def validation_gain(terms: list[str], probs: np.ndarray, truth: np.ndarray, ia: Mapping[str, float],
                    thresholds: np.ndarray | None = None) -> dict[str, float]:
    """Marginal gain of each term to the micro Weighted F-max on the selector fold.

    probs, truth: (n_proteins, len(terms)) reference-model sigmoid scores and Label set indicators.
    At threshold tau the micro F is 2*TP / (P + T) with TP, P, T the IA-weighted counts of correct,
    predicted and true pairs.  Adding a term with (tp_t, p_t) changes F in the direction of
    tp_t - F/2 * p_t, so the term's gain at tau is IA_t * (tp_t - F(tau)/2 * p_t); we take it at the
    threshold tau* that maximises the full-vocabulary F and rank terms by that gain (descending).
    """
    thr = np.arange(1, 101) / 100.0 if thresholds is None else thresholds
    w = np.array([float(ia.get(t, 0.0)) for t in terms])
    truth = truth.astype(bool)
    big_t = float((truth.sum(0) * w).sum())
    best_f, best = -1.0, None
    for tau in thr:
        pred = probs >= tau
        tp = (pred & truth).sum(0) * w
        p = pred.sum(0) * w
        f = 2 * tp.sum() / (p.sum() + big_t) if (p.sum() + big_t) > 0 else 0.0
        if f > best_f:
            best_f, best = f, (tp, p)
    tp, p = best
    gain = tp - best_f / 2 * p
    return {t: float(g) for t, g in zip(terms, gain)}


def select_by_validation(gains: Mapping[str, float], k: int) -> list[str]:
    return _top(gains, k)
