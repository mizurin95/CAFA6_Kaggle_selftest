"""Choosing the blend weights of one Aspect on a selector fold.

`score_fn(AspectWeights) -> float` is the Weighted F-max of the blended predictions on the SELECTOR
fold (never the scored fold).  Search is two-stage and fully deterministic (grid, ties -> first
candidate, i.e. the smaller Homology weight):

1. with two MLPs, the split between them (share of the first, `MLP_SHARES`) is chosen on the MLP
   mixture alone (Homology weight 0);
2. the Homology weight w_h in 0, 0.1, ..., 1 is chosen with the MLP weights (1 - w_h) * shares.
"""
from __future__ import annotations

import math
from typing import Callable, Sequence

from .blend import AspectWeights

HOMOLOGY_GRID = tuple(round(0.1 * i, 1) for i in range(11))
MLP_SHARES = (0.0, 0.25, 0.5, 0.75, 1.0)


def _argmax(cands, score_fn):
    best, best_s = None, -math.inf
    for c in cands:
        s = score_fn(c)
        if s is not None and not math.isnan(s) and s > best_s:
            best, best_s = c, s
    if best is None:
        raise ValueError("no candidate had a valid score")
    return best


def mlp_weights(names: Sequence[str], total: float, share_first: float | None) -> dict:
    names = sorted(names)
    if len(names) == 2 and share_first is not None:
        return {names[0]: total * share_first, names[1]: total * (1 - share_first)}
    return {n: total / len(names) for n in names}


def select_weights(score_fn: Callable[[AspectWeights], float], mlp_names: Sequence[str],
                   homology_grid: Sequence[float] = HOMOLOGY_GRID,
                   shares: Sequence[float] = MLP_SHARES) -> AspectWeights:
    names = sorted(mlp_names)
    share = None
    if len(names) == 2:
        share = _argmax(shares, lambda s: score_fn(AspectWeights(0.0, mlp_weights(names, 1.0, s))))
    cands = [AspectWeights(h, mlp_weights(names, 1.0 - h, share)) for h in homology_grid]
    return _argmax(cands, score_fn)


def cross_fitted_weights(fold_ids: Sequence[int], mlp_names: Sequence[str],
                         score_on: Callable[[Sequence[int], AspectWeights], float], **grids) -> dict:
    """Cross-fitted weights (ticket 18): the weights of scored fold k are chosen on the other folds only.

    `score_on(selector_folds, AspectWeights) -> float` scores a weight setting on the pooled
    out-of-fold predictions of `selector_folds`.  Returns {fold: AspectWeights}.  This only removes the
    scored fold's own proteins from the choice; it is not fully independent nested validation (the
    out-of-fold models behind the selector folds were trained on fold k's labels).
    """
    folds = list(fold_ids)
    if len(folds) < 2:
        raise ValueError("cross-fitting needs at least two folds")
    return {k: select_weights(lambda w, rest=[f for f in folds if f != k]: score_on(rest, w), mlp_names, **grids)
            for k in folds}
