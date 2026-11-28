"""Simulated PK / LK Annotation holdouts (ticket 11).

APPROXIMATION, NOT THE OFFICIAL PK SCORE.  Train set Annotations come from one time snapshot, so
we cannot observe Annotations that appear after a deadline.  We simulate "a protein that already
has Annotations receives new ones" by hiding part of the Annotations of proteins we do have:

PK-like: for a protein annotated in all three Aspects, in each Aspect hide some of its most
specific ("leaf") Annotations -- those that are not an ancestor of another Annotation of the same
protein and Aspect.  The rest stay as Known annotations (at least one per Aspect, so the protein
stays PK).  Hiding only leaves guarantees the hidden term is genuinely new: it is not implied
(by Label propagation) by anything still known.  Aspects with a single Annotation cannot be split
and have no new truth; the protein is not scored in that Aspect.
  mode "random":   a seeded random subset of the leaves.
  mode "specific": the leaves with the highest IA (the most informative new terms).
  fraction: share of the leaves hidden, rounded, at least 1 and capped so known stays non-empty.

LK-like: for Aspect A, every protein annotated in A and in at least one other Aspect has all its
A-Annotations hidden; the other Aspects stay known (so the protein is LK for A).

Leakage control: a hidden (protein, term) pair must not appear in anything used for prediction.
`assert_no_leak` checks this against the Label sets a predictor is trained on.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph

MODES = ("random", "specific")
_COLS = ["protein", "term", "aspect"]


class LeakageError(AssertionError):
    pass


@dataclass(frozen=True)
class Holdout:
    """known: Annotations visible to the metric and to any protein-specific predictor input;
    hidden: Annotations to predict.  Both: DataFrame[protein, term, aspect]; known + hidden =
    the original Annotations of the proteins in the holdout (for PK an Aspect that could not be
    split keeps everything in known)."""

    known: pd.DataFrame
    hidden: pd.DataFrame

    @property
    def proteins(self) -> list[str]:
        return sorted(set(self.known["protein"]) | set(self.hidden["protein"]))

    def truth(self) -> pd.DataFrame:
        """Annotations at "evaluation time": known plus hidden."""
        return pd.concat([self.known, self.hidden], ignore_index=True)


def _leaves(terms: list[str], graph: GoGraph) -> list[str]:
    """Annotations that are not a proper ancestor of another Annotation in `terms`."""
    covered: set[str] = set()
    for t in terms:
        covered |= graph.ancestors(t)
    return sorted(t for t in terms if t not in covered)


def _pick(leaves: list[str], n_hide: int, mode: str, ia: Mapping[str, float],
          rng: np.random.Generator) -> list[str]:
    if mode == "specific":
        return sorted(leaves, key=lambda t: (-float(ia.get(t, 0.0)), t))[:n_hide]
    idx = rng.permutation(len(leaves))[:n_hide]
    return [leaves[i] for i in idx]


def make_pk_holdout(annotations: pd.DataFrame, proteins, graph: GoGraph, ia: Mapping[str, float],
                    mode: str = "random", fraction: float = 0.3, seed: int = 0) -> Holdout:
    """PK-like holdout over `proteins` (only those annotated in all three Aspects are used)."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    sub = annotations[annotations["protein"].isin(set(proteins))]
    rng = np.random.default_rng(seed)
    known_rows, hidden_rows = [], []
    for protein, g in sub.groupby("protein", sort=True):
        by_aspect = {aspect: sorted(set(g.loc[g["aspect"] == aspect, "term"])) for aspect in ASPECTS}
        if any(len(v) == 0 for v in by_aspect.values()):
            continue  # not PK-eligible
        for aspect in ASPECTS:  # fixed order, so the rng stream is deterministic
            terms = by_aspect[aspect]
            hidden: set[str] = set()
            if len(terms) >= 2:
                leaves = _leaves(terms, graph)
                n_hide = min(max(1, round(fraction * len(leaves))), len(leaves), len(terms) - 1)
                hidden = set(_pick(leaves, n_hide, mode, ia, rng))
            for t in terms:
                (hidden_rows if t in hidden else known_rows).append((protein, t, aspect))
    return Holdout(pd.DataFrame(known_rows, columns=_COLS), pd.DataFrame(hidden_rows, columns=_COLS))


def make_lk_holdout(annotations: pd.DataFrame, proteins, aspect: str) -> Holdout:
    """LK-like holdout for `aspect`: hide all `aspect` Annotations of proteins that also have
    Annotations in another Aspect.  `hidden` holds exactly those; `known` the other Aspects."""
    if aspect not in ASPECTS:
        raise ValueError(f"aspect must be one of {ASPECTS}, got {aspect!r}")
    sub = annotations[annotations["protein"].isin(set(proteins))][_COLS]
    has_other = set(sub.loc[sub["aspect"] != aspect, "protein"])
    has_aspect = set(sub.loc[sub["aspect"] == aspect, "protein"])
    sub = sub[sub["protein"].isin(has_other & has_aspect)]
    return Holdout(sub[sub["aspect"] != aspect].reset_index(drop=True),
                   sub[sub["aspect"] == aspect].reset_index(drop=True))


def assert_no_leak(train_label_sets: Mapping[str, frozenset], holdout: Holdout) -> None:
    """Raise LeakageError if anything hidden is visible to a predictor trained on `train_label_sets`.

    (1) No protein of the holdout is a training protein: its Label set would contain the hidden
    terms and feed the prior counts / training targets.  (2) No (protein, term) pair is both
    known and hidden."""
    overlap = set(holdout.proteins) & set(train_label_sets)
    if overlap:
        raise LeakageError(
            f"{len(overlap)} holdout proteins are in the training Label sets, e.g. {sorted(overlap)[:3]}")
    both = holdout.known.merge(holdout.hidden, on=["protein", "term"])
    if len(both):
        raise LeakageError("a (protein, term) pair is both known and hidden")
