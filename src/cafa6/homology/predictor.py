"""Homology transfer predictor implementing the submission predictor interface."""
from __future__ import annotations

from typing import Mapping, Sequence

import pandas as pd

from .aggregate import aggregate_hits
from .diamond import DiamondSearcher


class HomologyPredictor:
    """predict(proteins) -> DataFrame[protein, term, confidence].

    `label_sets` are the Label sets of the proteins in the DIAMOND database (for validation fold
    k: the other folds only).  `sequences` must contain these proteins and the queries.  Pass
    `hits` to reuse a previous search (e.g. to compare aggregations) instead of running DIAMOND.
    Proteins without a hit get no rows.
    """

    def __init__(self, sequences: Mapping[str, str], label_sets: Mapping[str, frozenset], workdir=None,
                 aggregation: str = "max_identity", hits: pd.DataFrame | None = None, **diamond_kwargs):
        self.label_sets = label_sets
        self.aggregation = aggregation
        self._hits = hits
        self._searched: set[str] = set(hits["query"]) if hits is not None else set()
        self.searcher = None
        if hits is None:
            self.searcher = DiamondSearcher(sequences, list(label_sets), workdir, **diamond_kwargs)

    @property
    def hits(self) -> pd.DataFrame:
        if self._hits is None:
            return pd.DataFrame(columns=["query", "subject", "pident", "bitscore"])
        return self._hits

    def search(self, proteins: Sequence[str]) -> pd.DataFrame:
        """Run DIAMOND once for proteins not searched yet; cache the hits."""
        if self.searcher is not None:
            todo = [p for p in proteins if p not in self._searched]
            if todo:
                new = self.searcher.search(todo)
                self._hits = new if self._hits is None else pd.concat([self._hits, new], ignore_index=True)
                self._searched.update(todo)
        return self.hits

    def predict(self, proteins: Sequence[str]) -> pd.DataFrame:
        h = self.search(proteins)
        h = h[h["query"].isin(set(proteins))]
        return aggregate_hits(h, self.label_sets, self.aggregation)
