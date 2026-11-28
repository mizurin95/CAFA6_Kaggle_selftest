"""Submission writer: predictor output -> Prediction propagation + 1500-term cap -> rounded file."""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import pandas as pd

from cafa6.data import GoGraph, build_label_sets, load_annotations, load_train_protein_ids
from cafa6.postprocess import PostprocessConfig, postprocess

CONFIDENCE_DECIMALS = 3  # rows rounding to 0 are dropped, so the smallest written Confidence is 0.001


@dataclass(frozen=True)
class SubmissionConfig:
    """seed: tie-breaking of the frequency-prior ranking (same seed + config -> identical file).
    max_terms / ancestor_policy: see cafa6.postprocess.PostprocessConfig (limit applies to the final file).
    shard_proteins: proteins predicted, post-processed and written at a time (memory bound only;
        never changes the file).
    prior_top_terms: number of most frequent GO terms the frequency prior predicts per protein.
    """

    seed: int = 0
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    shard_proteins: int = 2000
    prior_top_terms: int = 1000

    @classmethod
    def from_dict(cls, d: dict) -> "SubmissionConfig":
        unknown = set(d) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


class Predictor(Protocol):
    def predict(self, proteins: Sequence[str]) -> pd.DataFrame:
        """Raw predictions for these proteins: columns protein, term, confidence in (0, 1]."""


class FrequencyPriorPredictor:
    """Term frequency in the Train set Label sets; the same ranking for every protein.

    Confidence = (number of Label sets containing the term) / (largest such number), in (0, 1].
    Ties are ordered by a seeded shuffle, so the seed fixes which tied terms survive the cut.
    """

    def __init__(self, label_sets: dict[str, frozenset[str]], seed: int = 0, top_terms: int = 1000):
        counts: dict[str, int] = {}
        for labels in label_sets.values():
            for t in labels:
                counts[t] = counts.get(t, 0) + 1
        terms = np.array(sorted(counts), dtype=object)
        freq = np.array([counts[t] for t in terms], dtype=np.float64)
        shuffle = np.random.default_rng(seed).permutation(len(terms))
        order = shuffle[np.argsort(-freq[shuffle], kind="stable")][:top_terms]
        self._terms = terms[order]
        self._conf = freq[order] / freq.max() if len(freq) else freq

    def predict(self, proteins: Sequence[str]) -> pd.DataFrame:
        n, k = len(proteins), len(self._terms)
        return pd.DataFrame({
            "protein": np.repeat(np.asarray(proteins, dtype=object), k),
            "term": np.tile(self._terms, n),
            "confidence": np.tile(self._conf, n),
        })


def _round_and_drop_zero(df: pd.DataFrame) -> pd.DataFrame:
    """Round after propagation (rounding is monotone, so parent >= child survives); drop zeros.

    A dropped row is never an ancestor of a kept row: its ancestors have Confidence >= its own.
    """
    conf = np.round(df["confidence"].to_numpy(np.float64), CONFIDENCE_DECIMALS)
    out = df.assign(confidence=conf)
    return out[conf > 0]


def _format(conf: np.ndarray) -> np.ndarray:
    uniq, inv = np.unique(conf, return_inverse=True)
    text = [f"{u:.{CONFIDENCE_DECIMALS}f}".rstrip("0").rstrip(".") for u in uniq]
    return np.asarray(text, dtype=object)[inv]


def write_submission(
    data_dir: str | Path,
    output: str | Path,
    config: SubmissionConfig | None = None,
    predictor: Predictor | None = None,
) -> dict:
    """Write the submission file for every protein of the Test superset; returns {"proteins", "rows"}.

    data_dir layout (as in Data/): Train/go-basic.obo, Train/train_terms.tsv,
    Test/testsuperset.fasta. Without `predictor`, a FrequencyPriorPredictor is fitted on the
    Train set Label sets. Proteins are processed in sorted shards of config.shard_proteins, so
    memory does not depend on the Test superset size. The file is written to a temporary name
    and renamed, so an interrupted run never leaves a partial submission.
    """
    cfg = config or SubmissionConfig()
    data_dir, output = Path(data_dir), Path(output)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    test_ids = sorted(set(load_train_protein_ids(data_dir / "Test" / "testsuperset.fasta")))  # same FASTA header rule
    if predictor is None:
        labels = build_label_sets(load_annotations(data_dir / "Train" / "train_terms.tsv"), graph)
        predictor = FrequencyPriorPredictor(labels, cfg.seed, cfg.prior_top_terms)
    post_cfg = PostprocessConfig(max_terms=cfg.max_terms, ancestor_policy=cfg.ancestor_policy)

    tmp = output.with_name(output.name + ".tmp")
    rows = proteins_written = 0
    with open(tmp, "w", encoding="ascii", newline="\n") as fh:
        for lo in range(0, len(test_ids), cfg.shard_proteins):
            shard = test_ids[lo:lo + cfg.shard_proteins]
            raw = predictor.predict(shard)
            raw = raw[raw["protein"].isin(set(shard))]
            if raw.empty:
                continue
            done = _round_and_drop_zero(postprocess(raw, graph, post_cfg))
            if done.empty:
                continue
            lines = done["protein"] + "\t" + done["term"] + "\t" + _format(done["confidence"].to_numpy())
            fh.write("\n".join(lines.tolist()) + "\n")
            rows += len(done)
            proteins_written += done["protein"].nunique()
    os.replace(tmp, output)
    return {"proteins": proteins_written, "rows": rows}
