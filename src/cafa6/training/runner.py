"""Cross-validated embedding-MLP experiments with Target vocabulary selection.

VALIDATION KIND: internal NK-style validation on the Cluster split (known Annotations empty); it is
NOT the official CAFA 6 score (see docs/experiments/07-baseline.md).  Train on the folds other than
the validation fold; the validation fold never influences fitting, standardisation, vocabulary
selection or the epoch count.  Method `validation_fmax` selects terms on a *selector fold* that is
neither the scored fold nor part of the reference model's training data.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cafa6.data import ASPECTS, GoGraph
from cafa6.metric import AVERAGINGS
from cafa6.experiments import append_record

from . import vocab as V
from .mlp import MlpConfig, config_dict, fit, label_matrix, predict_probs
from .monitor import TrainLog, clean
from .scoring import score_aspect

VALIDATION_KIND = "internal NK-style validation on Cluster split (known annotations empty); not the official score"
REFERENCE_K = {"MF": 6000, "BP": 8000, "CC": 3000}  # candidate pool of the validation_fmax method


@dataclass
class Dataset:
    ids: list[str]
    x: np.ndarray                      # (n, dim) float16 embeddings in `ids` order
    labels: dict                       # protein -> frozenset of terms (Label set)
    annotations: pd.DataFrame          # protein, term, aspect
    fold: np.ndarray                   # (n,) fold id per protein
    graph: GoGraph
    ia: dict
    aspect_terms: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.aspect_terms:
            self.aspect_terms = {aspect: frozenset(t for t in self.graph.terms if self.graph.aspect(t) == aspect)
                                 for aspect in ASPECTS}


def split_for_fold(fold: np.ndarray, val_fold: int, exclude_folds=()) -> tuple[np.ndarray, np.ndarray]:
    """(train_idx, val_idx): train = every fold except `val_fold` and `exclude_folds`."""
    excl = {val_fold, *exclude_folds}
    train_idx = np.flatnonzero(~np.isin(fold, list(excl)))
    val = np.flatnonzero(fold == val_fold)
    assert not set(train_idx) & set(val)
    return train_idx, val


def fixed_subset(val_idx: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Fixed validation subset used for the per-epoch curve: same size and seed -> same proteins."""
    if size >= len(val_idx):
        return np.sort(val_idx)
    return np.sort(np.random.default_rng(seed).choice(val_idx, size=size, replace=False))


@dataclass(frozen=True)
class RunConfig:
    method: str = "frequency"
    k: int | dict = 1000               # K for every Aspect, or {aspect: K}
    folds: tuple = (0,)
    aspects: tuple = ASPECTS
    selector_offset: int = 1           # selector fold of fold f is (f + offset) % n_folds
    subset_size: int = 2000
    subset_seed: int = 0
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    mlp: MlpConfig = field(default_factory=MlpConfig)
    device: str = "cuda"

    def k_of(self, aspect: str) -> int:
        return int(self.k[aspect]) if isinstance(self.k, dict) else int(self.k)

    @property
    def seed(self) -> int:
        return self.mlp.seed


def _aspect_truth(ds: Dataset, aspect: str) -> pd.DataFrame:
    return ds.annotations[ds.annotations["aspect"] == aspect][["protein", "term"]]


def _train_mlp(ds, aspect, vocab_terms, train_idx, val_idx, cfg: RunConfig, log, truth, sub_idx):
    ids = ds.ids
    tr_ids = [ids[i] for i in train_idx]
    va_ids = [ids[i] for i in val_idx]
    ytr = label_matrix(ds.labels, tr_ids, vocab_terms)
    yva = label_matrix(ds.labels, va_ids, vocab_terms)
    pos = {int(i): r for r, i in enumerate(val_idx)}
    sub_rows = np.array([pos[int(i)] for i in sub_idx])
    sub_ids = [ids[i] for i in sub_idx]

    def subset_eval(model, xv):
        probs = predict_probs(model, xv[torch.from_numpy(sub_rows).to(xv.device)])
        return score_aspect(probs, sub_ids, vocab_terms, truth, ds.graph, ds.ia, aspect=aspect,
                            max_terms=cfg.max_terms, ancestor_policy=cfg.ancestor_policy)

    return fit(ds.x[train_idx], ytr, ds.x[val_idx], yva, cfg.mlp, device=cfg.device, log=log,
               aspect=aspect, subset_eval=subset_eval if log is not None else None), va_ids


def select_vocabulary(ds: Dataset, aspect: str, cfg: RunConfig, fold: int, train_idx: np.ndarray,
                      cache: dict) -> tuple[list[str], dict]:
    """Target vocabulary of one Aspect for the model that is scored on `fold` (trained on train_idx)."""
    terms = ds.aspect_terms[aspect]
    tr_labels = {ds.ids[i]: ds.labels[ds.ids[i]] for i in train_idx}
    counts = V.term_counts(tr_labels, terms)
    info = {"n_candidate_terms": len(counts)}
    if cfg.method == "frequency":
        vocab = V.select_by_frequency(counts, cfg.k_of(aspect))
    elif cfg.method == "ia_coverage":
        vocab = V.select_by_ia_coverage(counts, ds.ia, cfg.k_of(aspect))
    elif cfg.method == "validation_fmax":
        n_folds = int(ds.fold.max()) + 1
        sel = (fold + cfg.selector_offset) % n_folds
        key = (aspect, fold, sel, cfg.mlp.seed)
        if key not in cache:
            tr2, sel_idx = split_for_fold(ds.fold, sel, exclude_folds=(fold,))
            counts2 = V.term_counts({ds.ids[i]: ds.labels[ds.ids[i]] for i in tr2}, terms)
            pool = V.select_by_frequency(counts2, REFERENCE_K[aspect])
            truth = _aspect_truth(ds, aspect)
            sub = fixed_subset(sel_idx, cfg.subset_size, cfg.subset_seed)
            (model, mu, sd, _), _ = _train_mlp(ds, aspect, pool, tr2, sel_idx, cfg, None, truth, sub)
            xs = ((torch.from_numpy(ds.x[sel_idx].astype(np.float32)) - mu) / sd).to(cfg.device)
            probs = predict_probs(model, xs)
            ytrue = label_matrix(ds.labels, [ds.ids[i] for i in sel_idx], pool)
            cache[key] = V.validation_gain(pool, probs, ytrue, ds.ia)
            del model, xs
            torch.cuda.empty_cache()
        vocab = V.select_by_validation(cache[key], cfg.k_of(aspect))
        info["selector_fold"] = int(sel)
        info["reference_pool"] = REFERENCE_K[aspect]
    else:
        raise ValueError(f"method must be one of {V.METHODS}, got {cfg.method!r}")
    info["k"] = len(vocab)
    info["ia_mass_coverage"] = V.ia_mass_coverage(vocab, counts, ds.ia)
    return vocab, info


def run_cross_validation(ds: Dataset, cfg: RunConfig, run_id: str, log_root, label: str = "",
                         sel_cache: dict | None = None) -> dict:
    """Train one MLP per Aspect for every fold in cfg.folds; score the validation fold; return the record."""
    t0 = time.time()
    sel_cache = {} if sel_cache is None else sel_cache
    per_fold = {avg: [] for avg in AVERAGINGS}
    curves, vocab_info = {}, {}
    with TrainLog(Path(log_root) / run_id, run_id) as log:
        log.write("start", None, config={"method": cfg.method, "k": cfg.k, "folds": list(cfg.folds),
                                          "aspects": list(cfg.aspects), **config_dict(cfg.mlp)},
                  val_subset={"size": cfg.subset_size, "seed": cfg.subset_seed})
        for fold in cfg.folds:
            train_idx, val_idx = split_for_fold(ds.fold, fold)
            sub_idx = fixed_subset(val_idx, cfg.subset_size, cfg.subset_seed)
            fold_res = {avg: {} for avg in AVERAGINGS}
            for aspect in cfg.aspects:
                truth = _aspect_truth(ds, aspect)
                vocab_terms, info = select_vocabulary(ds, aspect, cfg, fold, train_idx, sel_cache)
                log.write("fold", aspect, fold=int(fold), val_fold=int(fold),
                          train_folds=sorted(set(map(int, ds.fold[train_idx]))), n_train=len(train_idx),
                          n_val=len(val_idx), vocab=info)
                (model, mu, sd, hist), va_ids = _train_mlp(ds, aspect, vocab_terms, train_idx, val_idx, cfg,
                                                           log, truth, sub_idx)
                xv = ((torch.from_numpy(ds.x[val_idx].astype(np.float32)) - mu) / sd).to(cfg.device)
                probs = predict_probs(model, xv)
                sc = score_aspect(probs, va_ids, vocab_terms, truth, ds.graph, ds.ia, aspect=aspect,
                                  max_terms=cfg.max_terms, ancestor_policy=cfg.ancestor_policy)
                for avg in AVERAGINGS:
                    fold_res[avg][aspect] = sc[avg]
                curves.setdefault(aspect, {})[int(fold)] = hist
                vocab_info.setdefault(aspect, {})[int(fold)] = info
                log.write("fold_end", aspect, fold=int(fold), full_fmax=sc)
                del model, xv, probs
                torch.cuda.empty_cache()
            for avg in AVERAGINGS:
                per_fold[avg].append({"fold": int(fold), "n_proteins": len(val_idx), "fmax": fold_res[avg]})
        results = {}
        for avg in AVERAGINGS:
            fm, sd_ = {}, {}
            for aspect in cfg.aspects:
                v = np.array([f["fmax"][aspect] for f in per_fold[avg]], dtype=float)
                fm[aspect] = float(v.mean())
                sd_[aspect] = float(v.std(ddof=1)) if len(v) > 1 else float("nan")
            results[avg] = {"fmax": fm, "fmax_std_over_folds": sd_,
                            "nk_mean": float(np.mean(list(fm.values()))), "per_fold": per_fold[avg]}
        runtime = time.time() - t0
        log.write("end", None, results={avg: results[avg]["fmax"] for avg in AVERAGINGS}, runtime_seconds=runtime)
    return {
        "kind": "embedding-mlp", "run_id": run_id, "label": label, "seed": cfg.seed,
        "config": {"method": cfg.method, "k": cfg.k, "folds": list(cfg.folds), "aspects": list(cfg.aspects),
                   "selector_offset": cfg.selector_offset, "max_terms": cfg.max_terms,
                   "ancestor_policy": cfg.ancestor_policy, "mlp": config_dict(cfg.mlp),
                   "embedding": "facebook/esm2_t33_650M_UR50D mean-pooled, sliding_window 1022/256"},
        "fold_scheme": {"n_folds": int(ds.fold.max()) + 1, "kind": "cluster split (MMseqs2), train on other folds"},
        "val_subset": {"size": cfg.subset_size, "seed": cfg.subset_seed},
        "metric_averaging": list(AVERAGINGS), "validation_kind": VALIDATION_KIND,
        "results": results, "vocab": vocab_info, "curves": curves,
        "runtime_seconds": runtime, "log_path": str(Path(log_root) / run_id / "train_log.jsonl"),
    }


def finish(record: dict, log_path, git_commit: str) -> None:
    record = clean(record)
    record["git_commit"] = git_commit
    record["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    append_record(log_path, record)
