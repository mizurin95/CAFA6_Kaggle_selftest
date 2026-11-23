"""Baseline end-to-end: frequency prior -> Prediction propagation + term cap -> metric, per fold.

VALIDATION KIND: a single time snapshot of Annotations has no known Annotations, so every
validation protein is in the NK Knowledge group (known = empty).  The numbers are an internal
NK-style validation score on the Cluster split, NOT the official CAFA 6 score; LK / PK need
Annotations at two points in time (ticket 11).  "NK mean" is the mean of the three Aspects'
Weighted F-max in NK, not the official Final score.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from cafa6.data import GoGraph, build_label_sets, load_annotations
from cafa6.metric import evaluate, load_ia
from cafa6.postprocess import PostprocessConfig, postprocess
from cafa6.submission import FrequencyPriorPredictor

VALIDATION_KIND = "internal NK-style validation on Cluster split (known annotations empty); not the official score"
AVERAGINGS = ("macro", "micro")
ASPECTS = ("MF", "BP", "CC")
_NO_CAP = 10**9


@dataclass(frozen=True)
class ExperimentConfig:
    """seed: tie-breaking of the prior; prior_top_terms: terms the prior predicts per protein
    (raise above max_terms so the cap binds); round_decimals: Confidence rounding as in the
    submission file (rows rounding to 0 are dropped after the cap); shard_proteins: memory bound."""

    seed: int = 0
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    prior_top_terms: int = 1000
    round_decimals: int = 3
    shard_proteins: int = 2000


def _default_factory(train_labels, seed, top_terms):
    return FrequencyPriorPredictor(train_labels, seed, top_terms)


def _predict_fold(predictor, proteins, graph, cfg: ExperimentConfig):
    """Postprocessed predictions for `proteins` (score column) and the number of terms the cap removed."""
    pp = PostprocessConfig(max_terms=cfg.max_terms, ancestor_policy=cfg.ancestor_policy)
    no_cap = PostprocessConfig(max_terms=_NO_CAP)
    parts, dropped = [], 0
    for lo in range(0, len(proteins), cfg.shard_proteins):
        raw = predictor.predict(proteins[lo:lo + cfg.shard_proteins])
        propagated = postprocess(raw, graph, no_cap)
        capped = postprocess(propagated, graph, pp)
        dropped += len(propagated) - len(capped)
        conf = np.round(capped["confidence"].to_numpy(np.float64), cfg.round_decimals)
        capped = capped.assign(confidence=conf)[conf > 0]
        parts.append(capped.rename(columns={"confidence": "score"}))
    return pd.concat(parts, ignore_index=True), dropped


def run_cross_validation(annotations: pd.DataFrame, label_sets: dict, folds: dict, graph: GoGraph,
                         ia: dict, config: ExperimentConfig | None = None,
                         predictor_factory: Callable = _default_factory) -> dict:
    """Leave-one-fold-out loop; returns a record (without git commit)."""
    cfg = config or ExperimentConfig()
    t0 = time.time()
    fold_ids = sorted(set(folds.values()))
    per_fold = {a: [] for a in AVERAGINGS}
    dropped_per_fold = []
    empty_known = pd.DataFrame({"protein": [], "term": []})
    for k in fold_ids:
        val = sorted(p for p in label_sets if folds.get(p) == k)
        train = {p: l for p, l in label_sets.items() if folds.get(p) is not None and folds[p] != k}
        predictor = predictor_factory(train, cfg.seed, cfg.prior_top_terms)
        preds, dropped = _predict_fold(predictor, val, graph, cfg)
        dropped_per_fold.append(int(dropped))
        truth = annotations[annotations["protein"].isin(set(val))]
        for avg in AVERAGINGS:
            res = evaluate(preds, truth, empty_known, ia, graph, averaging=avg)
            per_fold[avg].append({
                "fold": int(k), "n_proteins": len(val),
                "fmax": {a: res.groups[("NK", a)].fmax for a in ASPECTS},
                "nk_mean": res.knowledge["NK"],
            })
        del preds
    results = {}
    for avg in AVERAGINGS:
        folds_res = per_fold[avg]
        fmax, std = {}, {}
        for a in ASPECTS:
            v = np.array([f["fmax"][a] for f in folds_res], dtype=float)
            fmax[a] = float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")
            std[a] = float(np.nanstd(v, ddof=1)) if (~np.isnan(v)).sum() > 1 else float("nan")
        nk = [f["nk_mean"] for f in folds_res]
        results[avg] = {"fmax": fmax, "fmax_std_over_folds": std,
                        "nk_mean": float(np.nanmean(nk)) if not np.isnan(nk).all() else float("nan"),
                        "per_fold": folds_res}
    return {
        "config": asdict(cfg), "seed": cfg.seed,
        "fold_scheme": {"n_folds": len(fold_ids), "kind": "cluster split (MMseqs2), leave-one-fold-out"},
        "n_folds": len(fold_ids),
        "metric_averaging": list(AVERAGINGS),
        "validation_kind": VALIDATION_KIND,
        "results": results,
        "terms_dropped_by_cap": int(sum(dropped_per_fold)),
        "terms_dropped_by_cap_per_fold": dropped_per_fold,
        "runtime_seconds": time.time() - t0,
    }


def append_record(path, record: dict) -> None:
    """Append one JSON line; the file is never rewritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_folds(path) -> dict[str, int]:
    """folds.tsv (protein like sp|ACC|NAME, fold) -> {accession: fold}."""
    df = pd.read_csv(path, sep="\t", dtype={"protein": str, "fold": int})
    acc = df["protein"].map(lambda h: h.split("|")[1] if h.count("|") >= 2 else h)
    return dict(zip(acc, df["fold"]))


def run_experiment(data_dir, folds_path, log_path, config: ExperimentConfig | None = None,
                   git_commit: str | None = None, label: str = "") -> dict:
    """Load real data, run the cross-validation, append the record to `log_path`."""
    cfg = config or ExperimentConfig()
    data_dir = Path(data_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    folds = load_folds(folds_path)
    ia = load_ia(data_dir / "IA.tsv")
    rec = run_cross_validation(ann, labels, folds, graph, ia, cfg)
    rec["git_commit"] = git_commit or _git_commit()
    rec["label"] = label
    rec["folds_file"] = str(folds_path)
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    append_record(log_path, rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Baseline end-to-end run on the Cluster split.")
    ap.add_argument("--data-dir", type=Path, default=Path("Data"))
    ap.add_argument("--folds", type=Path, default=Path("artifacts/split/folds.tsv"))
    ap.add_argument("--log", type=Path, default=Path("artifacts/experiments/runs.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ancestor-policy", default="keep_ancestors")
    ap.add_argument("--prior-top-terms", type=int, default=1000)
    ap.add_argument("--max-terms", type=int, default=1500)
    ap.add_argument("--git-commit", default=None, help="needed inside Docker (no .git mounted)")
    ap.add_argument("--label", default="")
    a = ap.parse_args(argv)
    cfg = ExperimentConfig(seed=a.seed, max_terms=a.max_terms, ancestor_policy=a.ancestor_policy,
                           prior_top_terms=a.prior_top_terms)
    rec = run_experiment(a.data_dir, a.folds, a.log, cfg, a.git_commit, a.label)
    print(json.dumps({k: rec[k] for k in ("config", "terms_dropped_by_cap", "runtime_seconds")}))
    for avg, r in rec["results"].items():
        print(avg, {k: round(v, 4) for k, v in r["fmax"].items()}, "nk_mean", round(r["nk_mean"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
