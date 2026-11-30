"""Baseline end-to-end: frequency prior -> Prediction propagation + term cap -> metric, per fold.

VALIDATION KIND: a single time snapshot of Annotations has no known Annotations, so every
validation protein is in the NK Knowledge group (known = empty).  The numbers are an internal
NK-style validation score on the Cluster split, NOT the official CAFA 6 score; LK / PK need
Annotations at two points in time (ticket 11).  "NK mean" (nk_mean) is the mean of the three Aspects'
Weighted F-max in NK; it is the only aggregate reported on the Cluster split.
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

from cafa6.data import ASPECTS, GoGraph, accession, build_label_sets, load_annotations
from cafa6.metric import AVERAGINGS, evaluate, load_ia
from cafa6.postprocess import to_metric_frame
from cafa6.submission import FrequencyPriorPredictor

VALIDATION_KIND = "internal NK-style validation on Cluster split (known annotations empty); not the official score"


@dataclass(frozen=True)
class ExperimentConfig:
    """seed: tie-breaking of the prior; prior_top_terms: terms the prior predicts per protein
    (raise above max_terms so the cap binds); significant_figures: Confidence rounding as in the
    submission file (3 significant figures, no floor); shard_proteins: memory bound."""

    seed: int = 0
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    prior_top_terms: int = 1000
    significant_figures: int = 3
    shard_proteins: int = 2000


def default_factory(train_labels, seed, top_terms):
    return FrequencyPriorPredictor(train_labels, seed, top_terms)


def predict_fold(predictor, proteins, graph, cfg: ExperimentConfig):
    """Metric frame (`score` column, see `to_metric_frame`) for `proteins` and the number of terms the cap removed."""
    parts, dropped = [], 0
    for lo in range(0, len(proteins), cfg.shard_proteins):
        raw = predictor.predict(proteins[lo:lo + cfg.shard_proteins])
        frame, n_dropped = to_metric_frame(raw, graph, cfg.max_terms, cfg.ancestor_policy, cfg.significant_figures)
        parts.append(frame)
        dropped += n_dropped
    return pd.concat(parts, ignore_index=True), dropped


def run_cross_validation(annotations: pd.DataFrame, label_sets: dict, folds: dict, graph: GoGraph,
                         ia: dict, config: ExperimentConfig | None = None,
                         predictor_factory: Callable = default_factory) -> dict:
    """Leave-one-fold-out loop; returns a record (without git commit)."""
    cfg = config or ExperimentConfig()
    t0 = time.time()
    fold_ids = sorted(set(folds.values()))
    per_fold = {avg: [] for avg in AVERAGINGS}
    dropped_per_fold = []
    empty_known = pd.DataFrame({"protein": [], "term": []})
    for k in fold_ids:
        val = sorted(p for p in label_sets if folds.get(p) == k)
        train_labels = {p: l for p, l in label_sets.items() if folds.get(p) is not None and folds[p] != k}
        predictor = predictor_factory(train_labels, cfg.seed, cfg.prior_top_terms)
        preds, dropped = predict_fold(predictor, val, graph, cfg)
        dropped_per_fold.append(int(dropped))
        truth = annotations[annotations["protein"].isin(set(val))]
        for avg in AVERAGINGS:
            res = evaluate(preds, truth, empty_known, ia, graph, averaging=avg)
            per_fold[avg].append({
                "fold": int(k), "n_proteins": len(val),
                "fmax": {aspect: res.groups[("NK", aspect)].fmax for aspect in ASPECTS},
                "nk_mean": res.knowledge["NK"],
            })
        del preds
    results = {}
    for avg in AVERAGINGS:
        folds_res = per_fold[avg]
        fmax, std = {}, {}
        for aspect in ASPECTS:
            v = np.array([f["fmax"][aspect] for f in folds_res], dtype=float)
            fmax[aspect] = float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")
            std[aspect] = float(np.nanstd(v, ddof=1)) if (~np.isnan(v)).sum() > 1 else float("nan")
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


def current_git_commit() -> str:
    """HEAD's SHA, suffixed `-dirty` when tracked files have uncommitted changes (untracked files ignored)."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True).stdout.strip()
        changed = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True, check=True).stdout.strip()
        return f"{sha}-dirty" if changed else sha
    except Exception:
        return "unknown"


def load_folds(path) -> dict[str, int]:
    """folds.tsv (protein like sp|ACC|NAME, fold) -> {accession: fold}."""
    df = pd.read_csv(path, sep="\t", dtype={"protein": str, "fold": int})
    acc = df["protein"].map(accession)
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
    rec["git_commit"] = git_commit or current_git_commit()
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
    args = ap.parse_args(argv)
    cfg = ExperimentConfig(seed=args.seed, max_terms=args.max_terms, ancestor_policy=args.ancestor_policy,
                           prior_top_terms=args.prior_top_terms)
    rec = run_experiment(args.data_dir, args.folds, args.log, cfg, args.git_commit, args.label)
    print(json.dumps({k: rec[k] for k in ("config", "terms_dropped_by_cap", "runtime_seconds")}))
    for avg, r in rec["results"].items():
        print(avg, {k: round(v, 4) for k, v in r["fmax"].items()}, "nk_mean", round(r["nk_mean"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
