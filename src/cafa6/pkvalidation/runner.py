"""Run the approximate PK / LK validation on the Cluster split (ticket 11).

VALIDATION KIND: an approximate SIMULATION built by hiding Annotations of Train set proteins.  It
is NOT the official PK score of CAFA 6 (that needs Annotations that appear after the deadline).
Per fold k: the predictor is trained on the Label sets of the other four folds only; the holdout
is built from fold k proteins only; `assert_no_leak` runs before any prediction.  The baseline
frequency prior does not look at the protein, so it never sees `known` either; a protein-specific
predictor must take its input from `Holdout.known` and nothing else.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph, build_label_sets, load_annotations
from cafa6.experiments import ExperimentConfig, append_record
from cafa6.experiments.baseline import default_factory, predict_fold, load_folds
from cafa6.metric import AVERAGINGS, GROUPS, evaluate, load_ia

from .holdout import assert_no_leak, make_lk_holdout, make_pk_holdout

VALIDATION_KIND = (
    "approximate simulation by holding out Annotations of Train proteins (PK-like / LK-like) "
    "plus NK-style on the Cluster split; NOT the official PK score and not an official score"
)


@dataclass(frozen=True)
class PKValidationConfig:
    """mode/fraction: PK holdout design (see holdout.py); include_nk: also score the NK group
    (independent of the holdout); the rest as in ExperimentConfig."""

    mode: str = "random"
    fraction: float = 0.3
    holdout_seed: int = 0
    include_nk: bool = True
    seed: int = 0
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    prior_top_terms: int = 1000
    significant_figures: int = 3
    shard_proteins: int = 2000

    def experiment_config(self) -> ExperimentConfig:
        return ExperimentConfig(seed=self.seed, max_terms=self.max_terms,
                                ancestor_policy=self.ancestor_policy,
                                prior_top_terms=self.prior_top_terms,
                                significant_figures=self.significant_figures, shard_proteins=self.shard_proteins)


def _score(preds_fn, proteins, truth, known, ia, graph):
    """evaluate for both averagings; returns {avg: MetricResult}."""
    preds = preds_fn(proteins)
    out = {avg: evaluate(preds, truth, known, ia, graph, averaging=avg) for avg in AVERAGINGS}
    del preds
    return out


def run_pk_validation(annotations: pd.DataFrame, label_sets: dict, folds: dict, graph: GoGraph,
                      ia: dict, config: PKValidationConfig | None = None,
                      predictor_factory: Callable = default_factory) -> dict:
    cfg = config or PKValidationConfig()
    ecfg = cfg.experiment_config()
    t0 = time.time()
    fold_ids = sorted(set(folds.values()))
    empty = pd.DataFrame({"protein": [], "term": []})
    # per_fold[avg] -> list of {"fold", group: {aspect: {"fmax", "n_proteins"}}}
    per_fold = {avg: [] for avg in AVERAGINGS}
    for k in fold_ids:
        val = sorted(p for p in label_sets if folds.get(p) == k)
        train_labels = {p: l for p, l in label_sets.items() if folds.get(p) is not None and folds[p] != k}
        predictor = predictor_factory(train_labels, cfg.seed, cfg.prior_top_terms)

        def predict(proteins):
            return predict_fold(predictor, list(proteins), graph, ecfg)[0]

        rec = {avg: {"fold": int(k)} for avg in AVERAGINGS}

        def put(res_by_avg, group, aspect):
            for avg in AVERAGINGS:
                g = res_by_avg[avg].groups[(group, aspect)]
                rec[avg].setdefault(group, {})[aspect] = {
                    "fmax": g.fmax, "n_proteins": g.n_proteins}

        pk = make_pk_holdout(annotations, val, graph, ia, cfg.mode, cfg.fraction, cfg.holdout_seed + k)
        assert_no_leak(train_labels, pk)
        if len(pk.proteins):
            res = _score(predict, pk.proteins, pk.truth(), pk.known, ia, graph)
            for aspect in ASPECTS:
                put(res, "PK", aspect)
        for aspect in ASPECTS:
            lk = make_lk_holdout(annotations, val, aspect)
            assert_no_leak(train_labels, lk)
            if len(lk.proteins):
                res = _score(predict, lk.proteins, lk.hidden, lk.known, ia, graph)
                put(res, "LK", aspect)
        if cfg.include_nk:
            truth = annotations[annotations["protein"].isin(set(val))]
            res = _score(predict, val, truth, empty, ia, graph)
            for aspect in ASPECTS:
                put(res, "NK", aspect)
        for avg in AVERAGINGS:
            per_fold[avg].append(rec[avg])

    results = {}
    for avg in AVERAGINGS:
        results[avg] = {}
        for group in GROUPS:
            if not any(group in f for f in per_fold[avg]):
                continue
            fmax, std, n = {}, {}, {}
            for aspect in ASPECTS:
                v = np.array([f[group][aspect]["fmax"] for f in per_fold[avg] if group in f], dtype=float)
                cnt = [f[group][aspect]["n_proteins"] for f in per_fold[avg] if group in f]
                fmax[aspect] = float(np.nanmean(v)) if len(v) and not np.isnan(v).all() else float("nan")
                std[aspect] = float(np.nanstd(v, ddof=1)) if (~np.isnan(v)).sum() > 1 else float("nan")
                n[aspect] = int(sum(cnt))
            vals = [x for x in fmax.values() if not np.isnan(x)]
            results[avg][group] = {"fmax": fmax, "fmax_std_over_folds": std,
                                   "n_proteins_total": n,
                                   "mean_over_aspects": float(np.mean(vals)) if vals else float("nan")}
        results[avg]["per_fold"] = per_fold[avg]
    return {
        "config": asdict(cfg), "seed": cfg.seed,
        "fold_scheme": {"n_folds": len(fold_ids), "kind": "cluster split (MMseqs2), leave-one-fold-out"},
        "n_folds": len(fold_ids),
        "metric_averaging": list(AVERAGINGS),
        "validation_kind": VALIDATION_KIND,
        "holdout": {"mode": cfg.mode, "fraction": cfg.fraction,
                    "lk": "all Annotations of one Aspect hidden, other Aspects known"},
        "results": results,
        "runtime_seconds": time.time() - t0,
    }


def run_experiment(data_dir, folds_path, log_path, config: PKValidationConfig | None = None,
                   git_commit: str | None = None, label: str = "") -> dict:
    from cafa6.experiments.baseline import current_git_commit

    data_dir = Path(data_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    folds = load_folds(folds_path)
    ia = load_ia(data_dir / "IA.tsv")
    rec = run_pk_validation(ann, labels, folds, graph, ia, config)
    rec["git_commit"] = git_commit or current_git_commit()
    rec["label"] = label
    rec["folds_file"] = str(folds_path)
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    append_record(log_path, rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Approximate PK/LK validation (ticket 11).")
    ap.add_argument("--data-dir", type=Path, default=Path("Data"))
    ap.add_argument("--folds", type=Path, default=Path("artifacts/split/folds.tsv"))
    ap.add_argument("--log", type=Path, default=Path("artifacts/experiments/runs.jsonl"))
    ap.add_argument("--mode", default="random", choices=("random", "specific"))
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--no-nk", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    cfg = PKValidationConfig(mode=args.mode, fraction=args.fraction, include_nk=not args.no_nk, seed=args.seed)
    rec = run_experiment(args.data_dir, args.folds, args.log, cfg, args.git_commit, args.label)
    print(json.dumps({"runtime_seconds": rec["runtime_seconds"], "config": rec["config"]}))
    for avg, r in rec["results"].items():
        for g in GROUPS:
            if g in r:
                print(avg, g, {k: round(v, 4) for k, v in r[g]["fmax"].items()},
                      "n", r[g]["n_proteins_total"])
    import resource

    print("peak_rss_MB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
