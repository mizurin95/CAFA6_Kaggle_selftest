"""Cluster-split validation of Homology transfer, logged to the append-only experiment log.

For validation fold k the DIAMOND database holds only proteins of the other folds; DIAMOND runs
once per fold and every aggregation function is scored on the same hits.  Predictions go through
Prediction propagation and the term cap exactly as in the baseline (`predict_fold`).

VALIDATION KIND: internal NK-style validation on the Cluster split (known Annotations empty);
not the official CAFA 6 score.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph, build_label_sets, load_annotations, read_fasta_dict
from cafa6.experiments import ExperimentConfig, append_record
from cafa6.experiments.baseline import current_git_commit, load_folds, predict_fold
from cafa6.metric import AVERAGINGS, evaluate, load_ia

from .aggregate import AGGREGATIONS
from .predictor import HomologyPredictor

VALIDATION_KIND = ("homology-transfer: internal NK-style validation on Cluster split "
                   "(known annotations empty, DIAMOND database = other folds only); not the official score")
BIN_EDGES = [30.0, 40.0, 50.0]
BIN_NAMES = ["no_hit", "<30", "30-40", "40-50", ">=50"]


@dataclass(frozen=True)
class HomologyConfig:
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    significant_figures: int = 3
    shard_proteins: int = 5000
    sensitivity: str = "--sensitive"
    evalue: float = 1e-3
    max_targets: int = 50
    threads: int = 4
    block_size: float = 1.0
    index_chunks: int = 4
    aggregations: tuple = tuple(AGGREGATIONS)

    def experiment_config(self) -> ExperimentConfig:
        return ExperimentConfig(max_terms=self.max_terms, ancestor_policy=self.ancestor_policy,
                                significant_figures=self.significant_figures, shard_proteins=self.shard_proteins)


def _bin_of(best: pd.Series, proteins) -> dict[str, list[str]]:
    out = {n: [] for n in BIN_NAMES}
    for p in proteins:
        b = best.get(p)
        if b is None or np.isnan(b):
            out["no_hit"].append(p)
        else:
            out[BIN_NAMES[1 + int(np.searchsorted(BIN_EDGES, b, side="right"))]].append(p)
    return out


def _score(preds, truth, ia, graph, averaging):
    res = evaluate(preds, truth, pd.DataFrame({"protein": [], "term": []}), ia, graph, averaging=averaging)
    return {aspect: res.groups[("NK", aspect)].fmax for aspect in ASPECTS}, res.knowledge["NK"]


def _mean(v):
    v = np.array(v, dtype=float)
    return float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")


def run_homology(annotations, label_sets, folds, sequences, graph, ia, config: HomologyConfig | None = None,
                 fold_ids=None, workdir=".", hits_dir=None, bins: bool = True) -> list[dict]:
    """One record per aggregation (without git commit / label); each covers `fold_ids`."""
    cfg = config or HomologyConfig()
    ecfg = cfg.experiment_config()
    all_folds = sorted(set(folds.values()))
    fold_ids = list(all_folds if fold_ids is None else fold_ids)
    aggs = list(cfg.aggregations)
    per = {agg: {m: [] for m in AVERAGINGS} for agg in aggs}
    per_bins = {agg: {m: [] for m in AVERAGINGS} for agg in aggs}
    diamond, coverage, best_hist = [], [], []
    t0 = time.time()
    for k in fold_ids:
        val = sorted(p for p in label_sets if folds.get(p) == k)
        train_labels = {p: l for p, l in label_sets.items() if folds.get(p) is not None and folds[p] != k}
        base = HomologyPredictor(sequences, train_labels, Path(workdir) / f"fold{k}", threads=cfg.threads,
                                 sensitivity=cfg.sensitivity, evalue=cfg.evalue, max_targets=cfg.max_targets,
                                 block_size=cfg.block_size, index_chunks=cfg.index_chunks)
        hits = base.search(val)
        s = base.searcher.stats
        diamond.append({"fold": int(k), "database_proteins": len(train_labels), "queries": len(val), **s,
                        "hit_rows": int(len(hits))})
        if hits_dir:
            Path(hits_dir).mkdir(parents=True, exist_ok=True)
            hits.to_csv(Path(hits_dir) / f"hits_fold{k}.tsv.gz", sep="\t", index=False)
        assert set(hits["subject"]) <= set(train_labels) and not set(hits["subject"]) & set(val)
        best = hits.groupby("query")["pident"].max() if len(hits) else pd.Series(dtype=float)
        coverage.append({"fold": int(k), "n_proteins": len(val), "with_hit": int(best.notna().sum()),
                         "fraction_with_hit": float(len(best) / len(val))})
        best_hist.append(best)
        truth = annotations[annotations["protein"].isin(set(val))]
        groups = _bin_of(best, val)
        for agg in aggs:
            pred = HomologyPredictor(sequences, train_labels, hits=hits, aggregation=agg)
            preds, dropped = predict_fold(pred, val, graph, ecfg)
            for m in AVERAGINGS:
                f, nk = _score(preds, truth, ia, graph, m)
                per[agg][m].append({"fold": int(k), "n_proteins": len(val), "fmax": f, "nk_mean": nk,
                                    "terms_dropped_by_cap": int(dropped)})
                if bins:
                    row = {}
                    for name, prots in groups.items():
                        if not prots:
                            continue
                        ps = set(prots)
                        bt = truth[truth["protein"].isin(ps)]
                        bp = preds[preds["protein"].isin(ps)]
                        bf, bnk = _score(bp, bt, ia, graph, m) if len(bp) else ({aspect: 0.0 for aspect in ASPECTS}, 0.0)
                        row[name] = {"n_proteins": len(prots), "fmax": bf, "nk_mean": bnk}
                    per_bins[agg][m].append({"fold": int(k), "bins": row})
            del preds
    elapsed = time.time() - t0
    records = []
    for agg in aggs:
        results = {}
        for m in AVERAGINGS:
            fr = per[agg][m]
            fmax = {aspect: _mean([f["fmax"][aspect] for f in fr]) for aspect in ASPECTS}
            std = {aspect: (float(np.nanstd([f["fmax"][aspect] for f in fr], ddof=1)) if len(fr) > 1 else float("nan"))
                   for aspect in ASPECTS}
            results[m] = {"fmax": fmax, "fmax_std_over_folds": std, "nk_mean": _mean([f["nk_mean"] for f in fr]),
                          "per_fold": fr}
        bin_summary = {}
        for m in AVERAGINGS:
            names = {n for r in per_bins[agg][m] for n in r["bins"]}
            bin_summary[m] = {n: {
                "n_proteins": int(sum(r["bins"][n]["n_proteins"] for r in per_bins[agg][m] if n in r["bins"])),
                "fmax": {aspect: _mean([r["bins"][n]["fmax"][aspect] for r in per_bins[agg][m] if n in r["bins"]])
                         for aspect in ASPECTS}} for n in names}
        records.append({
            "kind": "homology-diamond", "config": {**asdict(cfg), "aggregation": agg},
            "seed": 0, "fold_scheme": {"n_folds": len(all_folds), "folds_run": fold_ids,
                                      "kind": "cluster split (MMseqs2), DIAMOND database = other folds"},
            "n_folds": len(fold_ids), "metric_averaging": list(AVERAGINGS), "validation_kind": VALIDATION_KIND,
            "results": results, "coverage": coverage, "diamond": diamond,
            "identity_bins": bin_summary,
            "terms_dropped_by_cap": int(sum(f["terms_dropped_by_cap"] for f in per[agg]["macro"])),
            "runtime_seconds": elapsed,
        })
    return records


def run_experiment(data_dir, folds_path, log_path, config=None, fold_ids=None, workdir="/tmp/diamond",
                   hits_dir=None, git_commit=None, label="", bins=True) -> list[dict]:
    data_dir = Path(data_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    seqs = read_fasta_dict(data_dir / "Train" / "train_sequences.fasta")
    folds = load_folds(folds_path)
    ia = load_ia(data_dir / "IA.tsv")
    recs = run_homology(ann, labels, folds, seqs, graph, ia, config, fold_ids, workdir, hits_dir, bins)
    for r in recs:
        r["git_commit"] = git_commit or current_git_commit()
        r["label"] = label
        r["folds_file"] = str(folds_path)
        r["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        append_record(log_path, r)
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Homology transfer (DIAMOND) on the Cluster split.")
    ap.add_argument("--data-dir", type=Path, default=Path("Data"))
    ap.add_argument("--folds", type=Path, default=Path("artifacts/split/folds.tsv"))
    ap.add_argument("--log", type=Path, default=Path("artifacts/experiments/runs.jsonl"))
    ap.add_argument("--fold-ids", type=int, nargs="*", default=None, help="default: all folds")
    ap.add_argument("--aggregations", nargs="*", default=list(AGGREGATIONS))
    ap.add_argument("--sensitivity", default="--sensitive")
    ap.add_argument("--max-targets", type=int, default=50)
    ap.add_argument("--evalue", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/diamond"))
    ap.add_argument("--hits-dir", type=Path, default=Path("artifacts/homology"))
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-bins", action="store_true")
    args = ap.parse_args(argv)
    cfg = HomologyConfig(sensitivity=args.sensitivity, evalue=args.evalue, max_targets=args.max_targets,
                         threads=args.threads, aggregations=tuple(args.aggregations))
    recs = run_experiment(args.data_dir, args.folds, args.log, cfg, args.fold_ids, args.workdir, args.hits_dir, args.git_commit,
                          args.label, not args.no_bins)
    for r in recs:
        print(r["config"]["aggregation"], json.dumps(r["coverage"]), json.dumps(r["diamond"]))
        for m, res in r["results"].items():
            print(" ", m, {k: round(v, 4) for k, v in res["fmax"].items()}, "nk_mean", round(res["nk_mean"], 4))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
