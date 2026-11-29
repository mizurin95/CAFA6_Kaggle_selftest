"""Self-hit experiment on the PK-like validation (ticket 19; ADR 0002).

Question: should Homology transfer keep the hit of a protein with ITSELF when the protein already has
Annotations (the 82,404 Train proteins that are also in the Test superset)?  ADR 0002 drops it.  Here
both configurations are scored on the PK-like holdout, under both Known-annotation treatments:

  known_removed  Known annotations (and their ancestors) are removed from truth and predictions
                 (the `evaluate` default; what a CAFA-evaluator that removes Known annotations does);
  known_kept     Known annotations stay in truth and predictions (`remove_known=False`).

APPROXIMATE PK-like validation (ticket 11), NOT the official PK score.  Only PK per-Aspect numbers and
their mean (`pk_mean`) are reported; Final score needs all three Knowledge groups and is not computed.

Setup per Cluster-split fold k (PK-like proteins of fold k are the queries):
* "no_self_hit": DIAMOND database = proteins of the other folds, Label sets of those proteins;
* "self_hit":    the same hits PLUS the hit of the query with itself (a real DIAMOND search of the
  holdout proteins against a database of themselves, kept where query == subject).  The Label set of a
  self hit is built from the protein's KNOWN annotations only (`known_label_sets`), so a hidden
  Annotation cannot reach the predictor through the Homology source.  Hits against other proteins of
  fold k are never used (the Cluster split keeps homologs together, ADR 0001).
Both configurations share the same other-fold hits, so the difference is exactly the self hit.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph, build_label_sets, load_annotations, read_fasta_dict
from cafa6.experiments import ExperimentConfig, append_record
from cafa6.experiments.baseline import current_git_commit, load_folds, predict_fold
from cafa6.homology import AGGREGATIONS, DiamondSearcher, HomologyPredictor
from cafa6.metric import AVERAGINGS, evaluate, load_ia

from .holdout import Holdout, LeakageError, assert_no_leak, make_pk_holdout

VALIDATION_KIND = (
    "approximate PK-like simulation by holding out Annotations of Train proteins (Cluster split, DIAMOND "
    "database = other folds, self hit built from Known annotations only); NOT the official PK score and "
    "not an official score")
TREATMENTS = {"known_removed": True, "known_kept": False}
CONFIGS = ("no_self_hit", "self_hit")
_HIT_COLUMNS = ["query", "subject", "pident", "bitscore"]


@dataclass(frozen=True)
class SelfHitConfig:
    mode: str = "random"
    fraction: float = 0.3
    holdout_seed: int = 0
    aggregations: tuple = ("bitscore_vote", "max_identity")
    max_terms: int = 1500
    ancestor_policy: str = "keep_ancestors"
    significant_figures: int = 3
    shard_proteins: int = 2000
    sensitivity: str = "--sensitive"
    evalue: float = 1e-3
    max_targets: int = 50
    threads: int = 4
    max_pk_proteins_per_fold: int | None = None  # deterministic subsample (sorted ids, seeded); None = all

    def experiment_config(self) -> ExperimentConfig:
        return ExperimentConfig(max_terms=self.max_terms, ancestor_policy=self.ancestor_policy,
                                significant_figures=self.significant_figures,
                                shard_proteins=self.shard_proteins)


def known_label_sets(known: pd.DataFrame, graph: GoGraph) -> dict[str, frozenset]:
    """Label sets (Label propagation) built from the Known annotations of the holdout proteins ONLY."""
    return build_label_sets(known, graph)


def search_other_hits(sequences, train_labels, queries, workdir, **diamond_kwargs) -> pd.DataFrame:
    """DIAMOND hits of `queries` against a database of the `train_labels` proteins (other folds)."""
    return DiamondSearcher(sequences, list(train_labels), Path(workdir) / "others", **diamond_kwargs).search(queries)


def search_self_hits(sequences, queries, workdir, **diamond_kwargs) -> pd.DataFrame:
    """Real DIAMOND self hits: `queries` against a database of themselves, rows with query == subject only
    (hits against fold-mates are discarded)."""
    mates = DiamondSearcher(sequences, list(queries), Path(workdir) / "self", **diamond_kwargs).search(queries)
    return mates[mates["query"] == mates["subject"]]


def homology_predictors(sequences, train_labels, holdout: Holdout, graph: GoGraph, aggregation="bitscore_vote",
                        workdir=None, other_hits=None, self_hits=None, **diamond_kwargs):
    """(without_self, with_self) HomologyPredictors for the holdout proteins.

    `with_self` labels the self hit with the Known-only Label set; everything else is shared."""
    clash = set(holdout.proteins) & set(train_labels)
    if clash:
        raise LeakageError(f"{len(clash)} holdout proteins are in the Homology database labels, "
                           f"e.g. {sorted(clash)[:3]}")
    if other_hits is None:
        other_hits = search_other_hits(sequences, train_labels, holdout.proteins, workdir, **diamond_kwargs)
    if self_hits is None:
        self_hits = search_self_hits(sequences, holdout.proteins, workdir, **diamond_kwargs)
    queries = set(holdout.proteins)
    other = other_hits[other_hits["query"].isin(queries) & other_hits["subject"].isin(set(train_labels))]
    own = self_hits[(self_hits["query"] == self_hits["subject"]) & self_hits["query"].isin(queries)]
    known_ls = known_label_sets(holdout.known, graph)
    without = HomologyPredictor(sequences, train_labels, hits=other[_HIT_COLUMNS], aggregation=aggregation)
    both = pd.concat([other[_HIT_COLUMNS], own[_HIT_COLUMNS]], ignore_index=True)
    with_self = HomologyPredictor(sequences, {**train_labels, **known_ls}, hits=both, aggregation=aggregation)
    return without, with_self


def _subsample(proteins: list, limit, seed):
    if limit is None or len(proteins) <= limit:
        return proteins
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(proteins, size=limit, replace=False).tolist())


def _summarise(per_fold: list[dict]) -> dict:
    out = {}
    for cfg in CONFIGS:
        fmax, std, n = {}, {}, {}
        for a in ASPECTS:
            v = np.array([f[cfg][a] for f in per_fold], dtype=float)
            fmax[a] = float(np.nanmean(v)) if not np.isnan(v).all() else float("nan")
            std[a] = float(np.nanstd(v, ddof=1)) if (~np.isnan(v)).sum() > 1 else float("nan")
            n[a] = int(sum(f["n_proteins"][a] for f in per_fold))
        out[cfg] = {"fmax": fmax, "fmax_std_over_folds": std, "n_proteins_total": n,
                    "pk_mean": float(np.nanmean(list(fmax.values()))) if not np.isnan(list(fmax.values())).all()
                    else float("nan")}
    diff = {a: np.array([f["self_hit"][a] - f["no_self_hit"][a] for f in per_fold], dtype=float) for a in ASPECTS}
    out["paired_diff"] = {
        "definition": "self_hit minus no_self_hit, per fold, then summarised over folds",
        "mean": {a: float(np.nanmean(d)) for a, d in diff.items()},
        "min_over_folds": {a: float(np.nanmin(d)) for a, d in diff.items()},
        "max_over_folds": {a: float(np.nanmax(d)) for a, d in diff.items()},
        "pk_mean_diff": float(out["self_hit"]["pk_mean"] - out["no_self_hit"]["pk_mean"])}
    out["per_fold"] = per_fold
    return out


def run_self_hit_validation(annotations, label_sets, folds, sequences, graph, ia, config: SelfHitConfig | None = None,
                            workdir=".", other_hits_dir=None) -> dict:
    """Record (without git commit / label) comparing Homology transfer with and without self hits.

    `other_hits_dir`: reuse `hits_fold{k}.tsv.gz` of ticket 08 (same database = other folds) instead of
    running DIAMOND for the other-fold hits again."""
    cfg = config or SelfHitConfig()
    ecfg = cfg.experiment_config()
    t0 = time.time()
    fold_ids = sorted(set(folds.values()))
    diamond_kwargs = dict(threads=cfg.threads, sensitivity=cfg.sensitivity, evalue=cfg.evalue,
                          max_targets=cfg.max_targets)
    per = {t: {a: {m: [] for m in AVERAGINGS} for a in cfg.aggregations} for t in TREATMENTS}
    coverage = []
    for k in fold_ids:
        val = sorted(p for p in label_sets if folds.get(p) == k)
        train_labels = {p: l for p, l in label_sets.items() if folds.get(p) is not None and folds[p] != k}
        pk = make_pk_holdout(annotations, val, graph, ia, cfg.mode, cfg.fraction, cfg.holdout_seed + k)
        if cfg.max_pk_proteins_per_fold is not None:
            keep = set(_subsample(pk.proteins, cfg.max_pk_proteins_per_fold, cfg.holdout_seed + k))
            pk = Holdout(pk.known[pk.known["protein"].isin(keep)], pk.hidden[pk.hidden["protein"].isin(keep)])
        assert_no_leak(train_labels, pk)
        if not len(pk.proteins):
            continue
        cached = Path(other_hits_dir) / f"hits_fold{k}.tsv.gz" if other_hits_dir else None
        if cached is not None and cached.exists():
            o = pd.read_csv(cached, sep="\t")
            o = o[o["query"].isin(set(pk.proteins))]
        else:
            o = search_other_hits(sequences, train_labels, pk.proteins, Path(workdir) / f"fold{k}", **diamond_kwargs)
        s = search_self_hits(sequences, pk.proteins, Path(workdir) / f"fold{k}", **diamond_kwargs)
        coverage.append({"fold": int(k), "pk_proteins": len(pk.proteins),
                         "with_other_hit": int(o["query"].nunique()), "with_self_hit": int(s["query"].nunique())})
        truth = pk.truth()
        for agg in cfg.aggregations:
            without, with_self = homology_predictors(sequences, train_labels, pk, graph, agg, other_hits=o, self_hits=s)
            frames = {"no_self_hit": predict_fold(without, pk.proteins, graph, ecfg)[0],
                      "self_hit": predict_fold(with_self, pk.proteins, graph, ecfg)[0]}
            for treatment, remove in TREATMENTS.items():
                for m in AVERAGINGS:
                    rec = {c: {} for c in CONFIGS}
                    rec["n_proteins"] = {}
                    for c in CONFIGS:
                        res = evaluate(frames[c], truth, pk.known, ia, graph, averaging=m, remove_known=remove)
                        for a in ASPECTS:
                            rec[c][a] = res.groups[("PK", a)].fmax
                            rec["n_proteins"][a] = res.groups[("PK", a)].n_proteins
                    rec["fold"] = int(k)
                    per[treatment][agg][m].append(rec)
            del frames
    results = {t: {a: {m: _summarise(per[t][a][m]) for m in AVERAGINGS if per[t][a][m]}
                   for a in cfg.aggregations} for t in TREATMENTS}
    return {
        "kind": "pk-self-hit", "config": asdict(cfg), "seed": 0,
        "fold_scheme": {"n_folds": len(fold_ids), "kind": "cluster split (MMseqs2); DIAMOND database = other folds; "
                        "self hit labelled with Known annotations only"},
        "n_folds": len(fold_ids), "metric_averaging": list(AVERAGINGS), "validation_kind": VALIDATION_KIND,
        "treatments": {"known_removed": "Known annotations removed from truth and predictions",
                       "known_kept": "Known annotations kept in truth and predictions (remove_known=False)"},
        "holdout": {"mode": cfg.mode, "fraction": cfg.fraction},
        "coverage": coverage, "results": results, "runtime_seconds": time.time() - t0,
    }


def run_experiment(data_dir, folds_path, log_path, config: SelfHitConfig | None = None, workdir="/tmp/diamond_selfhit",
                   other_hits_dir=None, git_commit=None, label="") -> dict:
    data_dir = Path(data_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    seqs = read_fasta_dict(data_dir / "Train" / "train_sequences.fasta")
    rec = run_self_hit_validation(ann, labels, load_folds(folds_path), seqs, graph, load_ia(data_dir / "IA.tsv"),
                                  config, workdir, other_hits_dir)
    rec["git_commit"] = git_commit or current_git_commit()
    rec["label"] = label
    rec["folds_file"] = str(folds_path)
    rec["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    append_record(log_path, rec)
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Self-hit experiment on the PK-like validation (ticket 19).")
    ap.add_argument("--data-dir", type=Path, default=Path("Data"))
    ap.add_argument("--folds", type=Path, default=Path("artifacts/split/folds.tsv"))
    ap.add_argument("--log", type=Path, default=Path("artifacts/experiments/runs.jsonl"))
    ap.add_argument("--mode", default="random", choices=("random", "specific"))
    ap.add_argument("--fraction", type=float, default=0.3)
    ap.add_argument("--aggregations", nargs="*", default=["bitscore_vote", "max_identity"], choices=sorted(AGGREGATIONS))
    ap.add_argument("--other-hits-dir", type=Path, default=Path("artifacts/homology"),
                    help="ticket 08 hits_fold{k}.tsv.gz to reuse for the other-fold hits; 'none' to re-run DIAMOND")
    ap.add_argument("--workdir", type=Path, default=Path("/tmp/diamond_selfhit"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--max-pk-proteins-per-fold", type=int, default=None)
    ap.add_argument("--git-commit", default=None)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    cfg = SelfHitConfig(mode=args.mode, fraction=args.fraction, aggregations=tuple(args.aggregations),
                        threads=args.threads, max_pk_proteins_per_fold=args.max_pk_proteins_per_fold)
    hits_dir = None if str(args.other_hits_dir) == "none" else args.other_hits_dir
    rec = run_experiment(args.data_dir, args.folds, args.log, cfg, args.workdir, hits_dir, args.git_commit, args.label)
    print(json.dumps({"runtime_seconds": rec["runtime_seconds"], "coverage": rec["coverage"]}))
    for t, by_agg in rec["results"].items():
        for agg, by_m in by_agg.items():
            for m, r in by_m.items():
                print(t, agg, m, {c: {a: round(v, 4) for a, v in r[c]["fmax"].items()} for c in CONFIGS},
                      "diff", {a: round(v, 4) for a, v in r["paired_diff"]["mean"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
