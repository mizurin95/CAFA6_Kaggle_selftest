"""Evaluate the Ensemble on the Cluster split from cached out-of-fold predictions (ticket 13).

VALIDATION KIND: internal NK-style validation on the Cluster split (known annotations empty), plus an
APPROXIMATE PK-like / LK-like simulation (ticket 11 holdout).  Neither is the official CAFA 6 score.

Weight selection (never uses the scored fold): for scored fold k the weights of every Aspect are chosen
on the *selector fold* s = (k + 1) mod 5, using a fixed random subset of `selector_size` proteins of
fold s and its out-of-fold predictions (which come from models trained on the folds != s; fold k's
labels were among their training data, but fold k's predictions play no role in the choice).  The
chosen weights are then applied to ALL of fold k, which is scored.

Ticket 18 adds `weight_scheme="cross_fitted"`: the weights of fold k are chosen on the pooled out-of-fold
predictions of the other folds.  This reduces selection bias only; it is not independent nested validation.

PK / LK: the holdout only changes what is scored, not what the predictors see, so the same out-of-fold
predictions are scored against the Holdout (known / hidden Annotations) of ticket 11.
"""
from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd

from cafa6.data import ASPECTS, GoGraph, build_label_sets, load_annotations
from cafa6.experiments import ExperimentConfig, append_record
from cafa6.experiments.baseline import current_git_commit, predict_fold, load_folds
from cafa6.homology import HomologyPredictor
from cafa6.metric import AVERAGINGS, evaluate, load_ia
from cafa6.postprocess import confidence_to_score
from cafa6.pkvalidation import make_lk_holdout, make_pk_holdout
from cafa6.training.monitor import clean

from .blend import AspectWeights, blend
from .oof import load_oof, probs_to_frame
from .weights import cross_fitted_weights, select_weights

VALIDATION_KIND = ("ensemble: internal NK-style validation on Cluster split (weights chosen on a separate selector fold), "
                   "plus approximate PK-like / LK-like simulation by Annotation holdout; NOT the official score")
CROSS_FITTED_KIND = ("ensemble: internal NK-style validation on Cluster split (weights cross-fitted: each fold's weights chosen "
                     "on the other folds' out-of-fold predictions; reduces selection bias only, not independent nested "
                     "validation); NOT the official score")
EMPTY_KNOWN = pd.DataFrame({"protein": [], "term": []})
HOMOLOGY_AGGREGATION = "bitscore_vote"


class Data:
    def __init__(self, data_dir, folds_file, hits_dir, oof_root):
        data_dir = Path(data_dir)
        self.graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
        self.ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
        self.labels = build_label_sets(self.ann, self.graph)
        self.folds = load_folds(folds_file)
        self.ia = load_ia(data_dir / "IA.tsv")
        self.hits_dir, self.oof_root = Path(hits_dir), Path(oof_root)
        self.aspect_of = {t: self.graph.aspect(t) for t in self.graph.terms}

    def homology_frame(self, fold: int) -> pd.DataFrame:
        """Homology transfer predictions of fold `fold` (database = the other folds), cached as parquet."""
        cache = self.oof_root / "homology" / f"fold{fold}.parquet"
        if cache.exists():
            return pd.read_parquet(cache)
        hits = pd.read_csv(self.hits_dir / f"hits_fold{fold}.tsv.gz", sep="\t",
                           usecols=["query", "subject", "pident", "bitscore"])
        train_labels = {p: l for p, l in self.labels.items() if self.folds.get(p) is not None and self.folds[p] != fold}
        pred = HomologyPredictor({}, train_labels, hits=hits, aggregation=HOMOLOGY_AGGREGATION)
        val = sorted(p for p in self.labels if self.folds.get(p) == fold)
        out = pred.predict(val)
        cache.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(cache)
        return out

    def split_aspects(self, frame: pd.DataFrame) -> dict:
        asp = frame["term"].map(self.aspect_of)
        return {aspect: frame[(asp == aspect).to_numpy()] for aspect in ASPECTS}


class FoldSources:
    """All cached predictions of one fold, per source and Aspect, optionally restricted to some proteins."""

    def __init__(self, data: Data, fold: int, mlp_names, subset: set | None = None):
        self.fold = fold
        h = data.homology_frame(fold)
        if subset is not None:
            h = h[h["protein"].isin(subset)]
        self.homology = data.split_aspects(h)
        self.mlp = {}
        self.ids = None
        for name in mlp_names:
            for aspect in ASPECTS:
                ids, terms, probs = load_oof(data.oof_root / name, fold, aspect)
                self.ids = self.ids or ids
                rows = None if subset is None else np.array([i for i, p in enumerate(ids) if p in subset])
                self.mlp[(name, aspect)] = probs_to_frame(probs, ids, terms, rows=rows)
        if subset is not None:
            self.ids = sorted(subset)

    def blended(self, aspect: str, weights: AspectWeights) -> pd.DataFrame:
        frames = {n: self.mlp[(n, aspect)] for n in weights.mlp if (n, aspect) in self.mlp}
        return blend(self.homology[aspect], frames, weights)


def aspect_fmax(preds: pd.DataFrame, truth: pd.DataFrame, data: Data, aspect: str, averaging="macro") -> float:
    tr = truth[truth["aspect"] == aspect][["protein", "term"]]
    res = evaluate(confidence_to_score(preds), tr, EMPTY_KNOWN, data.ia, data.graph,
                   averaging=averaging)
    return float(res.groups[("NK", aspect)].fmax)


def selector_fold(fold: int, n_folds: int) -> int:
    """Fold on which the weights for scored fold `fold` are chosen: always a different fold."""
    sel = (fold + 1) % n_folds
    assert n_folds > 1 and sel != fold
    return sel


def select_fold_weights(data: Data, fold: int, mlp_names, n_folds: int, selector_size: int, seed: int) -> dict:
    """Per-Aspect weights for scored fold `fold`, chosen on selector fold (fold + 1) mod n_folds."""
    sel = selector_fold(fold, n_folds)
    val = sorted(p for p in data.labels if data.folds.get(p) == sel)
    rng = np.random.default_rng(seed)
    subset = set(rng.choice(val, size=min(selector_size, len(val)), replace=False).tolist())
    src = FoldSources(data, sel, mlp_names, subset)
    truth = data.ann[data.ann["protein"].isin(subset)]
    out = {}
    for aspect in ASPECTS:
        out[aspect] = select_weights(lambda w, aspect=aspect: aspect_fmax(src.blended(aspect, w), truth, data, aspect), list(mlp_names))
    return out, sel


def select_cross_fitted(data: Data, fold_ids, mlp_names, per_fold: int, seed: int) -> dict:
    """{scored fold: {Aspect: AspectWeights}}, each fold's weights chosen on the OTHER folds (ticket 18).

    A fixed random subset of `per_fold` proteins of every fold (and its out-of-fold predictions) forms the
    selector pool; the weights of scored fold k are chosen on the pool minus fold k's own subset.  Reduces
    selection bias only: the out-of-fold models behind the other folds were trained on fold k's labels, so
    this is not fully independent nested validation.
    """
    rng = np.random.default_rng(seed)
    srcs, subsets = {}, {}
    for f in sorted(fold_ids):
        val = sorted(p for p in data.labels if data.folds.get(p) == f)
        subsets[f] = set(rng.choice(val, size=min(per_fold, len(val)), replace=False).tolist())
        srcs[f] = FoldSources(data, f, mlp_names, subsets[f])
    out = {k: {} for k in fold_ids}
    for aspect in ASPECTS:
        def score_on(rest, w, aspect=aspect):
            preds = pd.concat([srcs[f].blended(aspect, w) for f in rest], ignore_index=True)
            truth = data.ann[data.ann["protein"].isin(set().union(*(subsets[f] for f in rest)))]
            return aspect_fmax(preds, truth, data, aspect)
        for k, w in cross_fitted_weights(sorted(fold_ids), list(mlp_names), score_on).items():
            out[k][aspect] = w
    return out


class FrameSource:
    """Predictor over a pre-computed frame (so `predict_fold` can post-process it in shards)."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame.sort_values("protein", kind="stable")
        self._prot = self.frame["protein"].to_numpy()

    def predict(self, proteins):
        lo = np.searchsorted(self._prot, sorted(set(proteins)), side="left")
        hi = np.searchsorted(self._prot, sorted(set(proteins)), side="right")
        idx = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]) if len(lo) else np.array([], dtype=int)
        return self.frame.iloc[idx]


def raw_ensemble(src: FoldSources, weights: dict) -> pd.DataFrame:
    return pd.concat([src.blended(aspect, weights[aspect]) for aspect in ASPECTS], ignore_index=True)


def postprocess_fold(raw: pd.DataFrame, graph, ids, max_terms=1500, policy="keep_ancestors", shard=2000):
    """Prediction propagation + cap (+ 3-significant-figure rounding) exactly as in tickets 07-12."""
    cfg = ExperimentConfig(max_terms=max_terms, ancestor_policy=policy, shard_proteins=shard)
    return predict_fold(FrameSource(raw), list(ids), graph, cfg)


def score_nk(preds, data: Data, val_ids) -> dict:
    truth = data.ann[data.ann["protein"].isin(set(val_ids))]
    out = {}
    for avg in AVERAGINGS:
        res = evaluate(preds, truth, EMPTY_KNOWN, data.ia, data.graph, averaging=avg)
        out[avg] = {aspect: float(res.groups[("NK", aspect)].fmax) for aspect in ASPECTS}
    return out


def score_holdouts(preds, data: Data, val_ids, fold: int, pk_modes, fraction, holdout_seed) -> dict:
    """{avg: {group_label: {aspect: fmax}}} for PK-like (per mode) and LK-like on fold `fold`."""
    out = {avg: {} for avg in AVERAGINGS}
    for mode in pk_modes:
        pk = make_pk_holdout(data.ann, val_ids, data.graph, data.ia, mode, fraction, holdout_seed + fold)
        p = preds[preds["protein"].isin(set(pk.proteins))]
        for avg in AVERAGINGS:
            res = evaluate(p, pk.truth(), pk.known, data.ia, data.graph, averaging=avg)
            out[avg][f"PK-{mode}"] = {aspect: (float(res.groups[("PK", aspect)].fmax), int(res.groups[("PK", aspect)].n_proteins))
                                      for aspect in ASPECTS}
    lk_res = {avg: {} for avg in AVERAGINGS}
    for aspect in ASPECTS:
        lk = make_lk_holdout(data.ann, val_ids, aspect)
        p = preds[preds["protein"].isin(set(lk.proteins))]
        for avg in AVERAGINGS:
            res = evaluate(p, lk.hidden, lk.known, data.ia, data.graph, averaging=avg)
            lk_res[avg][aspect] = (float(res.groups[("LK", aspect)].fmax), int(res.groups[("LK", aspect)].n_proteins))
    for avg in AVERAGINGS:
        out[avg]["LK"] = lk_res[avg]
    return out


def fixed_weights(name_to_w: dict) -> dict:
    return {aspect: AspectWeights(0.0, dict(name_to_w)) for aspect in ASPECTS}


def build_configs(sources: list[str], concat: str | None) -> dict:
    """config name -> (mlp source names, uses Homology, weights selected?)"""
    cfgs = {"homology": ([], True, False)}
    for s in sources:
        cfgs[f"mlp:{s}"] = ([s], False, False)
        cfgs[f"H+{s}"] = ([s], True, True)
    if len(sources) >= 2:
        cfgs["mlp:" + "+".join(sources)] = (sources, False, True)
        cfgs["H+" + "+".join(sources)] = (sources, True, True)
    if concat:
        cfgs[f"mlp:{concat}"] = ([concat], False, False)
        cfgs[f"H+{concat}"] = ([concat], True, True)
    return cfgs


def selected_configs(configs: dict) -> dict:
    """Configs whose weights are chosen (the others are identical to the reference run)."""
    return {c: v for c, v in configs.items() if v[2]}


def run(data_dir="Data", folds_file="artifacts/split/folds.tsv", hits_dir="artifacts/homology",
        oof_root="artifacts/ensemble/oof", log_path="artifacts/experiments/runs.jsonl",
        sources=("esm2", "prott5"), concat="esm2_prott5", fold_ids=(0, 1, 2, 3, 4), selector_size=3000,
        seed=0, pk_configs=None, pk_modes=("random", "specific"), pk_fraction=0.3, label="ensemble",
        git_commit=None, out_json=None, record_it=True, weight_scheme="selector", crossfit_per_fold=1000) -> dict:
    t0 = time.time()
    data = Data(data_dir, folds_file, hits_dir, oof_root)
    n_folds = len(set(data.folds.values()))
    configs = build_configs(list(sources), concat)
    if weight_scheme == "cross_fitted":
        configs = selected_configs(configs)
    all_mlps = sorted({m for ms, _, _ in configs.values() for m in ms})
    per_fold, weights_log = {}, {}
    cross_fitted_cache, fold_ids_all = {}, sorted(set(data.folds.values()))
    for k in fold_ids:
        tk = time.time()
        src = FoldSources(data, k, all_mlps)
        val_ids = src.ids
        # weights are selected once per MLP set (shared by configs that use the same sources)
        wcache = {}
        fold_rec = {}
        for cname, (mlps, use_h, selected) in configs.items():
            if cname == "homology":
                w = {aspect: AspectWeights(1.0, {}) for aspect in ASPECTS}
            elif not use_h and not selected:
                w = fixed_weights({mlps[0]: 1.0})
            elif selected:
                key = tuple(mlps)
                if key not in wcache and weight_scheme == "cross_fitted":
                    if key not in cross_fitted_cache:
                        cross_fitted_cache[key] = select_cross_fitted(data, fold_ids_all, mlps, crossfit_per_fold, seed)
                    wcache[key] = (cross_fitted_cache[key][k],)
                elif key not in wcache:
                    wcache[key] = select_fold_weights(data, k, mlps, n_folds, selector_size, seed)
                w = wcache[key][0]
                if not use_h:  # MLP mixture only: keep the split chosen on the selector fold, drop Homology
                    w = {aspect: AspectWeights(0.0, {n: v / max(sum(w_.mlp.values()), 1e-12)
                                                for n, v in w_.mlp.items()}) for aspect, w_ in w.items()}
            raw = raw_ensemble(src, w)
            preds, dropped = postprocess_fold(raw, data.graph, val_ids)
            rec = {"weights": {aspect: w[aspect].to_dict() for aspect in ASPECTS}, "terms_dropped_by_cap": int(dropped),
                   "n_raw_rows": int(len(raw)), "nk": score_nk(preds, data, val_ids)}
            if pk_configs is None or cname in pk_configs:
                rec["holdout"] = score_holdouts(preds, data, val_ids, k, pk_modes, pk_fraction, 0)
            fold_rec[cname] = rec
            print(f"fold {k} {cname}: macro {rec['nk']['macro']} ({time.time() - tk:.0f}s)", flush=True)
            del raw, preds
        per_fold[k] = fold_rec
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(json.dumps(clean(per_fold), indent=1, sort_keys=True))
        del src
    if not record_it:
        return {"per_fold": per_fold}
    return build_record(per_fold, configs, fold_ids, sources, concat, selector_size, seed, pk_modes, pk_fraction, label,
                    log_path, git_commit, time.time() - t0, n_folds, weight_scheme, crossfit_per_fold)


def build_record(per_fold, configs, fold_ids, sources, concat, selector_size, seed, pk_modes, pk_fraction, label,
             log_path, git_commit, runtime, n_folds, weight_scheme="selector", crossfit_per_fold=None) -> dict:
    record = summarise(per_fold, configs, fold_ids)
    record.update({"kind": "ensemble", "label": label, "seed": seed,
                   "config": {"sources": list(sources), "concat": concat, "selector_size": selector_size,
                              "weight_scheme": weight_scheme,
                              **({"crossfit_per_fold": crossfit_per_fold, "weights_chosen_on": "the other folds' out-of-fold predictions"}
                                 if weight_scheme == "cross_fitted" else {"selector_fold": "(k + 1) mod n_folds"}), "homology_aggregation": HOMOLOGY_AGGREGATION,
                              "max_terms": 1500, "ancestor_policy": "keep_ancestors", "significant_figures": 3, "pk_modes": list(pk_modes),
                              "pk_fraction": pk_fraction, "rule": "blend w_h*H + sum w_m*M; no-hit protein -> MLP alone",
                              "folds": list(fold_ids)},
                   "fold_scheme": {"n_folds": n_folds, "kind": "cluster split (MMseqs2), OOF predictions"},
                   "metric_averaging": list(AVERAGINGS), "validation_kind": CROSS_FITTED_KIND if weight_scheme == "cross_fitted" else VALIDATION_KIND,
                   "runtime_seconds": runtime,
                   "peak_ram_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                   "git_commit": git_commit or current_git_commit(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    append_record(log_path, clean(record))
    return record


def _mean_std(vals):
    v = np.array(vals, dtype=float)
    return float(np.nanmean(v)), (float(np.nanstd(v, ddof=1)) if len(v) > 1 else float("nan"))


def summarise(per_fold: dict, configs: dict, fold_ids) -> dict:
    results = {avg: {} for avg in AVERAGINGS}
    for cname in configs:
        for avg in AVERAGINGS:
            fm, sd = {}, {}
            for aspect in ASPECTS:
                fm[aspect], sd[aspect] = _mean_std([per_fold[k][cname]["nk"][avg][aspect] for k in fold_ids])
            r = {"fmax": fm, "fmax_std_over_folds": sd, "nk_mean": float(np.mean(list(fm.values()))),
                 "per_fold": {int(k): per_fold[k][cname]["nk"][avg] for k in fold_ids}}
            if all("holdout" in per_fold[k][cname] for k in fold_ids):
                ho = {}
                groups = per_fold[fold_ids[0]][cname]["holdout"][avg].keys()
                for g in groups:
                    ho[g] = {}
                    for aspect in ASPECTS:
                        ho[g][aspect] = _mean_std([per_fold[k][cname]["holdout"][avg][g][aspect][0] for k in fold_ids])[0]
                    ho[g]["mean"] = float(np.nanmean([ho[g][aspect] for aspect in ASPECTS]))
                r["holdout"] = ho
            results[avg][cname] = r
    return {"results": results,
            "weights": {cname: {int(k): per_fold[k][cname]["weights"] for k in fold_ids} for cname in configs},
            "terms_dropped_by_cap": {cname: int(sum(per_fold[k][cname]["terms_dropped_by_cap"] for k in fold_ids))
                                     for cname in configs}}


def compare_records(reference: dict, cross_fitted: dict) -> list:
    """Side by side: (averaging, config, {Aspect: (reference, cross-fitted)}, (nk_mean ref, nk_mean cross-fitted)).

    Only configs present in both records (the cross-fitted run covers the configs whose weights are chosen).
    """
    rows = []
    for avg, cfgs in cross_fitted["results"].items():
        for cname, new in cfgs.items():
            old = reference["results"][avg].get(cname)
            if old is not None:
                rows.append((avg, cname, {a: (old["fmax"][a], new["fmax"][a]) for a in ASPECTS},
                             (old["nk_mean"], new["nk_mean"])))
    return rows


def policy_comparison(config_sources, data_dir="Data", folds_file="artifacts/split/folds.tsv",
                      hits_dir="artifacts/homology", oof_root="artifacts/ensemble/oof",
                      log_path="artifacts/experiments/runs.jsonl", fold=0, caps=(1500, 300, 100, 50),
                      selector_size=3000, seed=0, label="ensemble-policy", git_commit=None) -> dict:
    """Compare keep_ancestors and drop_branch for the Ensemble (weights selected as in `run`)."""
    t0 = time.time()
    data = Data(data_dir, folds_file, hits_dir, oof_root)
    n_folds = len(set(data.folds.values()))
    mlps = list(config_sources)
    src = FoldSources(data, fold, mlps)
    w, sel = select_fold_weights(data, fold, mlps, n_folds, selector_size, seed)
    raw = raw_ensemble(src, w)
    rows = []
    for cap in caps:
        for policy in ("keep_ancestors", "drop_branch"):
            preds, dropped = postprocess_fold(raw, data.graph, src.ids, cap, policy)
            sc = score_nk(preds, data, src.ids)
            rows.append({"max_terms": cap, "policy": policy, "terms_dropped": int(dropped),
                         "rows_after_cap": int(len(preds)), **{avg: sc[avg] for avg in AVERAGINGS}})
            print(rows[-1], flush=True)
            del preds
    rec = {"kind": "ensemble-policy", "label": label, "seed": seed, "fold": fold,
           "config": {"mlps": mlps, "selector_fold": sel, "weights": {aspect: w[aspect].to_dict() for aspect in ASPECTS},
                      "caps": list(caps), "homology_aggregation": HOMOLOGY_AGGREGATION},
           "validation_kind": VALIDATION_KIND, "results": rows, "runtime_seconds": time.time() - t0,
           "git_commit": git_commit or current_git_commit(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    append_record(log_path, clean(rec))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Ensemble evaluation from cached OOF predictions (ticket 13).")
    ap.add_argument("--mode", choices=("run", "policy", "merge", "compare"), default="run")
    ap.add_argument("--inputs", nargs="*", default=[], help="merge: per-fold JSON files written by --out-json runs; compare: two record labels (reference, cross-fitted)")
    ap.add_argument("--no-record", action="store_true", help="run: only write --out-json, no experiment-log record")
    ap.add_argument("--data-dir", default="Data")
    ap.add_argument("--folds-file", default="artifacts/split/folds.tsv")
    ap.add_argument("--hits-dir", default="artifacts/homology")
    ap.add_argument("--oof-root", default="artifacts/ensemble/oof")
    ap.add_argument("--log", default="artifacts/experiments/runs.jsonl")
    ap.add_argument("--sources", nargs="+", default=["esm2", "prott5"])
    ap.add_argument("--concat", default="esm2_prott5")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--selector-size", type=int, default=3000)
    ap.add_argument("--pk-configs", nargs="*", default=None, help="configs also scored on PK/LK-like (default all)")
    ap.add_argument("--caps", nargs="+", type=int, default=[1500, 300, 100, 50])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--weight-scheme", choices=("selector", "cross_fitted"), default="selector")
    ap.add_argument("--crossfit-per-fold", type=int, default=1000)
    ap.add_argument("--label", default="ensemble")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args(argv)
    if args.mode == "compare":  # --inputs REFERENCE_LABEL CROSS_FITTED_LABEL, read from --log
        by_label = {r["label"]: r for r in map(json.loads, Path(args.log).read_text().splitlines()) if r.get("label") in args.inputs}
        for avg, cname, per_aspect, nk in compare_records(by_label[args.inputs[0]], by_label[args.inputs[1]]):
            print(avg, cname, {a: f"{o:.4f}->{n:.4f}" for a, (o, n) in per_aspect.items()}, f"nk_mean {nk[0]:.4f}->{nk[1]:.4f}")
        return 0
    if args.mode == "merge":
        per_fold = {}
        for f in args.inputs:
            per_fold.update({int(k): v for k, v in json.loads(Path(f).read_text()).items()})
        fold_ids = sorted(per_fold)
        configs = build_configs(list(args.sources), args.concat or None)
        if args.weight_scheme == "cross_fitted":
            configs = selected_configs(configs)
        rec = build_record(per_fold, configs, fold_ids, args.sources, args.concat, args.selector_size, args.seed, ("random", "specific"),
                       0.3, args.label, args.log, args.git_commit, 0.0, 5, args.weight_scheme, args.crossfit_per_fold)
        for avg in AVERAGINGS:
            for c, r in rec["results"][avg].items():
                print(avg, c, {k: round(v, 4) for k, v in r["fmax"].items()}, round(r["nk_mean"], 4))
    elif args.mode == "run":
        rec = run(args.data_dir, args.folds_file, args.hits_dir, args.oof_root, args.log, tuple(args.sources), args.concat or None,
                  tuple(args.folds), args.selector_size, args.seed, args.pk_configs, label=args.label, git_commit=args.git_commit,
                  out_json=args.out_json, record_it=not args.no_record, weight_scheme=args.weight_scheme,
                  crossfit_per_fold=args.crossfit_per_fold)
        for avg in AVERAGINGS if "results" in rec else ():
            for c, r in rec["results"][avg].items():
                print(avg, c, {k: round(v, 4) for k, v in r["fmax"].items()}, round(r["nk_mean"], 4))
    else:
        policy_comparison(args.sources, args.data_dir, args.folds_file, args.hits_dir, args.oof_root, args.log, args.folds[0],
                          tuple(args.caps), args.selector_size, args.seed, args.label, args.git_commit)
    print("peak_rss_GiB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
