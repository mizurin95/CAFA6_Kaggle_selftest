"""Train the MLPs of the final Ensemble on ALL Train proteins and choose the final blend weights (ticket 14 input).

    python -m cafa6.ensemble.fit_final mlp --emb-dir artifacts/embeddings/train_prott5 --name prott5
    python -m cafa6.ensemble.fit_final weights --sources prott5 esm2

`mlp` saves artifacts/ensemble/models/<name>.pt (MlpPredictor.save; same recipe and seed as the OOF runs).
`weights` pools a fixed random subset of every fold's out-of-fold predictions (selector_size proteins per fold)
and chooses the per-Aspect weights on it with the same search as in the evaluation; writes
artifacts/ensemble/weights_<sources>.json.  These pooled weights are what ticket 14 uses with models trained
on the whole Train set; the validation numbers of the report use selector-fold weights (ticket 13) or cross-fitted weights (ticket 18)
instead; neither is fully independent nested validation.
"""
from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path

import numpy as np

from cafa6.data import ASPECTS
from cafa6.training.mlp import MlpConfig

from .evaluate import Data, FoldSources, aspect_fmax
from .oof import DEFAULT_K
from .predictor import MlpPredictor
from .weights import select_weights


def train_mlp(emb_dir, name, out_dir, data_dir="Data", folds_file="artifacts/split/folds.tsv", seed=0,
              device="cuda", k=None):
    from cafa6.training.__main__ import load_dataset

    ds = load_dataset(data_dir, folds_file, emb_dir)
    index = {p: i for i, p in enumerate(ds.ids)}
    embed = lambda ps: np.asarray(ds.x[[index[p] for p in ps]], dtype=np.float32)
    pred = MlpPredictor.fit(name, ds.ids, ds.labels, ds.graph, k or DEFAULT_K, embed, MlpConfig(seed=seed),
                            device=device)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{name}.pt"
    pred.save(path)
    return path


def pooled_weights(sources, data_dir="Data", folds_file="artifacts/split/folds.tsv", hits_dir="artifacts/homology",
                   oof_root="artifacts/ensemble/oof", per_fold=1000, seed=0) -> dict:
    import pandas as pd

    data = Data(data_dir, folds_file, hits_dir, oof_root)
    rng = np.random.default_rng(seed)
    srcs, subsets = [], set()
    for k in sorted(set(data.folds.values())):
        val = sorted(p for p in data.labels if data.folds.get(p) == k)
        sub = set(rng.choice(val, size=min(per_fold, len(val)), replace=False).tolist())
        subsets |= sub
        srcs.append(FoldSources(data, k, sources, sub))
    truth = data.ann[data.ann["protein"].isin(subsets)]
    out = {}
    for aspect in ASPECTS:
        def fmax_of(w, aspect=aspect):
            return aspect_fmax(pd.concat([s.blended(aspect, w) for s in srcs], ignore_index=True), truth, data, aspect)
        out[aspect] = select_weights(fmax_of, list(sources)).to_dict()
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("mlp")
    m.add_argument("--emb-dir", required=True)
    m.add_argument("--name", required=True)
    m.add_argument("--out-dir", default="artifacts/ensemble/models")
    m.add_argument("--seed", type=int, default=0)
    w = sub.add_parser("weights")
    w.add_argument("--sources", nargs="+", required=True)
    w.add_argument("--out-dir", default="artifacts/ensemble")
    w.add_argument("--per-fold", type=int, default=1000)
    args = ap.parse_args(argv)
    if args.cmd == "mlp":
        print(train_mlp(args.emb_dir, args.name, args.out_dir, seed=args.seed))
    else:
        wts = pooled_weights(args.sources, per_fold=args.per_fold)
        path = Path(args.out_dir) / f"weights_{'+'.join(args.sources)}.json"
        path.write_text(json.dumps(wts, indent=1, sort_keys=True))
        print(json.dumps(wts, sort_keys=True))
    print("peak_rss_GiB", round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
