"""Run embedding-MLP experiments on the real Train set.

    python -m cafa6.training --methods frequency ia_coverage --aspects BP --ks 500 1000 --folds 0 --label sweep
    python -m cafa6.training --methods frequency --k MF=3000 BP=5000 CC=1500 --folds 0 1 2 3 4 --label final

Each (method, aspect, K) is one run: its own log under <log-root>/<run_id>/train_log.jsonl (watch it
with `python -m cafa6.training.dashboard`) and one record appended to the shared experiment log.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from cafa6.data import ASPECTS, GoGraph, build_label_sets, load_annotations
from cafa6.experiments.baseline import current_git_commit, load_folds
from cafa6.metric import load_ia

from .mlp import MlpConfig
from .runner import Dataset, RunConfig, finish, run_cross_validation


def load_dataset(data_dir, folds_path, emb_dir) -> Dataset:
    data_dir, emb_dir = Path(data_dir), Path(emb_dir)
    graph = GoGraph.from_obo(data_dir / "Train" / "go-basic.obo")
    ann = load_annotations(data_dir / "Train" / "train_terms.tsv")
    labels = build_label_sets(ann, graph)
    ids = (emb_dir / "ids.txt").read_text().split("\n")
    x = np.load(emb_dir / "embeddings.npy", mmap_mode="r")
    keep = [i for i, p in enumerate(ids) if p in labels]  # proteins with Annotations only
    folds = load_folds(folds_path)
    keep = [i for i in keep if ids[i] in folds]
    ids = [ids[i] for i in keep]
    x = np.ascontiguousarray(x[keep])
    fold = np.array([folds[p] for p in ids])
    return Dataset(ids, x, labels, ann, fold, graph, load_ia(data_dir / "IA.tsv"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="Data")
    ap.add_argument("--folds-file", default="artifacts/split/folds.tsv")
    ap.add_argument("--emb-dir", default="artifacts/embeddings/train_esm2")
    ap.add_argument("--log-root", default="artifacts/training")
    ap.add_argument("--runs-log", default="artifacts/experiments/runs.jsonl")
    ap.add_argument("--methods", nargs="+", default=["frequency"])
    ap.add_argument("--aspects", nargs="+", default=list(ASPECTS))
    ap.add_argument("--ks", nargs="+", type=int, help="sizes K swept for every selected Aspect")
    ap.add_argument("--k", nargs="+", help="fixed K per Aspect, e.g. MF=3000 BP=5000 (one run over all aspects)")
    ap.add_argument("--folds", nargs="+", type=int, default=[0])
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--subset-size", type=int, default=2000)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--label", default="")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", "--commit", dest="git_commit", default=None)
    args = ap.parse_args(argv)

    t0 = time.time()
    ds = load_dataset(args.data_dir, args.folds_file, args.emb_dir)
    print(f"dataset: {len(ds.ids)} proteins, dim {ds.x.shape[1]}, load {time.time() - t0:.0f}s", flush=True)
    mlp = MlpConfig(hidden=args.hidden, epochs=args.epochs, seed=args.seed, log_every=args.log_every)
    commit = args.git_commit or current_git_commit()
    sel_cache: dict = {}
    jobs = []  # (aspects, k)
    if args.k:
        kd = {kv.split("=")[0]: int(kv.split("=")[1]) for kv in args.k}
        jobs.append((tuple(kd), kd))
    for k in args.ks or []:
        for asp in args.aspects:
            jobs.append(((asp,), k))
    fl = "".join(map(str, args.folds))
    for method in args.methods:
        for aspects, k in jobs:
            kk = "-".join(f"{x}{k[x]}" for x in aspects) if isinstance(k, dict) else f"K{k}"
            run_id = f"{method}-{''.join(aspects)}-{kk}-f{fl}-s{args.seed}" + (f"-{args.label}" if args.label else "")
            cfg = RunConfig(method=method, k=k, folds=tuple(args.folds), aspects=aspects, mlp=mlp,
                            subset_size=args.subset_size, device=args.device)
            rec = run_cross_validation(ds, cfg, run_id, args.log_root, args.label, sel_cache)
            finish(rec, args.runs_log, commit)
            print(run_id, {avg: {k_: round(v, 4) for k_, v in rec["results"][avg]["fmax"].items()}
                           for avg in rec["results"]}, f"{rec['runtime_seconds']:.0f}s", flush=True)
    print(json.dumps({"total_seconds": time.time() - t0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
