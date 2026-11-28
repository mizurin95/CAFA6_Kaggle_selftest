"""Out-of-fold (OOF) MLP predictions on the Cluster split, cached to disk (ticket 13).

For validation fold k the MLP of every Aspect is trained on the other four folds only (same recipe,
Target vocabulary selection and seed as tickets 10 and 12) and predicts fold k.  The sigmoid outputs
are stored as float16 matrices `fold{k}_{aspect}.npy` next to `fold{k}_{aspect}_terms.json` (the
Target vocabulary of that fold; it differs between folds) and `fold{k}_ids.txt`.  Ensemble
experiments then reuse the cache and never retrain.

VALIDATION KIND: internal NK-style validation on the Cluster split; not the official score.
Real-time monitoring uses the ticket 10 log format (`artifacts/training/<run_id>/train_log.jsonl`).
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cafa6.data import ASPECTS
from cafa6.experiments import append_record
from cafa6.experiments.baseline import current_git_commit
from cafa6.training.__main__ import load_dataset
from cafa6.training.mlp import MlpConfig, config_dict, predict_probs
from cafa6.training.monitor import TrainLog, clean
from cafa6.training.runner import (RunConfig, _aspect_truth, _train_mlp, fixed_subset,
                                   select_vocabulary, split_for_fold)

VALIDATION_KIND = "internal NK-style validation on Cluster split (out-of-fold MLP predictions); not the official score"
DEFAULT_K = {"MF": 3000, "BP": 3000, "CC": 1500}
MIN_CONFIDENCE = 0.005


def oof_paths(out_dir, fold: int, aspect: str) -> tuple[Path, Path]:
    d = Path(out_dir)
    return d / f"fold{fold}_{aspect}.npy", d / f"fold{fold}_{aspect}_terms.json"


def _atomic_save(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_oof(out_dir, fold: int, aspect: str, ids: list[str], terms: list[str], probs: np.ndarray) -> None:
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    npy, tj = oof_paths(d, fold, aspect)
    (d / f"fold{fold}_ids.txt").write_text("\n".join(ids))
    tj.write_text(json.dumps(terms))
    _atomic_save(npy, probs.astype(np.float16))  # written last: its existence marks completion


def load_oof(out_dir, fold: int, aspect: str) -> tuple[list[str], list[str], np.ndarray]:
    """(ids, terms, probs float16 (n_ids, K)) of one fold and Aspect."""
    d = Path(out_dir)
    npy, tj = oof_paths(d, fold, aspect)
    ids = (d / f"fold{fold}_ids.txt").read_text().split("\n")
    return ids, json.loads(tj.read_text()), np.load(npy, mmap_mode="r")


def probs_to_frame(probs: np.ndarray, ids: list[str], terms: list[str], min_confidence: float = MIN_CONFIDENCE,
                   rows: np.ndarray | None = None) -> pd.DataFrame:
    """Dense (n, K) sigmoid scores -> sparse DataFrame[protein, term, confidence] (confidence >= min)."""
    p = np.asarray(probs if rows is None else probs[rows], dtype=np.float32)
    prot = np.asarray(ids if rows is None else [ids[i] for i in rows], dtype=object)
    r, c = np.nonzero(p >= min_confidence)
    return pd.DataFrame({"protein": prot[r], "term": np.asarray(terms, dtype=object)[c],
                         "confidence": p[r, c].astype(np.float64)})


def build_oof(emb_dir, name: str, out_root, data_dir="Data", folds_file="artifacts/split/folds.tsv",
              log_root="artifacts/training", runs_log="artifacts/experiments/runs.jsonl", k=None,
              fold_ids=(0, 1, 2, 3, 4), seed: int = 0, device: str = "cuda", git_commit: str | None = None,
              epochs: int = 12, subset_size: int = 2000) -> dict:
    t0 = time.time()
    k = dict(DEFAULT_K if k is None else k)
    out_dir = Path(out_root) / name
    ds = load_dataset(data_dir, folds_file, emb_dir)
    print(f"[{name}] dataset {len(ds.ids)} proteins dim {ds.x.shape[1]}", flush=True)
    cfg = RunConfig(method="frequency", k=k, folds=tuple(fold_ids), mlp=MlpConfig(seed=seed, epochs=epochs),
                    subset_size=subset_size, device=device)
    run_id = f"oof-{name}-s{seed}"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with TrainLog(Path(log_root) / run_id, run_id) as log:
        log.write("start", None, config={"method": "frequency", "k": k, "folds": list(fold_ids),
                                          "aspects": list(ASPECTS), "purpose": "ensemble out-of-fold",
                                          **config_dict(cfg.mlp)},
                  val_subset={"size": subset_size, "seed": cfg.subset_seed})
        for fold in fold_ids:
            train_idx, val_idx = split_for_fold(ds.fold, fold)
            sub_idx = fixed_subset(val_idx, cfg.subset_size, cfg.subset_seed)
            for aspect in ASPECTS:
                npy, _ = oof_paths(out_dir, fold, aspect)
                if npy.exists():
                    print(f"[{name}] fold {fold} {aspect}: cached", flush=True)
                    continue
                truth = _aspect_truth(ds, aspect)
                vocab_terms, info = select_vocabulary(ds, aspect, cfg, fold, train_idx, {})
                log.write("fold", aspect, fold=int(fold), val_fold=int(fold),
                          train_folds=sorted(set(map(int, ds.fold[train_idx]))), n_train=len(train_idx),
                          n_val=len(val_idx), vocab=info)
                (model, mu, sd, hist), va_ids = _train_mlp(ds, aspect, vocab_terms, train_idx, val_idx, cfg,
                                                           log, truth, sub_idx)
                xv = ((torch.from_numpy(ds.x[val_idx].astype(np.float32)) - mu) / sd).to(device)
                probs = predict_probs(model, xv)
                save_oof(out_dir, fold, aspect, va_ids, vocab_terms, probs)
                log.write("fold_end", aspect, fold=int(fold), last_epoch=hist[-1])
                print(f"[{name}] fold {fold} {aspect} done {time.time() - t0:.0f}s", flush=True)
                del model, xv, probs
                if device == "cuda":
                    torch.cuda.empty_cache()
        runtime = time.time() - t0
        peak_vram = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
        peak_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        log.write("end", None, runtime_seconds=runtime, peak_ram_gib=peak_ram, peak_vram_gib=peak_vram)
    rec = {"kind": "ensemble-oof-mlp", "label": f"oof-{name}", "run_id": run_id, "seed": seed,
           "config": {"k": k, "folds": list(fold_ids), "mlp": config_dict(cfg.mlp), "emb_dir": str(emb_dir),
                      "out_dir": str(out_dir)},
           "fold_scheme": {"n_folds": int(ds.fold.max()) + 1, "kind": "cluster split (MMseqs2), train on other folds"},
           "validation_kind": VALIDATION_KIND, "runtime_seconds": runtime, "peak_ram_gib": peak_ram,
           "peak_vram_gib": peak_vram, "log_path": str(Path(log_root) / run_id / "train_log.jsonl"),
           "git_commit": git_commit or current_git_commit(), "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    append_record(runs_log, clean(rec))
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Out-of-fold MLP predictions for the ensemble (ticket 13).")
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--name", required=True, help="source name, e.g. esm2, prott5, esm2_prott5")
    ap.add_argument("--out-root", default="artifacts/ensemble/oof")
    ap.add_argument("--data-dir", default="Data")
    ap.add_argument("--folds-file", default="artifacts/split/folds.tsv")
    ap.add_argument("--log-root", default="artifacts/training")
    ap.add_argument("--runs-log", default="artifacts/experiments/runs.jsonl")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--k", nargs="+", default=[f"{aspect}={v}" for aspect, v in DEFAULT_K.items()])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--git-commit", default=None)
    args = ap.parse_args(argv)
    k = {x.split("=")[0]: int(x.split("=")[1]) for x in args.k}
    rec = build_oof(args.emb_dir, args.name, args.out_root, args.data_dir, args.folds_file, args.log_root, args.runs_log, k,
                    tuple(args.folds), args.seed, args.device, args.git_commit)
    print(json.dumps({k_: rec[k_] for k_ in ("runtime_seconds", "peak_ram_gib", "peak_vram_gib")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
