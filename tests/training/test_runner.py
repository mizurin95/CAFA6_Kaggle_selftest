"""Fold loop, log completeness and determinism on a tiny synthetic dataset (CPU)."""
import json

import numpy as np
import pandas as pd

from cafa6.data import GoGraph
from cafa6.training import runner
from cafa6.training.mlp import MlpConfig
from cafa6.training.runner import Dataset, RunConfig, fixed_subset, run_cross_validation, split_for_fold

ROOT = "GO:0008150"
TERMS = [f"GO:{i:07d}" for i in range(1, 9)]
GRAPH = GoGraph({ROOT: frozenset(), **{t: frozenset({ROOT}) for t in TERMS}}, {ROOT: "BP", **{t: "BP" for t in TERMS}})
IA = {ROOT: 0.0, **{t: 1.0 + i for i, t in enumerate(TERMS)}}


def make_dataset(n=60, dim=6, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"P{i:03d}" for i in range(n)]
    fold = np.arange(n) % 5
    x = rng.normal(size=(n, dim)).astype(np.float16)
    rows, labels = [], {}
    for i, p in enumerate(ids):
        ts = [TERMS[j] for j in range(len(TERMS)) if x[i, j % dim] > 0.2 * (j % 3)]
        ts = ts or [TERMS[0]]
        labels[p] = frozenset(ts) | {ROOT}
        rows += [(p, t, "BP") for t in ts]
    ann = pd.DataFrame(rows, columns=["protein", "term", "aspect"])
    return Dataset(ids, x, labels, ann, fold, GRAPH, IA)


def cfg(**kw):
    base = dict(method="frequency", k=5, folds=(0,), aspects=("BP",), subset_size=8, device="cpu",
                mlp=MlpConfig(hidden=16, epochs=3, batch_size=16, log_every=2, seed=3))
    base.update(kw)
    return RunConfig(**base)


def _spy(monkeypatch, seen):
    orig = runner.fit

    def spy(x_train, y_train, x_val, y_val, *a, **kw):
        seen.append((set(x_train[:, 0].astype(int)), set(x_val[:, 0].astype(int))))
        return orig(x_train, y_train, x_val, y_val, *a, **kw)

    monkeypatch.setattr(runner, "fit", spy)


def test_split_for_fold_is_disjoint_and_complete():
    fold = np.arange(20) % 5
    for k in range(5):
        tr, va = split_for_fold(fold, k)
        assert not set(tr) & set(va) and len(tr) + len(va) == 20 and set(fold[va]) == {k}
    tr, va = split_for_fold(fold, 0, exclude_folds=(1,))
    assert 1 not in set(fold[tr]) and 0 not in set(fold[tr])


def test_fixed_subset_same_size_and_seed_same_proteins():
    idx = np.arange(100)
    a, b, c = fixed_subset(idx, 20, 7), fixed_subset(idx, 20, 7), fixed_subset(idx, 20, 8)
    assert len(a) == 20 and (a == b).all() and not (a == c).all()


def test_fold_loop_never_trains_on_validation_fold(tmp_path, monkeypatch):
    ds = make_dataset()
    ds.x[:, 0] = ds.fold  # marker column: embedding column 0 holds the protein's fold
    seen = []
    _spy(monkeypatch, seen)
    run_cross_validation(ds, cfg(folds=(0, 3)), "r", tmp_path)
    assert seen == [({1, 2, 3, 4}, {0}), ({0, 1, 2, 4}, {3})]


def test_validation_fmax_method_selector_fold_not_in_training(tmp_path, monkeypatch):
    ds = make_dataset()
    ds.x[:, 0] = ds.fold
    seen = []
    _spy(monkeypatch, seen)
    run_cross_validation(ds, cfg(method="validation_fmax", k=4), "r", tmp_path)
    ref, main = seen
    assert ref == ({2, 3, 4}, {1})      # fold 0 is neither trained on nor validated by the selector model
    assert main == ({1, 2, 3, 4}, {0})


def test_log_complete_and_record_appended(tmp_path):
    ds = make_dataset()
    rec = run_cross_validation(ds, cfg(), "run1", tmp_path)
    lines = [json.loads(l) for l in (tmp_path / "run1" / "train_log.jsonl").read_text().splitlines()]
    ev = [l["event"] for l in lines]
    assert ev[0] == "start" and ev[-1] == "end" and "step" in ev and ev.count("epoch") == 3
    step = next(l for l in lines if l["event"] == "step")
    for key in ("step", "epoch", "train_loss", "samples_per_s", "vram_mib", "eta_s"):
        assert key in step
    epoch = next(l for l in lines if l["event"] == "epoch")
    for key in ("train_loss", "val_loss", "fmax_macro", "fmax_micro", "eta_s"):
        assert key in epoch
    assert lines[0]["val_subset"] == {"size": 8, "seed": 0}
    fold = next(l for l in lines if l["event"] == "fold")
    assert fold["val_fold"] == 0 and 0 not in fold["train_folds"]
    for key in ("config", "seed", "results", "runtime_seconds", "curves", "val_subset", "vocab"):
        assert key in rec
    assert set(rec["results"]["macro"]["fmax"]) == {"BP"}
    runner.finish(rec, tmp_path / "runs.jsonl", "abc")
    runner.finish(rec, tmp_path / "runs.jsonl", "abc")
    assert len((tmp_path / "runs.jsonl").read_text().splitlines()) == 2


def test_same_seed_same_result(tmp_path):
    ds = make_dataset()
    a = run_cross_validation(ds, cfg(), "a", tmp_path)
    b = run_cross_validation(ds, cfg(), "b", tmp_path)
    for avg in ("macro", "micro"):
        assert a["results"][avg]["fmax"] == b["results"][avg]["fmax"]

    def stable(rec):  # everything except wall-clock fields
        return [{k: v for k, v in e.items() if k != "elapsed_s"} for e in rec["curves"]["BP"][0]]

    assert stable(a) == stable(b)
