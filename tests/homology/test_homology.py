"""Homology transfer at its public seams: the predictor and DIAMOND database scoping."""
import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.homology import AGGREGATIONS, DiamondSearcher, HomologyPredictor, aggregate_hits
from cafa6.postprocess import PostprocessConfig, postprocess

ROOT, A, B, C = "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004"
GRAPH = GoGraph({ROOT: frozenset(), A: frozenset({ROOT}), B: frozenset({ROOT}), C: frozenset({A})},
                {t: "BP" for t in (ROOT, A, B, C)})
AA = "ACDEFGHIKLMNPQRSTVWY"


def _seq(seed, n=300):
    return "".join(np.random.default_rng(seed).choice(list(AA), n))


def _mutate(seq, frac, seed):
    rng = np.random.default_rng(seed)
    s = list(seq)
    for i in rng.choice(len(s), int(frac * len(s)), replace=False):
        s[i] = rng.choice([a for a in AA if a != s[i]])
    return "".join(s)


# ---- aggregation: Confidence is a function of similarity -------------------------------------

LABELS = {"S1": frozenset({ROOT, A}), "S2": frozenset({ROOT, B})}


def _hits(rows):
    return pd.DataFrame(rows, columns=["query", "subject", "pident", "bitscore"])


@pytest.mark.parametrize("name", sorted(AGGREGATIONS))
def test_better_hit_gives_higher_confidence(name):
    hits = _hits([("Q1", "S1", 90.0, 400.0), ("Q2", "S1", 40.0, 80.0)])
    out = aggregate_hits(hits, LABELS, name)
    c = out[out.term == A].set_index("protein")["confidence"]
    assert c["Q1"] > c["Q2"] > 0
    assert out["confidence"].between(0, 1).all()


def test_max_identity_is_best_identity_among_hits_with_term():
    hits = _hits([("Q", "S1", 80.0, 300.0), ("Q", "S2", 60.0, 200.0)])
    out = aggregate_hits(hits, LABELS, "max_identity").set_index("term")["confidence"]
    assert out[A] == pytest.approx(0.8) and out[B] == pytest.approx(0.6) and out[ROOT] == pytest.approx(0.8)


def test_vote_shares_confidence_in_proportion_to_weight():
    hits = _hits([("Q", "S1", 80.0, 300.0), ("Q", "S2", 80.0, 100.0)])
    out = aggregate_hits(hits, LABELS, "bitscore_vote").set_index("term")["confidence"]
    assert out[ROOT] == pytest.approx(0.8)            # every hit carries the root
    assert out[A] == pytest.approx(0.8 * 0.75) and out[B] == pytest.approx(0.8 * 0.25)


# ---- DIAMOND: the database holds only the other folds ----------------------------------------

def _world():
    base = {"P0": _seq(0), "P1": _seq(1), "P2": _seq(2), "P3": _seq(3)}
    seqs = dict(base)
    seqs["P0_same_fold_twin"] = base["P0"]       # identical to P0, same fold as the query P0
    seqs["P1_other_fold"] = _mutate(base["P1"], 0.3, 9)
    folds = {"P0": 0, "P0_same_fold_twin": 0, "P1": 0, "P1_other_fold": 1, "P2": 1, "P3": 2}
    labels = {"P0": frozenset({ROOT, A}), "P0_same_fold_twin": frozenset({ROOT, A}),
              "P1": frozenset({ROOT, B}), "P1_other_fold": frozenset({ROOT, B}),
              "P2": frozenset({ROOT, A, C}), "P3": frozenset({ROOT})}
    return seqs, folds, labels


def test_validation_database_excludes_query_fold(tmp_path):
    seqs, folds, labels = _world()
    train = {p: l for p, l in labels.items() if folds[p] != 0}
    searcher = DiamondSearcher(seqs, list(train), tmp_path)
    assert set(searcher.database_proteins) == set(train)
    queries = [p for p in labels if folds[p] == 0]
    hits = searcher.search(queries)
    assert not hits.empty
    assert set(hits["subject"]) <= set(train)
    assert not (set(hits["subject"]) & set(queries))                  # never itself or same fold
    assert "P1_other_fold" in set(hits[hits["query"] == "P1"]["subject"])  # real cross-fold hit found
    assert "P0_same_fold_twin" not in set(hits["subject"])
    assert searcher.stats["seconds"] > 0 and searcher.stats["peak_rss_mb"] > 0


def test_predictor_transfers_labels_and_passes_postprocess(tmp_path):
    seqs, folds, labels = _world()
    train = {p: l for p, l in labels.items() if folds[p] != 0}
    pred = HomologyPredictor(seqs, train, tmp_path, aggregation="max_identity")
    raw = pred.predict(["P1"])
    assert list(raw.columns) == ["protein", "term", "confidence"]
    assert set(raw["term"]) == {ROOT, B}
    assert raw["confidence"].between(0, 1).all() and (raw["confidence"] > 0.5).all()
    out = postprocess(raw, GRAPH, PostprocessConfig(max_terms=1))
    assert len(out) == 1


def test_query_without_hit_gets_no_rows(tmp_path):
    seqs, folds, labels = _world()
    train = {p: l for p, l in labels.items() if folds[p] != 0}
    seqs["LONE"] = _seq(77)
    pred = HomologyPredictor(seqs, train, tmp_path)
    assert pred.predict(["LONE"]).empty


def _searcher_without_diamond(tmp_path):
    ds = DiamondSearcher.__new__(DiamondSearcher)  # skip makedb: only `_run` is under test
    ds.workdir = tmp_path
    ds.stats = {"seconds": 0.0, "peak_rss_mb": 0.0, "slow": 0.0}
    return ds


def _alive(pid: int) -> bool:
    import os

    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    with open(f"/proc/{pid}/stat") as fh:
        return fh.read().split(")")[-1].split()[0] != "Z"


def test_run_timeout_kills_the_child(tmp_path, monkeypatch):
    import subprocess
    import time

    ds = _searcher_without_diamond(tmp_path)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    t0 = time.time()
    with pytest.raises(TimeoutError):
        ds._run(["sleep", "30"], "slow", timeout=0.3)
    assert time.time() - t0 < 10
    assert started[0].poll() is not None  # reaped, not left running


def test_run_kills_the_child_on_keyboard_interrupt(tmp_path, monkeypatch):
    import subprocess
    import time

    import cafa6.homology.diamond as D

    ds = _searcher_without_diamond(tmp_path)
    started = []
    real = subprocess.Popen
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: started.append(real(*a, **k)) or started[-1])
    calls = {"n": 0}

    def interrupt(pid):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return 0

    monkeypatch.setattr(D, "_vm_hwm_kb", interrupt)
    with pytest.raises(KeyboardInterrupt):
        ds._run(["sleep", "30"], "slow")
    assert started[0].poll() is not None
    assert not _alive(started[0].pid)
