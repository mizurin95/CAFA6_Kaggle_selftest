"""Self-hit experiment (ticket 19): the Homology source of a holdout protein holds only its Known annotations."""
import json

import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph, build_label_sets
from cafa6.pkvalidation import make_pk_holdout
from cafa6.pkvalidation.selfhit import (SelfHitConfig, homology_predictors, known_label_sets,
                                        run_self_hit_validation)

ROOTS = {"MF": "GO:0003674", "BP": "GO:0008150", "CC": "GO:0005575"}
PARENTS, ASPECT_OF, TERMS = {}, {}, {}
for asp, root in ROOTS.items():
    PARENTS[root] = frozenset()
    ASPECT_OF[root] = asp
    i = {"MF": 1, "BP": 2, "CC": 3}[asp]
    names = {n: f"GO:{i}{j:06d}" for j, n in enumerate("abcd", 1)}
    TERMS[asp] = names
    PARENTS[names["a"]] = frozenset({root})
    PARENTS[names["b"]] = frozenset({names["a"]})
    PARENTS[names["c"]] = frozenset({root})
    PARENTS[names["d"]] = frozenset({root})
    for n in names.values():
        ASPECT_OF[n] = asp
GRAPH = GoGraph(PARENTS, ASPECT_OF)
IA = {t: 0.0 if t in ROOTS.values() else 1.0 + i for i, t in enumerate(sorted(ASPECT_OF))}
AA = "ACDEFGHIKLMNPQRSTVWY"


def _seq(seed, n=300):
    return "".join(np.random.default_rng(seed).choice(list(AA), n))


def _mutate(seq, frac, seed):
    rng = np.random.default_rng(seed)
    s = list(seq)
    for i in rng.choice(len(s), int(frac * len(s)), replace=False):
        s[i] = rng.choice([a for a in AA if a != s[i]])
    return "".join(s)


def _ann(rows):
    return pd.DataFrame([(p, TERMS[a][n], a) for p, a, n in rows], columns=["protein", "term", "aspect"])


def _rich(prot):
    return [(prot, a, n) for a in ("MF", "BP", "CC") for n in "abcd"]


def _all_terms(frame):
    return set(frame["term"])


def test_known_label_sets_come_from_known_annotations_only():
    ann = _ann(_rich("Q"))
    ho = make_pk_holdout(ann, {"Q"}, GRAPH, IA, "random", 1.0, seed=0)
    assert len(ho.hidden)
    ls = known_label_sets(ho.known, GRAPH)
    assert set(ls) == {"Q"}
    assert not (ls["Q"] & set(ho.hidden["term"]))          # a hidden leaf is never implied by known
    assert ls["Q"] == build_label_sets(ho.known, GRAPH)["Q"]


def test_hidden_annotation_cannot_appear_from_the_homology_source_with_a_self_hit():
    ann = _ann(_rich("Q"))
    ho = make_pk_holdout(ann, {"Q"}, GRAPH, IA, "random", 1.0, seed=0)
    hidden = set(ho.hidden["term"])
    seqs = {"Q": _seq(0), "O": _mutate(_seq(0), 0.3, 1), "U": _seq(5)}
    other = {"O": frozenset({ROOTS["MF"], ROOTS["BP"], ROOTS["CC"]})}   # O carries roots only
    hits_other = pd.DataFrame([("Q", "O", 70.0, 200.0)], columns=["query", "subject", "pident", "bitscore"])
    self_hits = pd.DataFrame([("Q", "Q", 100.0, 600.0)], columns=["query", "subject", "pident", "bitscore"])
    for aggregation in ("max_identity", "bitscore_vote"):
        without, with_self = homology_predictors(seqs, other, ho, GRAPH, aggregation=aggregation,
                                                 other_hits=hits_other, self_hits=self_hits)
        got_without = without.predict(["Q"])
        got_with = with_self.predict(["Q"])
        assert not (_all_terms(got_with) & hidden)
        assert not (_all_terms(got_without) & hidden)
        known = set(ho.known["term"])
        assert known <= _all_terms(got_with)                # the self hit does bring the Known annotations
        assert not ((known - set(ROOTS.values())) & _all_terms(got_without))
        assert with_self.label_sets["Q"] == known_label_sets(ho.known, GRAPH)["Q"]


def test_self_hit_never_carries_hidden_terms_even_with_real_diamond(tmp_path):
    ann = _ann(_rich("Q"))
    ho = make_pk_holdout(ann, {"Q"}, GRAPH, IA, "random", 1.0, seed=3)
    seqs = {"Q": _seq(0), "O": _mutate(_seq(0), 0.3, 1), "U": _seq(5)}
    other = {"O": frozenset(ROOTS.values()), "U": frozenset(ROOTS.values())}
    without, with_self = homology_predictors(seqs, other, ho, GRAPH, aggregation="max_identity",
                                             workdir=tmp_path, threads=1)
    w, s = without.predict(["Q"]), with_self.predict(["Q"])
    assert set(w["term"]) == set(ROOTS.values())             # only what the cross-fold homolog carries
    assert set(s["term"]) == known_label_sets(ho.known, GRAPH)["Q"] | set(ROOTS.values())
    assert not (set(s["term"]) & set(ho.hidden["term"]))
    self_conf = s[s["term"] == ho.known["term"].iloc[0]]["confidence"].iloc[0]
    assert self_conf == pytest.approx(1.0)                   # a real 100% identity self hit
    assert "Q" not in set(without.hits["subject"])


# ---- run level -------------------------------------------------------------------------------
def _world():
    base = _seq(11)
    # different terms per protein, so the cross-fold homologs only partly predict a protein
    pick = {0: "bc", 1: "bd", 2: "cd"}
    ann = _ann([(f"P{i}", a, n) for i in range(6) for a in ("MF", "BP", "CC") for n in pick[i % 3]])
    seqs = {f"P{i}": _mutate(base, 0.2, i) for i in range(6)}
    folds = {f"P{i}": i % 3 for i in range(6)}
    return ann, seqs, folds


def _run(tmp_path, **kw):
    ann, seqs, folds = _world()
    labels = build_label_sets(ann, GRAPH)
    cfg = SelfHitConfig(fraction=0.5, aggregations=("max_identity", "bitscore_vote"), threads=1, **kw)
    return run_self_hit_validation(ann, labels, folds, seqs, GRAPH, IA, cfg, workdir=tmp_path)


def test_run_scores_both_configs_under_both_treatments_and_labels_itself_approximate(tmp_path):
    rec = _run(tmp_path)
    assert "NOT the official PK score" in rec["validation_kind"]
    assert rec["kind"] == "pk-self-hit"
    for treatment in ("known_removed", "known_kept"):
        for agg in ("max_identity", "bitscore_vote"):
            for avg in ("macro", "micro"):
                for cfg in ("no_self_hit", "self_hit"):
                    r = rec["results"][treatment][agg][avg][cfg]
                    assert set(r["fmax"]) == {"MF", "BP", "CC"} and "pk_mean" in r
                d = rec["results"][treatment][agg][avg]["paired_diff"]
                assert set(d["mean"]) == {"MF", "BP", "CC"} and set(d["min_over_folds"]) == {"MF", "BP", "CC"}
    assert "final_score" not in json.dumps(rec)
    json.dumps(rec)


def test_keeping_known_in_scoring_rewards_the_self_hit_and_removing_it_cannot(tmp_path):
    rec = _run(tmp_path)
    kept = rec["results"]["known_kept"]["max_identity"]["macro"]
    assert kept["self_hit"]["pk_mean"] > kept["no_self_hit"]["pk_mean"]
    removed = rec["results"]["known_removed"]["max_identity"]["macro"]
    # max_identity: the self hit only adds known terms (Confidence 1), which the metric removes
    assert removed["self_hit"]["fmax"] == pytest.approx(removed["no_self_hit"]["fmax"])


def test_homology_source_refuses_a_holdout_protein_among_the_database_labels():
    from cafa6.pkvalidation import LeakageError

    ann = _ann(_rich("Q"))
    ho = make_pk_holdout(ann, {"Q"}, GRAPH, IA, "random", 1.0, seed=0)
    full = build_label_sets(ann, GRAPH)            # Q's complete Label set, hidden terms included
    empty = pd.DataFrame(columns=["query", "subject", "pident", "bitscore"])
    with pytest.raises(LeakageError):
        homology_predictors({"Q": "A"}, full, ho, GRAPH, other_hits=empty, self_hits=empty)


def test_reused_other_fold_hits_give_the_same_result_as_a_fresh_search(tmp_path):
    from cafa6.homology import DiamondSearcher

    ann, seqs, folds = _world()
    labels = build_label_sets(ann, GRAPH)
    fresh = _run(tmp_path / "a")
    hits_dir = tmp_path / "hits"
    hits_dir.mkdir()
    for k in set(folds.values()):
        train = [p for p in labels if folds[p] != k]
        h = DiamondSearcher(seqs, train, tmp_path / f"db{k}", threads=1).search([p for p in labels if folds[p] == k])
        h.to_csv(hits_dir / f"hits_fold{k}.tsv.gz", sep="\t", index=False)
    cfg = SelfHitConfig(fraction=0.5, aggregations=("max_identity", "bitscore_vote"), threads=1)
    reused = run_self_hit_validation(ann, labels, folds, seqs, GRAPH, IA, cfg, workdir=tmp_path / "b",
                                     other_hits_dir=hits_dir)
    assert json.dumps(fresh["results"], sort_keys=True) == json.dumps(reused["results"], sort_keys=True)


def test_subsample_is_deterministic_and_limits_proteins_per_fold(tmp_path):
    a = _run(tmp_path / "a", max_pk_proteins_per_fold=1)
    b = _run(tmp_path / "b", max_pk_proteins_per_fold=1)
    assert json.dumps(a["results"], sort_keys=True) == json.dumps(b["results"], sort_keys=True)
    assert all(c["pk_proteins"] == 1 for c in a["coverage"])
