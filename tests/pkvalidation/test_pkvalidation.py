"""Approximate PK / LK validation: holdout invariants, leakage guards, metric semantics."""
import json

import pandas as pd
import pytest

from cafa6.data import GoGraph, build_label_sets
from cafa6.metric import evaluate
from cafa6.pkvalidation import (LeakageError, PKValidationConfig, assert_no_leak, make_lk_holdout,
                                make_pk_holdout, run_pk_validation)
from cafa6.submission import FrequencyPriorPredictor

ROOTS = {"MF": "GO:0003674", "BP": "GO:0008150", "CC": "GO:0005575"}
# per Aspect: root <- a <- b (chain), root <- c, root <- d
PARENTS, ASPECT_OF, TERMS = {}, {}, {}
for asp, root in ROOTS.items():
    PARENTS[root] = frozenset()
    ASPECT_OF[root] = asp
    names = {n: f"GO:{i}{j:06d}" for j, n in enumerate("abcd", 1) for i in [{"MF": 1, "BP": 2, "CC": 3}[asp]]}
    TERMS[asp] = names
    PARENTS[names["a"]] = frozenset({root})
    PARENTS[names["b"]] = frozenset({names["a"]})
    PARENTS[names["c"]] = frozenset({root})
    PARENTS[names["d"]] = frozenset({root})
    for n in names.values():
        ASPECT_OF[n] = asp
GRAPH = GoGraph(PARENTS, ASPECT_OF)
IA = {t: 0.0 if t in ROOTS.values() else 1.0 + i for i, t in enumerate(sorted(ASPECT_OF))}


def _ann(rows):
    return pd.DataFrame([(p, TERMS[a][n], a) for p, a, n in rows], columns=["protein", "term", "aspect"])


def _rich(prot):
    """Protein with 3+ annotations in every Aspect (b is a descendant of a)."""
    return [(prot, a, n) for a in ("MF", "BP", "CC") for n in "bcd"] + [(prot, a, "a") for a in ("MF", "BP", "CC")]


ANN = _ann(sum((_rich(f"P{i}") for i in range(6)), [])
           + [("S1", "MF", "b"), ("S1", "BP", "c")]            # two Aspects only
           + [("Q1", "MF", "c"), ("Q1", "BP", "c"), ("Q1", "CC", "c")])  # single term per Aspect


def _pairs(df):
    return set(zip(df["protein"], df["term"]))


def test_pk_holdout_partitions_annotations_and_keeps_all_aspects_known():
    ho = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, "random", 0.5, seed=1)
    assert not (_pairs(ho.known) & _pairs(ho.hidden))
    assert _pairs(ho.known) | _pairs(ho.hidden) == _pairs(ANN[ANN["protein"].str.match(r"^[PQ]")])
    assert "S1" not in ho.proteins  # not PK-eligible
    for p in ho.proteins:
        assert set(ho.known[ho.known["protein"] == p]["aspect"]) == {"MF", "BP", "CC"}
    assert len(ho.hidden)


def test_pk_hidden_terms_are_leaves_and_never_implied_by_known():
    ho = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, "random", 1.0, seed=3)
    for p in set(ho.hidden["protein"]):
        known = set(ho.known[ho.known["protein"] == p]["term"])
        implied = set().union(*[GRAPH.ancestors(t) | {t} for t in known])
        for t in ho.hidden[ho.hidden["protein"] == p]["term"]:
            assert t not in implied  # genuinely new
    # TERMS a is an ancestor of b: it is never hidden while b exists
    assert not (set(ho.hidden["term"]) & {TERMS[a]["a"] for a in TERMS})


def test_single_annotation_aspect_is_not_split():
    ho = make_pk_holdout(ANN, {"Q1"}, GRAPH, IA)
    assert len(ho.hidden) == 0 and len(ho.known) == 3


def test_specific_mode_hides_highest_ia_leaf():
    ho = make_pk_holdout(ANN, {"P0"}, GRAPH, IA, "specific", 0.34)
    for a in ("MF", "BP", "CC"):
        leaves = [TERMS[a][n] for n in "bcd"]
        hidden = set(ho.hidden[ho.hidden["aspect"] == a]["term"])
        assert hidden == {max(leaves, key=lambda t: IA[t])}  # IA values are all distinct


def test_holdout_is_deterministic_and_seed_dependent():
    a = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, seed=5)
    b = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, seed=5)
    assert a.hidden.equals(b.hidden)
    others = [make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, seed=s).hidden for s in range(6, 12)]
    assert any(not a.hidden.equals(o) for o in others)


def test_lk_holdout_hides_whole_aspect_only_for_multi_aspect_proteins():
    ho = make_lk_holdout(ANN, set(ANN["protein"]), "CC")
    assert set(ho.hidden["aspect"]) == {"CC"} and "CC" not in set(ho.known["aspect"])
    assert "S1" not in ho.proteins  # no CC annotation
    ho_mf = make_lk_holdout(ANN, {"S1"}, "MF")
    assert ho_mf.proteins == ["S1"] and set(ho_mf.known["aspect"]) == {"BP"}
    assert len(make_lk_holdout(ANN, {"S1"}, "CC").proteins) == 0


def test_metric_puts_holdout_proteins_in_pk_and_lk_groups():
    pk = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, "random", 0.5)
    empty = pd.DataFrame({"protein": [], "term": [], "score": []})
    res = evaluate(empty, pk.truth(), pk.known, IA, GRAPH)
    assert res.groups[("PK", "BP")].n_proteins > 0
    assert res.groups[("NK", "BP")].n_proteins == 0 and res.groups[("LK", "BP")].n_proteins == 0
    lk = make_lk_holdout(ANN, set(ANN["protein"]), "BP")
    res = evaluate(empty, lk.hidden, lk.known, IA, GRAPH)
    assert res.groups[("LK", "BP")].n_proteins > 0 and res.groups[("PK", "BP")].n_proteins == 0


def test_predicting_hidden_terms_scores_one_and_predicting_known_scores_zero():
    pk = make_pk_holdout(ANN, set(ANN["protein"]), GRAPH, IA, "random", 0.5)
    oracle = pk.hidden.assign(score=1.0)
    assert evaluate(oracle, pk.truth(), pk.known, IA, GRAPH).groups[("PK", "MF")].fmax == pytest.approx(1.0)
    copy_known = pk.known.assign(score=1.0)
    assert evaluate(copy_known, pk.truth(), pk.known, IA, GRAPH).groups[("PK", "MF")].fmax == 0.0


def test_assert_no_leak_catches_hidden_protein_in_training():
    ho = make_pk_holdout(ANN, {"P0", "P1"}, GRAPH, IA)
    labels = build_label_sets(ANN, GRAPH)
    clean = {p: l for p, l in labels.items() if p not in {"P0", "P1"}}
    assert_no_leak(clean, ho)
    with pytest.raises(LeakageError):
        assert_no_leak(labels, ho)  # includes P0, whose Label set holds the hidden terms
    leaky = ho.__class__(ho.known, pd.concat([ho.hidden, ho.known.head(1)]))
    with pytest.raises(LeakageError):
        assert_no_leak(clean, leaky)


# ---- run level -------------------------------------------------------------------------------
ALL = sorted(set(ANN["protein"]))
FOLDS = {p: i % 3 for i, p in enumerate(ALL)}


def test_predictor_never_sees_a_holdout_protein_or_hidden_pair():
    labels = build_label_sets(ANN, GRAPH)
    seen = []

    def factory(train_labels, seed, top_terms):
        seen.append(dict(train_labels))
        return FrequencyPriorPredictor(train_labels, seed, top_terms)

    run_pk_validation(ANN, labels, FOLDS, GRAPH, IA, PKValidationConfig(fraction=0.5), factory)
    assert len(seen) == 3
    for k, train in enumerate(seen):
        val = {p for p in ALL if FOLDS[p] == k}
        assert not (set(train) & val)
        ho = make_pk_holdout(ANN, val, GRAPH, IA, "random", 0.5, seed=0 + k)
        for p, t in _pairs(ho.hidden):
            assert p not in train  # so its Label set (holding t) fed no prior count
        assert not (set(ho.proteins) & set(train))


def test_run_record_has_groups_and_labels_itself_approximate():
    labels = build_label_sets(ANN, GRAPH)
    rec = run_pk_validation(ANN, labels, FOLDS, GRAPH, IA, PKValidationConfig(fraction=0.5))
    assert "NOT the official PK score" in rec["validation_kind"]
    for avg in ("macro", "micro"):
        r = rec["results"][avg]
        assert {"NK", "LK", "PK", "per_fold"} <= set(r)
        for g in ("NK", "LK", "PK"):
            assert set(r[g]["fmax"]) == {"MF", "BP", "CC"}
    json.dumps(rec)  # serialisable for the experiment log


def test_run_is_deterministic():
    labels = build_label_sets(ANN, GRAPH)
    cfg = PKValidationConfig(fraction=0.5, seed=2)
    a = run_pk_validation(ANN, labels, FOLDS, GRAPH, IA, cfg)
    b = run_pk_validation(ANN, labels, FOLDS, GRAPH, IA, cfg)
    assert json.dumps(a["results"], sort_keys=True) == json.dumps(b["results"], sort_keys=True)


def test_run_aborts_if_folds_would_leak(monkeypatch):
    """A factory cannot smuggle validation proteins in: guard runs on the training set it is given."""
    import cafa6.pkvalidation.runner as runner

    labels = build_label_sets(ANN, GRAPH)
    real = runner.make_pk_holdout

    def bad(annotations, proteins, *a, **kw):  # pretend the holdout draws from all folds
        return real(annotations, set(ANN["protein"]), *a, **kw)

    monkeypatch.setattr(runner, "make_pk_holdout", bad)
    with pytest.raises(LeakageError):
        runner.run_pk_validation(ANN, labels, FOLDS, GRAPH, IA, PKValidationConfig())
