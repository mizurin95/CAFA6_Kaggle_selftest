"""Behavioural tests of the Weighted F-max evaluator; every expected value is hand computed.

Toy ontology, identical shape in each Aspect X in {M (MF), B (BP), C (CC)}:
    X0 (root, IA 0) <- X1 (IA 1) <- X2 (IA 2);   X0 <- X3 (IA 3)
"""
import math
import time

import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.metric import DEFAULT_THRESHOLDS, evaluate

ASPECT_OF_LETTER = {"M": "MF", "B": "BP", "C": "CC"}


def toy_graph() -> GoGraph:
    parents, aspects = {}, {}
    for letter, aspect in ASPECT_OF_LETTER.items():
        for i, par in ((0, None), (1, 0), (2, 1), (3, 0)):
            t = f"{letter}{i}"
            parents[t] = frozenset() if par is None else frozenset({f"{letter}{par}"})
            aspects[t] = aspect
    return GoGraph(parents, aspects)


IA = {f"{x}{i}": w for x in "MBC" for i, w in enumerate([0.0, 1.0, 2.0, 3.0])}
GRAPH = toy_graph()


def preds(rows):
    return pd.DataFrame(rows, columns=["protein", "term", "score"])


def annots(rows):
    return pd.DataFrame(rows, columns=["protein", "term"])


NO_KNOWN = annots([])


def test_precision_only_over_proteins_with_a_prediction_recall_over_all():
    # P1 truth M2 (weight 3), P2 truth M3 (weight 3).
    truth = annots([("P1", "M2"), ("P2", "M3")])
    p = preds([("P1", "M2", 0.9), ("P1", "M3", 0.2), ("P2", "M1", 0.6)])
    r = evaluate(p, truth, NO_KNOWN, IA, GRAPH)
    # tau<=0.2: P1 prec 3/6, P2 prec 0 -> P=.25, R=.5, F=1/3
    # 0.2<tau<=0.6: P1 prec 1, P2 prec 0 -> P=.5, R=.5, F=.5
    # tau>0.6: only P1 predicts: P=1 (m=1), R=1/2 -> F=2/3  <- max
    g = r.groups[("NK", "MF")]
    assert g.fmax == pytest.approx(2 / 3)
    assert g.precision == pytest.approx(1.0)
    assert g.recall == pytest.approx(0.5)
    assert 0.6 < g.threshold <= 0.9
    assert g.n_proteins == 2


def test_known_annotations_are_excluded_from_truth_and_predictions_for_PK():
    known = annots([("K", "M1"), ("K", "B1"), ("K", "C1")])
    truth = annots([("K", "M2"), ("K", "B1"), ("K", "C1")])  # new: M2 (weight 2 once M1 is known)
    # M1 is known, so predicting it is neither right nor wrong; M3 is wrong.
    p = preds([("K", "M1", 0.9), ("K", "M3", 0.5)])
    g = evaluate(p, truth, known, IA, GRAPH).groups[("PK", "MF")]
    # tau<=0.5: predicted weight {M3}=3, tp 0 -> F=0.  tau>0.5: nothing left to count -> skipped.
    assert g.fmax == 0.0
    assert g.n_proteins == 1


def test_remove_known_false_keeps_known_in_truth_and_predictions_but_groups_still_follow_known():
    known = annots([("K", "M1"), ("K", "B1"), ("K", "C1")])
    truth = annots([("K", "M2"), ("K", "B1"), ("K", "C1")])  # M2 implies M1, so MF truth = {M1, M2}
    p = preds([("K", "M1", 0.9), ("K", "M3", 0.5)])
    g = evaluate(p, truth, known, IA, GRAPH, remove_known=False).groups[("PK", "MF")]
    # known kept: predicting M1 (weight 1) is right, M3 (weight 3) wrong, truth weight 1 + 2 = 3.
    # tau<=0.5: P = 1/4, R = 1/3, F = 2/7; tau in (0.5, 0.9]: P = 1, R = 1/3, F = 0.5  <- max
    assert g.fmax == pytest.approx(0.5)
    assert g.n_proteins == 1
    # default still removes known: same input scores 0.0 (see the test above)
    assert evaluate(p, truth, known, IA, GRAPH).groups[("PK", "MF")].fmax == 0.0


def test_LK_is_known_in_another_aspect_only_and_protein_with_two_known_aspects_is_not_PK_or_LK_for_them():
    known = annots([("L", "B1")])
    truth = annots([("L", "B1"), ("L", "M2")])
    p = preds([("L", "M3", 0.9), ("L", "M2", 0.4)])
    r = evaluate(p, truth, known, IA, GRAPH)
    g = r.groups[("LK", "MF")]
    # tau<=0.4: pred {M1,M2,M3}=6, tp 3 -> P=.5 R=1 F=2/3; tau>0.4: {M3} tp 0 -> 0
    assert g.fmax == pytest.approx(2 / 3)
    # BP has nothing new after excluding the known B1: not evaluated
    assert r.groups[("LK", "BP")].n_proteins == 0
    # Known in MF and BP only: new CC is LK, new MF is in no group (neither NK, LK nor PK).
    known2 = annots([("X", "M1"), ("X", "B1")])
    truth2 = annots([("X", "M1"), ("X", "B1"), ("X", "M2"), ("X", "C2")])
    r2 = evaluate(preds([("X", "C2", 0.5), ("X", "M2", 0.5)]), truth2, known2, IA, GRAPH)
    assert r2.groups[("LK", "CC")].fmax == pytest.approx(1.0)
    assert all(r2.groups[(k, "MF")].n_proteins == 0 for k in ("NK", "LK", "PK"))


def _all_groups_case():
    truths, knowns, preds_rows = [], [], []

    def add(name, known_terms, new_term, predicted):
        for t in known_terms:
            knowns.append((name, t))
            truths.append((name, t))
        truths.append((name, new_term))
        preds_rows.extend((name, t, 0.9) for t in predicted)

    # NK (no known): MF perfect=1, BP wrong=0, CC half-wrong=2/3
    add("nk_mf", [], "M2", ["M2"])
    add("nk_bp", [], "B2", ["B3"])
    add("nk_cc", [], "C2", ["C2", "C3"])
    # LK (known in another aspect): 1, 1, 2/3
    add("lk_mf", ["B1"], "M3", ["M3"])
    add("lk_bp", ["C1"], "B3", ["B3"])
    add("lk_cc", ["M1"], "C3", ["C3", "C2"])
    # PK (known in all, new X2 has weight 2): 1, 4/7, 0
    for aspect, predicted in (("M", ["M2"]), ("B", ["B2", "B3"]), ("C", ["C3"])):
        add(f"pk_{aspect.lower()}", ["M1", "B1", "C1"], f"{aspect}2", predicted)
    return preds(preds_rows), annots(truths), annots(knowns)


def test_each_aspect_by_knowledge_group_and_final_score():
    p, truth, known = _all_groups_case()
    r = evaluate(p, truth, known, IA, GRAPH)
    expected = {
        ("NK", "MF"): 1.0, ("NK", "BP"): 0.0, ("NK", "CC"): 2 / 3,
        ("LK", "MF"): 1.0, ("LK", "BP"): 1.0, ("LK", "CC"): 2 / 3,
        ("PK", "MF"): 1.0, ("PK", "BP"): 4 / 7, ("PK", "CC"): 0.0,
    }
    for key, value in expected.items():
        assert r.groups[key].fmax == pytest.approx(value), key
        assert r.groups[key].n_proteins == 1
    assert r.knowledge["NK"] == pytest.approx(5 / 9)
    assert r.knowledge["LK"] == pytest.approx(8 / 9)
    assert r.knowledge["PK"] == pytest.approx(11 / 21)
    assert r.final == pytest.approx(124 / 189)


def test_final_is_nan_when_any_knowledge_group_is_empty_and_names_the_missing_groups():
    truth = annots([("P1", "M2")])
    r = evaluate(preds([("P1", "M2", 0.5)]), truth, NO_KNOWN, IA, GRAPH)
    empty = r.groups[("LK", "BP")]
    assert math.isnan(empty.fmax) and empty.n_proteins == 0
    assert r.groups[("NK", "MF")].fmax == pytest.approx(1.0)
    assert r.knowledge["NK"] == pytest.approx(1.0)  # NK is evaluated in MF only; empty Aspects are not averaged
    assert math.isnan(r.knowledge["LK"]) and math.isnan(r.knowledge["PK"])
    assert math.isnan(r.final)  # NOT 1.0: missing groups are not skipped
    assert r.missing_groups == ("LK", "PK")
    assert "LK" in r.final_reason and "PK" in r.final_reason and "NK" not in r.final_reason


def test_final_has_no_reason_when_all_groups_are_present():
    p, truth, known = _all_groups_case()
    r = evaluate(p, truth, known, IA, GRAPH)
    assert r.missing_groups == () and r.final_reason == ""


def test_everything_empty_gives_nan_final_without_error():
    r = evaluate(preds([]), annots([]), NO_KNOWN, IA, GRAPH)
    assert math.isnan(r.final)
    assert r.missing_groups == ("NK", "LK", "PK")
    assert all(g.n_proteins == 0 for g in r.groups.values())


def test_group_with_proteins_but_no_prediction_scores_zero_and_group_without_proteins_is_nan():
    r = evaluate(preds([]), annots([("P1", "M2")]), NO_KNOWN, IA, GRAPH)
    assert r.groups[("NK", "MF")].fmax == 0.0 and r.groups[("NK", "MF")].n_proteins == 1
    assert math.isnan(r.groups[("NK", "BP")].fmax) and r.groups[("NK", "BP")].n_proteins == 0
    assert r.knowledge["NK"] == 0.0
    assert math.isnan(r.final)  # LK and PK have no proteins


def test_predictions_for_unevaluated_proteins_and_invalid_terms_are_ignored_and_roots_weigh_nothing():
    truth = annots([("P1", "M2")])
    p = preds([("P1", "M2", 0.5), ("OTHER", "M3", 0.9), ("P1", "GO:BAD", 0.9), ("P1", "M0", 0.9)])
    g = evaluate(p, truth, NO_KNOWN, IA, GRAPH).groups[("NK", "MF")]
    assert g.fmax == pytest.approx(1.0) and g.n_proteins == 1


def test_scores_are_compared_with_greater_or_equal_on_the_threshold_grid():
    assert DEFAULT_THRESHOLDS[0] == pytest.approx(0.01) and DEFAULT_THRESHOLDS[-1] == 1.0
    truth = annots([("P1", "M2")])
    # wrong term at exactly 0.30, right term at 0.29: at tau=0.30 only the wrong one counts
    p = preds([("P1", "M3", 0.3), ("P1", "M2", 0.29)])
    g = evaluate(p, truth, NO_KNOWN, IA, GRAPH).groups[("NK", "MF")]
    # tau<=0.29: pred {M3,M1,M2}=6, tp3 -> P=.5,R=1,F=2/3; 0.29<tau<=0.30: pred {M3} tp0 -> 0
    assert g.fmax == pytest.approx(2 / 3)
    assert g.threshold <= 0.29 + 1e-9


def test_fast_enough_for_validation_scale():
    rng = np.random.default_rng(0)
    per_aspect = 13_334
    parents, aspects = {}, {}
    for a, aspect in enumerate(("BP", "CC", "MF")):
        ids = [f"G{a}_{i}" for i in range(per_aspect)]
        for i, t in enumerate(ids):
            parents[t] = frozenset() if i == 0 else frozenset({ids[int(rng.integers(0, i))]})
            aspects[t] = aspect
    graph = GoGraph(parents, aspects)
    ia = {t: float(rng.uniform(0, 5)) for t in parents}
    n_prot = 16_000
    names = np.array([f"P{i}" for i in range(n_prot)])
    all_terms = np.array(list(parents))
    truth = pd.DataFrame({"protein": np.repeat(names, 3),
                          "term": all_terms[rng.integers(0, len(all_terms), size=n_prot * 3)]})
    pr = pd.DataFrame({"protein": np.repeat(names, 100),
                       "term": all_terms[rng.integers(0, len(all_terms), size=n_prot * 100)],
                       "score": rng.uniform(0.001, 1, size=n_prot * 100).round(3)})
    start = time.time()
    r = evaluate(pr, truth, NO_KNOWN, ia, graph)
    assert time.time() - start < 120
    assert 0 <= r.knowledge["NK"] <= 1
