"""Cross-check of cafa6.metric.evaluate against the official CAFA-evaluator (`cafaeval`).

Reference: BioComputingUP/CAFA-evaluator at the pinned commit PINNED_SHA (v1.3.0, 2026-01-19).  The
source is cached in artifacts/cafaeval/<sha>/src (pure Python; put on sys.path, no install needed).
That version has NO known-annotation / PK support, so for LK and PK the harness reuses cafaeval's own
parser, propagation and confusion-matrix code and applies the known-term removal on its matrices
(see docs/research/cafaeval-cross-check.md for every difference and how it is handled).

Agreement tolerance: ATOL on Weighted F-max (only float summation order differs).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph, load_annotations
from cafa6.metric import DEFAULT_THRESHOLDS, evaluate, load_ia

PINNED_SHA = "d09ba823b15d4e8a57cd1311c73e5fec3ef1c035"
ATOL = 1e-9
UP_GRID = np.arange(0.01, 1, 0.01)  # cafaeval's grid: 0.01 .. 0.99 (99 values, no 1.00)
CACHE = Path(os.environ.get("CAFAEVAL_CACHE", "/workspace/artifacts/cafaeval")) / PINNED_SHA / "src"
NS = {"MF": "molecular_function", "BP": "biological_process", "CC": "cellular_component"}
ASPECTS = ("MF", "BP", "CC")
GROUPS = ("NK", "LK", "PK")
REAL_OBO = Path("/workspace/Data/Train/go-basic.obo")
REAL_IA = Path("/workspace/Data/IA.tsv")
REAL_TERMS = Path("/workspace/Data/Train/train_terms.tsv")


@pytest.fixture(scope="session")
def up():
    """The pinned cafaeval modules, or skip with a clear message when the cache is missing."""
    if not (CACHE / "cafaeval" / "evaluation.py").exists():
        pytest.skip(f"pinned cafaeval source not cached at {CACHE} (fetch BioComputingUP/CAFA-evaluator "
                    f"@{PINNED_SHA}: copy its src/ there)")
    sys.path.insert(0, str(CACHE))
    import cafaeval.evaluation as evaluation
    import cafaeval.graph as graph
    import cafaeval.parser as parser
    assert Path(evaluation.__file__).is_relative_to(CACHE)
    return type("Up", (), {"evaluation": evaluation, "graph": graph, "parser": parser})


# ---------------------------------------------------------------- synthetic ontology
def toy_obo(path: Path) -> Path:
    """Per letter X in M/B/C: X0 root <- X1 <- X2; X0 <- X3; X4 is_a X2 and X3; X5 part_of X1;
    X6 obsolete."""
    lines = ["format-version: 1.2", ""]
    for letter, ns in (("M", "molecular_function"), ("B", "biological_process"), ("C", "cellular_component")):
        for i, rels in enumerate([[], ["is_a: {X}0"], ["is_a: {X}1"], ["is_a: {X}0"],
                                  ["is_a: {X}2", "is_a: {X}3"], ["relationship: part_of {X}1"], []]):
            lines += ["[Term]", f"id: {letter}{i}", f"name: t{letter}{i}", f"namespace: {ns}"]
            lines += [r.format(X=letter) for r in rels]
            if i == 6:
                lines.append("is_obsolete: true")
            lines.append("")
    path.write_text("\n".join(lines))
    return path


TOY_IA = {0: 0.0, 1: 1.0, 2: 2.0, 3: 3.0, 4: 2.5, 5: 0.5, 6: 4.0}


def toy_ia_file(path: Path) -> Path:
    path.write_text("".join(f"{x}{i}\t{w}\n" for x in "MBC" for i, w in TOY_IA.items()))
    return path


@pytest.fixture()
def toy(tmp_path):
    obo, ia = toy_obo(tmp_path / "toy.obo"), toy_ia_file(tmp_path / "toy_ia.tsv")
    return obo, ia, GoGraph.from_obo(obo), load_ia(ia)


# ---------------------------------------------------------------- harness around cafaeval
def _write(path: Path, rows) -> Path:
    path.write_text("".join("\t".join(str(c) for c in r) + "\n" for r in rows))
    return path


def group_proteins(known: pd.DataFrame, proteins, graph: GoGraph) -> dict:
    """(group, aspect) -> proteins, using the same convention as cafa6.metric (known annotations)."""
    seen = {p: set() for p in proteins}
    for p, t in zip(known["protein"], known["term"]):
        if p in seen and t in graph:
            seen[p].add(graph.aspect(t))
    out = {}
    for a in ASPECTS:
        for p, s in seen.items():
            g = "NK" if not s else ("PK" if len(s) == 3 else ("LK" if a not in s else None))
            if g:
                out.setdefault((g, a), []).append(p)
    return out


def upstream_scores(up, work: Path, obo, ia_file, graph, truth, known, pred, grid=UP_GRID):
    """(group, aspect) -> {"f_w", "f_micro_w", "n"} from cafaeval, known terms removed on its matrices."""
    work.mkdir(exist_ok=True)
    onts = up.parser.obo_parser(str(obo), ("is_a", "part_of"), str(ia_file), True)
    proteins = sorted(set(truth["protein"]))
    out = {}
    for (g, a), plist in group_proteins(known, proteins, graph).items():
        ns, keep = NS[a], set(plist)
        sub = lambda df: [tuple(r) for r in df.loc[df["protein"].isin(keep), df.columns].itertuples(index=False)]
        gts = up.parser.gt_parser(_write(work / "t.tsv", sub(truth[["protein", "term"]])), onts)
        kgs = up.parser.gt_parser(_write(work / "k.tsv", sub(known[["protein", "term"]])), onts)
        if ns not in gts:
            out[(g, a)] = {"f_w": float("nan"), "f_micro_w": float("nan"), "n": 0}
            continue
        gt, ia = gts[ns], onts[ns].ia
        m = gt.matrix.copy()
        kmask = np.zeros_like(m)
        if ns in kgs:
            for p, i in gt.ids.items():
                if p in kgs[ns].ids:
                    kmask[i] = kgs[ns].matrix[kgs[ns].ids[p]]
        m &= ~kmask
        rows = np.flatnonzero((m * ia).sum(axis=1) > 0)  # evaluable: new truth with IA > 0
        if len(rows) == 0:
            out[(g, a)] = {"f_w": float("nan"), "f_micro_w": float("nan"), "n": 0}
            continue
        row_of = {i: r for r, i in enumerate(rows)}
        ids = {p: row_of[i] for p, i in gt.ids.items() if i in row_of}
        gt_new = up.graph.GroundTruth(ids, m[rows], ns)
        kmask = kmask[rows]
        preds = up.parser.pred_parser(_write(work / "p.tsv", sub(pred)), onts, {ns: gt_new}, "max")
        if ns not in preds:
            out[(g, a)] = {"f_w": 0.0, "f_micro_w": 0.0, "n": len(rows)}
            continue
        preds[ns].matrix[kmask] = 0.0  # known terms are not predictions
        df = up.evaluation.evaluate_prediction(preds, {ns: gt_new}, onts, grid, "cafa", 1)
        df = df[df["cov_w"] > 0]
        out[(g, a)] = {"f_w": float(df["f_w"].max()) if len(df) else 0.0,
                       "f_micro_w": float(df["f_micro_w"].max()) if len(df) else 0.0, "n": len(rows)}
    return out


def make_case(annotations: pd.DataFrame, graph: GoGraph, seed: int, n_per_mode: int):
    """Deterministic (truth, known, pred): n_per_mode proteins each in NK, LK and PK style."""
    rng = np.random.default_rng(seed)
    ann = annotations[annotations["term"].isin(graph.terms)].drop_duplicates(["protein", "term"]).copy()
    ann["aspect"] = [graph.aspect(t) for t in ann["term"]]
    n_asp = ann.groupby("protein")["aspect"].nunique()
    by_prot = {p: d for p, d in ann.groupby("protein")}
    all_terms = np.array(sorted(ann["term"].unique()))
    chosen = {"NK": list(n_asp.index), "LK": list(n_asp.index[n_asp >= 2]), "PK": list(n_asp.index[n_asp == 3])}
    used, truth_rows, known_rows, pred_rows = set(), [], [], []
    for mode in GROUPS:
        pool = sorted(set(chosen[mode]) - used)
        picks = rng.choice(pool, size=min(n_per_mode, len(pool)), replace=False)
        for p in picks:
            used.add(p)
            d = by_prot[p]
            truth_rows += list(zip(d["protein"], d["term"]))
            if mode == "LK":
                a_known = rng.choice(sorted(set(d["aspect"])))
                k = d[d["aspect"] == a_known]
            elif mode == "PK":
                parts = []
                for _, da in d.groupby("aspect"):
                    take = rng.random(len(da)) < 0.5
                    take[rng.integers(len(da))] = True  # at least one known term per Aspect
                    parts.append(da[take])
                k = pd.concat(parts)
            else:
                k = d.iloc[0:0]
            known_rows += list(zip(k["protein"], k["term"]))
            # prediction: most true terms with noisy scores, a few decoys, and known terms copied
            for t in d["term"]:
                if rng.random() < 0.7:
                    pred_rows.append((p, t, round(float(np.clip(rng.normal(0.6, 0.25), 0.001, 1.0)), 3)))
            for t in rng.choice(all_terms, size=6):
                pred_rows.append((p, t, round(float(rng.uniform(0.001, 0.8)), 3)))
            for t in k["term"]:
                pred_rows.append((p, t, 0.95))
    truth = pd.DataFrame(truth_rows, columns=["protein", "term"])
    known = pd.DataFrame(known_rows, columns=["protein", "term"])
    pred = pd.DataFrame(pred_rows, columns=["protein", "term", "score"])
    pred = pred.groupby(["protein", "term"], as_index=False)["score"].max()
    return truth, known, pred


def toy_annotations(graph: GoGraph, seed=3, n=90) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        for x in "MBC":
            if rng.random() < 0.9:
                for t in rng.choice([f"{x}{j}" for j in range(1, 7)], size=rng.integers(1, 4), replace=False):
                    rows.append((f"P{i:03d}", t))
    return pd.DataFrame(rows, columns=["protein", "term"])


def compare(up, work, obo, ia_file, graph, ia, truth, known, pred):
    macro = evaluate(pred, truth, known, ia, graph, thresholds=UP_GRID)
    micro = evaluate(pred, truth, known, ia, graph, thresholds=UP_GRID, averaging="micro")
    ref = upstream_scores(up, work, obo, ia_file, graph, truth, known, pred)
    report = {}
    for (g, a), r in sorted(ref.items()):
        ours = macro.groups[(g, a)]
        report[(g, a)] = (ours.fmax, r["f_w"], micro.groups[(g, a)].fmax, r["f_micro_w"], ours.n_proteins, r["n"])
    return report


def assert_agree(report):
    assert len(report) == 9, report.keys()
    for (g, a), (m, m_up, mi, mi_up, n, n_up) in report.items():
        assert n == n_up, (g, a, n, n_up)
        for ours, theirs, what in ((m, m_up, "macro"), (mi, mi_up, "micro")):
            assert (np.isnan(ours) and np.isnan(theirs)) or abs(ours - theirs) <= ATOL, (g, a, what, ours, theirs)


# ---------------------------------------------------------------- tests
def test_pinned_cafaeval_cache_matches_pin(up):
    assert (CACHE.parent.name) == PINNED_SHA
    assert "1.3.0" in (CACHE.parent / "pyproject.toml").read_text()


def test_agreement_on_synthetic_ontology_all_groups(up, toy, tmp_path):
    obo, ia_file, graph, ia = toy
    truth, known, pred = make_case(toy_annotations(graph), graph, seed=7, n_per_mode=30)
    report = compare(up, tmp_path / "w", obo, ia_file, graph, ia, truth, known, pred)
    assert_agree(report)
    assert all(v[5] > 0 for v in report.values()), "every group should hold proteins"
    assert any(0 < v[0] < 1 for v in report.values())


@pytest.mark.skipif(not (REAL_OBO.exists() and REAL_IA.exists() and REAL_TERMS.exists()), reason="Data/ not mounted")
def test_agreement_on_real_go_and_ia_all_groups(up, tmp_path, capsys):
    graph, ia = GoGraph.from_obo(REAL_OBO), load_ia(REAL_IA)
    ann = load_annotations(REAL_TERMS)[["protein", "term"]]
    keep = sorted(ann["protein"].unique())[::97][:2500]  # deterministic thinning, then sampled in make_case
    truth, known, pred = make_case(ann[ann["protein"].isin(keep)], graph, seed=11, n_per_mode=40)
    report = compare(up, tmp_path / "w", REAL_OBO, REAL_IA, graph, ia, truth, known, pred)
    with capsys.disabled():
        print("\nreal GO/IA cross-check: group aspect | ours macro | cafaeval f_w | ours micro | cafaeval f_micro_w | n")
        for (g, a), v in sorted(report.items()):
            print(f"  {g} {a}  {v[0]:.12f} {v[1]:.12f}  {v[2]:.12f} {v[3]:.12f}  {v[4]}")
        print("  max |diff| =", max(max(abs(v[0] - v[1]), abs(v[2] - v[3])) for v in report.values()
                                    if not np.isnan(v[0])))
    assert_agree(report)


def test_stock_cafa_eval_end_to_end_matches_for_no_knowledge(up, toy, tmp_path):
    """The unmodified tool entry point `cafa_eval` equals ours on NK-style data (truth = all new)."""
    obo, ia_file, graph, ia = toy
    truth, _, pred = make_case(toy_annotations(graph, n=60), graph, seed=5, n_per_mode=40)
    empty = pd.DataFrame(columns=["protein", "term"])
    ours = evaluate(pred, truth, empty, ia, graph, thresholds=UP_GRID)
    (tmp_path / "preds").mkdir()
    # keep only proteins with positive-IA truth in the Aspect (see difference D5), per Aspect
    assert all(ours.groups[("NK", a)].n_proteins > 0 for a in ASPECTS)
    keep_rows = [(p, t) for p, t in zip(truth["protein"], truth["term"])
                 if t in graph and ia.get(t, 0) > 0]
    evaluable = {(p, graph.aspect(t)) for p, t in keep_rows}
    gt_rows = [(p, t) for p, t in zip(truth["protein"], truth["term"])
               if t in graph and (p, graph.aspect(t)) in evaluable]
    _write(tmp_path / "gt.tsv", gt_rows)
    _write(tmp_path / "preds" / "pred.tsv", list(pred[["protein", "term", "score"]].itertuples(index=False)))
    _, best = up.evaluation.cafa_eval(str(tmp_path / "toy.obo"), str(tmp_path / "preds"), str(tmp_path / "gt.tsv"),
                                      ia=str(tmp_path / "toy_ia.tsv"), th_step=0.01, n_cpu=1)
    for a in ASPECTS:
        row = best["f_w"].xs(NS[a], level="ns").iloc[0]
        assert abs(row["f_w"] - ours.groups[("NK", a)].fmax) <= ATOL, a
        row = best["f_micro_w"].xs(NS[a], level="ns").iloc[0]
        micro = evaluate(pred, truth, pd.DataFrame(columns=["protein", "term"]), ia, graph,
                         thresholds=UP_GRID, averaging="micro")
        assert abs(row["f_micro_w"] - micro.groups[("NK", a)].fmax) <= ATOL, a


# ---------------------------------------------------------------- documented differences (hand examples)
def _upstream_f(up, tmp_path, obo, ia_file, gt_rows, pred_rows, key="f_w"):
    (tmp_path / "preds").mkdir(exist_ok=True)
    _write(tmp_path / "gt.tsv", gt_rows)
    _write(tmp_path / "preds" / "pred.tsv", pred_rows)
    _, best = up.evaluation.cafa_eval(str(obo), str(tmp_path / "preds"), str(tmp_path / "gt.tsv"),
                                      ia=str(ia_file), th_step=0.01, n_cpu=1)
    return float(best[key].xs("molecular_function", level="ns").iloc[0][key])


def test_difference_threshold_grid_has_no_1_00(up, toy, tmp_path):
    """D2: cafaeval stops at 0.99; ours (default grid) also tries 1.00."""
    obo, ia_file, graph, ia = toy
    gt = [("P1", "M3")]
    pr = [("P1", "M3", 1.0), ("P1", "M2", 0.99)]
    # tau<=0.99 predicts M3, M2, M1 (weight 6, tp 3): F = 2/3.  Only tau=1.00 leaves M3 alone: F = 1.
    assert _upstream_f(up, tmp_path, obo, ia_file, gt, pr) == pytest.approx(2 / 3)
    t, p = pd.DataFrame(gt, columns=["protein", "term"]), pd.DataFrame(pr, columns=["protein", "term", "score"])
    none = pd.DataFrame(columns=["protein", "term"])
    assert evaluate(p, t, none, ia, graph, thresholds=UP_GRID).groups[("NK", "MF")].fmax == pytest.approx(2 / 3)
    assert evaluate(p, t, none, ia, graph).groups[("NK", "MF")].fmax == pytest.approx(1.0)
    assert len(DEFAULT_THRESHOLDS) == 100 and len(UP_GRID) == 99


def test_difference_known_terms_are_not_removed_by_cafaeval(up, toy, tmp_path):
    """D1: stock cafaeval has no `known`; a copied known label scores 0.5 there and 0 for us (PK)."""
    obo, ia_file, graph, ia = toy
    truth = pd.DataFrame([("P1", "M2"), ("P1", "B1"), ("P1", "C1")], columns=["protein", "term"])
    known = pd.DataFrame([("P1", "M1"), ("P1", "B1"), ("P1", "C1")], columns=["protein", "term"])
    pred = pd.DataFrame([("P1", "M1", 0.9)], columns=["protein", "term", "score"])
    # stock: truth M0,M1,M2; prediction M1 (+M0): P = 1, R = 1/3 -> F = 0.5
    assert _upstream_f(up, tmp_path, obo, ia_file, [("P1", "M2")], [("P1", "M1", 0.9)]) == pytest.approx(0.5)
    r = evaluate(pred, truth, known, ia, graph, thresholds=UP_GRID)
    assert r.groups[("PK", "MF")].n_proteins == 1  # M2 is new
    assert r.groups[("PK", "MF")].fmax == pytest.approx(0.0)  # predicting only what is known earns nothing


def test_difference_protein_with_only_zero_ia_truth_counts_in_cafaeval_recall(up, toy, tmp_path):
    """D5: cafaeval keeps a protein whose truth weighs 0 (recall 0); we skip it (recall undefined)."""
    obo, ia_file, graph, ia = toy
    gt = [("P1", "M3"), ("P2", "M0")]  # M0 is a root, IA 0
    pr = [("P1", "M3", 0.9)]
    assert _upstream_f(up, tmp_path, obo, ia_file, gt, pr) == pytest.approx(2 * 1 * 0.5 / 1.5)
    t, p = pd.DataFrame(gt, columns=["protein", "term"]), pd.DataFrame(pr, columns=["protein", "term", "score"])
    r = evaluate(p, t, pd.DataFrame(columns=["protein", "term"]), ia, graph, thresholds=UP_GRID)
    assert r.groups[("NK", "MF")].n_proteins == 1
    assert r.groups[("NK", "MF")].fmax == pytest.approx(1.0)


def test_difference_micro_vs_macro_numbers(up, toy, tmp_path):
    """D3: the two averagings differ; both are reproduced (macro = default, micro = option)."""
    obo, ia_file, graph, ia = toy
    gt = [("P1", "M2"), ("P2", "M2")]
    pr = [("P1", "M2", .9), ("P2", "M2", .9), ("P2", "M3", .9)]
    assert _upstream_f(up, tmp_path, obo, ia_file, gt, pr, "f_w") == pytest.approx(2 * .75 / 1.75)
    assert _upstream_f(up, tmp_path, obo, ia_file, gt, pr, "f_micro_w") == pytest.approx(0.8)


def test_upstream_grid_float_quirk_is_documented():
    """D2b: arange(0.01, 1, 0.01) is not k/100 exactly; a score of 0.07 may fall just below tau."""
    off = [k + 1 for k, v in enumerate(UP_GRID) if v != (k + 1) / 100]
    assert off, "expected at least one grid point that differs from k/100 on this platform"
    # Passing UP_GRID to `evaluate` makes both tools use the identical floats, so no disagreement.
