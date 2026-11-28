"""Prediction propagation and the per-protein term limit, via the public interface."""
import numpy as np
import pandas as pd
import pytest

from cafa6.data import GoGraph
from cafa6.postprocess import PostprocessConfig, postprocess

ROOT, A, B, C, D, E = "GO:0008150", "GO:0000001", "GO:0000002", "GO:0000003", "GO:0000004", "GO:0000005"


def make_graph(parents: dict[str, set[str]]) -> GoGraph:
    terms = set(parents) | {p for ps in parents.values() for p in ps}
    full = {t: frozenset(parents.get(t, ())) for t in terms}
    return GoGraph(full, {t: "BP" for t in terms})


# ROOT <- A <- C <- D ; ROOT <- B <- D (D has two parents) ; ROOT <- E
GRAPH = make_graph({A: {ROOT}, B: {ROOT}, C: {A}, D: {C, B}, E: {ROOT}})


def preds(rows):
    return pd.DataFrame(rows, columns=["protein", "term", "confidence"])


def as_dict(df, protein):
    sub = df[df.protein == protein]
    return dict(zip(sub.term, sub.confidence))


def test_ancestor_gets_max_of_own_and_descendant_confidence():
    raw = preds([("P1", D, 0.9), ("P1", C, 0.3), ("P1", B, 0.95)])
    out = as_dict(postprocess(raw, GRAPH), "P1")
    assert out == {D: 0.9, C: 0.9, A: 0.9, B: 0.95, ROOT: 0.95}


def test_parent_at_least_child_for_every_protein():
    rng = np.random.default_rng(0)
    terms = [A, B, C, D, E]
    rows = [(f"P{i}", t, float(rng.uniform(0.01, 1))) for i in range(30) for t in rng.choice(terms, 3, replace=False)]
    out = postprocess(preds(rows), GRAPH)
    for protein, sub in out.groupby("protein"):
        conf = dict(zip(sub.term, sub.confidence))
        for t, c in conf.items():
            for anc in GRAPH.ancestors(t):
                assert conf[anc] >= c


# ---- limit measured after propagation -------------------------------------------------

def test_limit_is_applied_after_propagation_not_only_before():
    raw = preds([("P1", D, 0.9)])  # one raw term, five after propagation
    out = postprocess(raw, GRAPH, PostprocessConfig(max_terms=3))
    assert len(out) == 3


def test_limit_larger_than_propagated_set_changes_nothing():
    raw = preds([("P1", D, 0.9), ("P2", E, 0.4)])
    out = postprocess(raw, GRAPH, PostprocessConfig(max_terms=1500))
    assert as_dict(out, "P1") == {D: 0.9, C: 0.9, A: 0.9, B: 0.9, ROOT: 0.9}
    assert as_dict(out, "P2") == {E: 0.4, ROOT: 0.4}


# ---- ancestor policies ------------------------------------------------------------------

def test_default_policy_is_keep_ancestors():
    assert PostprocessConfig().ancestor_policy == "keep_ancestors"
    assert PostprocessConfig().max_terms == 1500


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError):
        PostprocessConfig(ancestor_policy="whatever")


def test_keep_ancestors_when_ancestors_alone_exceed_limit_drops_the_deep_term_not_its_ancestors():
    # D has 4 ancestors; with limit 3 the closure of D cannot fit: D and C are dropped.
    out = postprocess(preds([("P1", D, 0.9)]), GRAPH, PostprocessConfig(max_terms=3))
    assert set(out.term) == {ROOT, A, B}


def test_keep_ancestors_trims_low_confidence_terms_before_ancestors():
    raw = preds([("P1", D, 0.9), ("P1", E, 0.5)])
    out = postprocess(raw, GRAPH, PostprocessConfig(max_terms=5))
    assert set(out.term) == {D, C, A, B, ROOT}  # E (0.5) is the one trimmed


def test_drop_branch_drops_whole_branch_below_a_missing_ancestor():
    raw = preds([("P1", D, 0.9), ("P1", E, 0.5)])
    out = postprocess(raw, GRAPH, PostprocessConfig(max_terms=4, ancestor_policy="drop_branch"))
    # ties among 0.9 are broken by GO id, so ROOT is cut and every term below it goes too.
    assert len(out) == 0


def random_dag(rng, n):
    ids = [f"GO:{i:07d}" for i in range(1, n + 1)]
    parents = {ROOT: set()}
    for i, t in enumerate(ids):
        pool = [ROOT] + ids[:i]
        k = int(rng.integers(1, min(3, len(pool)) + 1))
        parents[t] = set(rng.choice(pool, k, replace=False).tolist())
    return make_graph(parents), ids


def random_predictions(rng, ids, n_proteins, per_protein):
    rows = []
    for i in range(n_proteins):
        for t in rng.choice(ids, per_protein, replace=False):
            rows.append((f"P{i:03d}", t, round(float(rng.uniform(0.05, 1)), 1)))  # coarse -> many ties
    return preds(rows)


def assert_no_orphans(out, graph):
    for _, sub in out.groupby("protein"):
        kept = set(sub.term)
        for t in kept:
            assert graph.ancestors(t) <= kept, f"orphan {t}"


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("limit", [1, 2, 5, 12, 40])
def test_default_policy_never_leaves_an_orphan_and_fills_the_limit(seed, limit):
    rng = np.random.default_rng(seed)
    graph, ids = random_dag(rng, 60)
    raw = random_predictions(rng, ids, 12, 8)
    full = postprocess(raw, graph, PostprocessConfig(max_terms=10_000))
    out = postprocess(raw, graph, PostprocessConfig(max_terms=limit))
    assert_no_orphans(out, graph)
    for protein, sub in out.groupby("protein"):
        n_full = (full.protein == protein).sum()
        assert len(sub) == min(limit, n_full)  # feasible: no slot wasted
        conf = dict(zip(sub.term, sub.confidence))
        for t, c in conf.items():
            assert all(conf[a] >= c for a in graph.ancestors(t))
        # what was dropped is never more confident than what was kept
        dropped = full[(full.protein == protein) & ~full.term.isin(sub.term)]
        if len(dropped):
            assert dropped.confidence.max() <= sub.confidence.min()


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("limit", [1, 3, 12, 40])
def test_drop_branch_never_leaves_an_orphan_and_respects_the_limit(seed, limit):
    rng = np.random.default_rng(seed)
    graph, ids = random_dag(rng, 60)
    raw = random_predictions(rng, ids, 12, 8)
    out = postprocess(raw, graph, PostprocessConfig(max_terms=limit, ancestor_policy="drop_branch"))
    assert_no_orphans(out, graph)
    assert all(len(sub) <= limit for _, sub in out.groupby("protein"))  # may be empty: whole branches dropped


# ---- determinism and input hygiene -----------------------------------------------------

def test_result_does_not_depend_on_row_order_or_chunking():
    rng = np.random.default_rng(1)
    graph, ids = random_dag(rng, 60)
    raw = random_predictions(rng, ids, 20, 8)
    cfg = PostprocessConfig(max_terms=7)
    ref = postprocess(raw, graph, cfg)
    shuffled = raw.sample(frac=1, random_state=3).reset_index(drop=True)
    pd.testing.assert_frame_equal(ref, postprocess(shuffled, graph, cfg))
    small_chunks = PostprocessConfig(max_terms=7, max_chunk_rows=10)
    pd.testing.assert_frame_equal(ref, postprocess(raw, graph, small_chunks))


def test_unknown_terms_and_zero_confidence_are_dropped_and_duplicates_keep_max():
    raw = preds([("P1", "GO:9999999", 0.8), ("P1", E, 0.0), ("P1", C, 0.2), ("P1", C, 0.6)])
    assert as_dict(postprocess(raw, GRAPH), "P1") == {C: 0.6, A: 0.6, ROOT: 0.6}


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 1.5])
def test_invalid_confidence_is_rejected(bad):
    with pytest.raises(ValueError):
        postprocess(preds([("P1", A, bad)]), GRAPH)


def test_empty_input_gives_empty_output_with_the_same_columns():
    out = postprocess(preds([]), GRAPH)
    assert list(out.columns) == ["protein", "term", "confidence"] and out.empty


def test_to_metric_frame_propagates_caps_rounds_and_renames_to_score():
    from cafa6.postprocess import to_metric_frame

    raw = preds([("p", D, 0.8004), ("p", E, 0.0004)])
    frame, dropped = to_metric_frame(raw, GRAPH, max_terms=1500, significant_figures=3)
    assert "confidence" not in frame and as_dict(frame.rename(columns={"score": "confidence"}), "p") == {
        D: 0.8, C: 0.8, A: 0.8, B: 0.8, ROOT: 0.8, E: 0.0004}  # 3 significant figures, no floor
    assert dropped == 0
    capped, dropped = to_metric_frame(raw, GRAPH, max_terms=2)
    assert dropped > 0 and len(capped) <= 2


@pytest.mark.parametrize("raw, expected", [
    (0.12449, 0.124), (0.0123456, 0.0123), (0.000123456, 0.000123), (0.0004, 0.0004),
    (0.00099996, 0.001), (0.9996, 1.0), (1.0, 1.0), (0.5, 0.5), (3.14159e-9, 3.14e-9),
])
def test_round_significant_keeps_three_significant_figures(raw, expected):
    from cafa6.postprocess import round_significant

    assert round_significant(np.array([raw]), 3)[0] == expected


def test_round_significant_is_monotone_and_never_zero():
    from cafa6.postprocess import round_significant

    x = np.sort(np.random.default_rng(0).random(200_000) ** np.random.default_rng(1).integers(1, 40, 200_000))
    x = x[x > 0]
    r = round_significant(x, 3)
    assert (np.diff(r) >= 0).all() and (r > 0).all() and (r <= 1).all()


def test_format_plain_matches_round_significant_and_never_uses_exponents():
    from decimal import Decimal

    from cafa6.postprocess import format_plain, round_significant

    rng = np.random.default_rng(3)
    x = np.concatenate([rng.random(20_000) ** rng.integers(1, 40, 20_000), [1.0, 0.001, 0.01, 0.1, 0.0999996, 1e-299]])
    x = x[x > 0]
    text, rounded = format_plain(x, 3), round_significant(x, 3)
    for t, r, raw in zip(text.tolist(), rounded.tolist(), x.tolist()):
        assert "e" not in t and "E" not in t and float(t) == r and 0 < r <= 1
        assert len(Decimal(t).normalize().as_tuple().digits) <= 3
        assert float(f"{raw:.2e}") == r


@pytest.mark.parametrize("bad", [0.0, -0.1, 1.5, float("nan"), float("inf")])
def test_round_significant_rejects_values_outside_zero_one(bad):
    from cafa6.postprocess import round_significant

    with pytest.raises(ValueError):
        round_significant(np.array([0.5, bad]), 3)
