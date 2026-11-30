"""Behaviour of the blending rule (seam: blend(homology, mlp_frames, weights) -> predictions)."""
import pandas as pd
import pytest

from cafa6.ensemble.blend import AspectWeights, blend


def frame(rows):
    return pd.DataFrame(rows, columns=["protein", "term", "confidence"])


def conf(df):
    return {(r.protein, r.term): r.confidence for r in df.itertuples()}


def test_hit_protein_gets_weighted_sum_over_the_union_of_terms():
    h = frame([("P1", "A", 0.8), ("P1", "B", 0.4)])
    m = frame([("P1", "A", 0.4), ("P1", "C", 0.2)])
    out = conf(blend(h, {"esm2": m}, AspectWeights(homology=0.5, mlp={"esm2": 0.5})))
    assert out == pytest.approx({("P1", "A"): 0.6, ("P1", "B"): 0.2, ("P1", "C"): 0.1})


def test_protein_without_homology_hit_relies_on_the_mlp_alone():
    h = frame([("P1", "A", 0.8)])
    m = frame([("P1", "A", 0.4), ("P2", "A", 0.4), ("P2", "C", 0.2)])
    out = conf(blend(h, {"esm2": m}, AspectWeights(homology=0.7, mlp={"esm2": 0.3})))
    assert out[("P2", "A")] == pytest.approx(0.4)  # not shrunk by the missing homology weight
    assert out[("P2", "C")] == pytest.approx(0.2)
    assert out[("P1", "A")] == pytest.approx(0.7 * 0.8 + 0.3 * 0.4)


def test_two_mlps_are_mixed_with_their_weights_and_renormalised_without_hit():
    h = frame([])
    a = frame([("P2", "A", 0.8)])
    b = frame([("P2", "A", 0.2), ("P2", "B", 0.6)])
    out = conf(blend(h, {"a": a, "b": b}, AspectWeights(homology=0.5, mlp={"a": 0.25, "b": 0.25})))
    assert out == pytest.approx({("P2", "A"): 0.5, ("P2", "B"): 0.3})


def test_homology_only_weight_gives_no_rows_for_proteins_without_hit_and_stays_in_unit_interval():
    h = frame([("P1", "A", 1.0)])
    m = frame([("P1", "A", 1.0), ("P2", "A", 0.9)])
    out = blend(h, {"esm2": m}, AspectWeights(homology=1.0, mlp={"esm2": 0.0}))
    assert conf(out) == pytest.approx({("P1", "A"): 1.0})
    assert out["confidence"].between(0, 1).all()


def test_blend_is_deterministic_and_sorted():
    h = frame([("P2", "B", 0.3), ("P1", "A", 0.9)])
    m = frame([("P1", "B", 0.5), ("P2", "A", 0.1)])
    w = AspectWeights(homology=0.4, mlp={"m": 0.6})
    a, b = blend(h, {"m": m}, w), blend(h.iloc[::-1], {"m": m.iloc[::-1]}, w)
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        AspectWeights(homology=-0.1, mlp={"m": 1.1})
    with pytest.raises(ValueError):
        AspectWeights(homology=0.0, mlp={"m": 0.0})
