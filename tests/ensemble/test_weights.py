"""Weight selection on a selector fold (seam: select_weights(score_fn, mlp_names))."""
import pytest

from cafa6.ensemble.blend import AspectWeights
from cafa6.ensemble.weights import select_weights


def peaked(target_h, target_share):
    """Score peaked at a known weight setting (independent of the search code)."""
    def score(w: AspectWeights) -> float:
        total_mlp = sum(w.mlp.values())
        share = w.mlp["a"] / total_mlp if total_mlp > 0 else 0.5
        return -(w.homology - target_h) ** 2 - (share - target_share) ** 2
    return score


def test_selects_homology_weight_and_mlp_split_that_maximise_the_selector_score():
    w = select_weights(peaked(0.4, 0.75), ["a", "b"])
    assert w.homology == pytest.approx(0.4)
    assert w.mlp["a"] == pytest.approx(0.6 * 0.75)
    assert w.mlp["b"] == pytest.approx(0.6 * 0.25)
    assert w.homology + sum(w.mlp.values()) == pytest.approx(1.0)


def test_single_mlp_searches_homology_weight_only():
    w = select_weights(lambda w: -abs(w.homology - 0.7), ["a"])
    assert w.homology == pytest.approx(0.7) and w.mlp == {"a": pytest.approx(0.3)}


def test_ties_are_broken_deterministically_towards_the_smaller_homology_weight():
    w1 = select_weights(lambda w: 1.0, ["a"])
    w2 = select_weights(lambda w: 1.0, ["a"])
    assert w1 == w2 and w1.homology == 0.0


def test_nan_scores_are_never_selected():
    w = select_weights(lambda w: float("nan") if w.homology < 0.5 else w.homology, ["a"])
    assert w.homology == pytest.approx(1.0)
