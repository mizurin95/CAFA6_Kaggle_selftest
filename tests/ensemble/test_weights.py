"""Weight selection on a selector fold (seam: select_weights(score_fn, mlp_names))."""
import pytest

from cafa6.ensemble.blend import AspectWeights
from cafa6.ensemble.weights import cross_fitted_weights, select_weights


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


# --- cross-fitted weights (ticket 18) ---------------------------------------------------------------


def test_cross_fitted_weights_of_a_fold_are_chosen_from_the_other_folds_only():
    # Each fold has its own best Homology weight; a selector set scores the mean squared distance to them.
    best_h = {0: 0.0, 1: 0.4, 2: 0.4, 3: 0.4, 4: 0.8}
    seen = []

    def score_on(selector_folds, w: AspectWeights) -> float:
        seen.append(tuple(selector_folds))
        return -sum((w.homology - best_h[f]) ** 2 for f in selector_folds) / len(selector_folds)

    out = cross_fitted_weights(range(5), ["a"], score_on)
    assert sorted(out) == [0, 1, 2, 3, 4]
    assert all(len(s) == 4 for s in seen)
    # optimum = mean of the OTHER folds' best weights, worked by hand: 2.0/4, 1.6/4, 1.6/4, 1.6/4, 1.2/4
    assert [out[k].homology for k in range(5)] == pytest.approx([0.5, 0.4, 0.4, 0.4, 0.3])


def test_cross_fitted_weights_score_each_fold_on_exactly_the_remaining_folds():
    calls = set()
    cross_fitted_weights([0, 1, 2], ["a"], lambda folds, w: calls.add(tuple(sorted(folds))) or w.homology)
    assert calls == {(1, 2), (0, 2), (0, 1)}


def test_cross_fitting_needs_at_least_two_folds():
    with pytest.raises(ValueError):
        cross_fitted_weights([0], ["a"], lambda folds, w: 1.0)
