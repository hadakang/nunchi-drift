import math

import pytest

from nunchi_drift.metrics import (
    bootstrap_flip_ci,
    bootstrap_within_ci,
    cross_model_drift,
    disagreement,
    drift_score,
    flip_rate,
    mean_pairwise_drift,
    normalized_entropy,
    pass_k,
    per_agent_flip_rates,
    permutation_test_cross,
    permutation_test_disagreement,
    to_distribution,
)


def test_to_distribution():
    assert to_distribution([]) == {}
    assert to_distribution(["a", "a", "b", "c"]) == {"a": 0.5, "b": 0.25, "c": 0.25}


def test_drift_score_bounds():
    assert drift_score({"a": 1.0}, {"a": 1.0}) == 0.0
    assert drift_score({"a": 1.0}, {"b": 1.0}) == 2.0        # disjoint
    assert drift_score({"a": 0.5, "b": 0.5}, {"a": 1.0}) == pytest.approx(1.0)


def test_mean_pairwise_no_baseline_privilege():
    # 1 outlier among 4 runs: baseline-first would give 2.0 if the outlier
    # is first; mean-pairwise gives the same value regardless of order.
    same, outlier = {"a": 1.0}, {"b": 1.0}
    front = mean_pairwise_drift([outlier, same, same, same])
    back = mean_pairwise_drift([same, same, same, outlier])
    assert front == back == pytest.approx(2 * 3 / 6)          # 3 of 6 pairs differ


def test_flip_rate():
    assert flip_rate([]) == 0.0
    assert flip_rate(["a"]) == 0.0
    assert flip_rate(["a", "a", "a"]) == 0.0
    assert flip_rate(["a", "b"]) == 1.0
    assert flip_rate(["a", "a", "b", "b"]) == pytest.approx(4 / 6)


def test_per_agent_flip_rates_catches_swaps():
    # Two agents swap actions between runs: aggregate distribution is
    # unchanged (drift 0) but both agents flipped — the debug #5 blind spot.
    rounds = [["buy", "sell"], ["sell", "buy"]]
    dists = [to_distribution(r) for r in rounds]
    assert mean_pairwise_drift(dists) == 0.0
    assert per_agent_flip_rates(rounds) == [1.0, 1.0]


def test_cross_model_drift_converges_to_within():
    pop = [{"a": 1.0}, {"b": 1.0}]
    assert cross_model_drift(pop, pop) == pytest.approx(1.0)  # 2 * P(diff)=2*0.5
    assert cross_model_drift([], pop) == 0.0


def test_disagreement():
    assert disagreement(["a", "a"], ["a", "a"]) == 0.0
    assert disagreement(["a"], ["b"]) == 1.0
    assert disagreement(["a", "b"], ["a", "b"]) == 0.5


def test_bootstrap_ci_deterministic_and_ordered():
    dist_sets = [[{"a": 1.0}] * 8 + [{"b": 1.0}] * 2]
    ci1 = bootstrap_within_ci(dist_sets, n_boot=500, seed=0)
    ci2 = bootstrap_within_ci(dist_sets, n_boot=500, seed=0)
    assert ci1 == ci2                                          # reproducible
    assert 0.0 <= ci1[0] <= ci1[1] <= 2.0
    assert bootstrap_within_ci([], n_boot=10) == (0.0, 0.0)


def test_bootstrap_flip_ci_covers_point_estimate():
    samples = ["a"] * 7 + ["b"] * 3
    lo, hi = bootstrap_flip_ci(samples, n_boot=500, seed=1)
    assert lo <= flip_rate(samples) <= hi
    assert bootstrap_flip_ci(["a"], n_boot=10) == (0.0, 0.0)


def test_permutation_disagreement_detects_difference():
    # identical behavior -> high p; disjoint behavior -> minimal p
    same = permutation_test_disagreement(["a"] * 10, ["a"] * 10, n_perm=200, seed=0)
    diff = permutation_test_disagreement(["a"] * 10, ["b"] * 10, n_perm=200, seed=0)
    assert same == 1.0
    assert diff == pytest.approx(1 / 201)


def test_permutation_cross_stratified():
    a = [[{"x": 1.0}] * 5]
    b = [[{"y": 1.0}] * 5]
    p_diff = permutation_test_cross(a, b, n_perm=200, seed=0)
    p_same = permutation_test_cross(a, a, n_perm=200, seed=0)
    assert p_diff < 0.05
    assert p_same > 0.5
    assert permutation_test_cross([[]], [[]]) == 1.0


def test_normalized_entropy():
    assert normalized_entropy({"a": 1.0}) == 0.0
    assert normalized_entropy({"a": 0.5, "b": 0.5}) == pytest.approx(1.0)


def test_pass_k_known_values():
    assert pass_k(10, 10, 8) == 1.0
    assert pass_k(10, 0, 1) == 0.0
    assert pass_k(10, 9, 8) == pytest.approx(math.comb(9, 8) / math.comb(10, 8))
    with pytest.raises(ValueError):
        pass_k(5, 5, 6)
