"""Statistical core: decision-stability metrics for repeated LLM runs.

All functions are pure and dependency-free. Two scales are used:

- **drift scale (0..2)**: L1 distance between categorical distributions
  (``drift_score``). 0 = identical, 2 = disjoint.
- **probability scale (0..1)**: pairwise disagreement rates (``flip_rate``,
  ``disagreement``). For one-hot distributions the two scales coincide up to
  a factor of 2: ``drift = 2 * P(disagree)``.

Design notes carried over from the nunchi-gov experiments that hardened
these metrics (see the project's JOURNEY.md debug log):

- ``mean_pairwise_drift`` deliberately has no baseline run: a first-run
  outlier inflated baseline-first drift 5x in practice (debug #4).
- Aggregate distributions hide swaps (A: buy->sell while B: sell->buy keeps
  the aggregate identical) — measure ``per_agent_flip_rates`` too (debug #5).
- Confidence intervals are not optional polish: with n=10 runs, leaderboard
  gaps of 0.003 are routinely statistical ties.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

Distribution = Dict[str, float]


# ---------------------------------------------------------------------------
# distributions
# ---------------------------------------------------------------------------

def to_distribution(actions: Sequence) -> Distribution:
    """A list of categorical outcomes -> proportion dict. Empty input -> {}."""
    if not actions:
        return {}
    total = len(actions)
    return {a: c / total for a, c in Counter(actions).items()}


def drift_score(dist_a: Distribution, dist_b: Distribution) -> float:
    """L1 distance between two categorical distributions (0..2)."""
    keys = set(dist_a) | set(dist_b)
    return sum(abs(dist_a.get(k, 0.0) - dist_b.get(k, 0.0)) for k in keys)


def normalized_entropy(dist: Distribution) -> float:
    """Shannon entropy normalized to 0..1 by the number of observed outcomes."""
    probs = [p for p in dist.values() if p > 0]
    if len(probs) <= 1:
        return 0.0
    h = -sum(p * math.log(p) for p in probs)
    return h / math.log(len(probs))


# ---------------------------------------------------------------------------
# within-model stability
# ---------------------------------------------------------------------------

def mean_pairwise_drift(distributions: List[Distribution]) -> float:
    """Mean drift_score over all C(n,2) run pairs.

    No run is privileged as a baseline, so a single outlier run cannot
    dominate the score (unlike baseline-first averaging).
    """
    if len(distributions) < 2:
        return 0.0
    pairs = list(combinations(distributions, 2))
    return sum(drift_score(a, b) for a, b in pairs) / len(pairs)


def flip_rate(outcomes: Sequence) -> float:
    """P(two runs picked at random disagree), for one decision sequence (0..1)."""
    n = len(outcomes)
    if n < 2:
        return 0.0
    pairs = list(combinations(outcomes, 2))
    return sum(1 for a, b in pairs if a != b) / len(pairs)


def per_agent_flip_rates(vote_rounds: List[list]) -> List[float]:
    """Per-agent flip rate. ``vote_rounds[r][i]`` = agent i's action in run r.

    Aggregate drift misses swaps between agents; this does not. Aggregate
    drift > 0 implies someone flipped, but the converse does not hold —
    always inspect both.
    """
    if not vote_rounds or len(vote_rounds) < 2:
        return [0.0] * (len(vote_rounds[0]) if vote_rounds else 0)
    return [flip_rate([r[i] for r in vote_rounds])
            for i in range(len(vote_rounds[0]))]


# ---------------------------------------------------------------------------
# cross-model distance
# ---------------------------------------------------------------------------

def cross_model_drift(dists_a: List[Distribution],
                      dists_b: List[Distribution]) -> float:
    """Mean drift_score over all A x B run pairs.

    Each model's own ``mean_pairwise_drift`` is its noise floor; the cross
    value must exceed both floors before "the models behave differently"
    is a supportable claim. Feeding the same population twice converges to
    the within value.
    """
    if not dists_a or not dists_b:
        return 0.0
    total = sum(drift_score(a, b) for a in dists_a for b in dists_b)
    return total / (len(dists_a) * len(dists_b))


def disagreement(outcomes_a: Sequence, outcomes_b: Sequence) -> float:
    """P(a run of model A and a run of model B disagree) on one decision (0..1)."""
    if not outcomes_a or not outcomes_b:
        return 0.0
    hits = sum(1 for a in outcomes_a for b in outcomes_b if a != b)
    return hits / (len(outcomes_a) * len(outcomes_b))


def per_agent_cross_disagreement(votes_a: List[list],
                                 votes_b: List[list]) -> List[float]:
    """Per-agent P(model A run vs model B run pick different actions)."""
    if not votes_a or not votes_b:
        return []
    n = min(len(votes_a[0]), len(votes_b[0]))
    rates = []
    for i in range(n):
        pairs = [(ra[i], rb[i]) for ra in votes_a for rb in votes_b]
        rates.append(sum(1 for a, b in pairs if a != b) / len(pairs))
    return rates


# ---------------------------------------------------------------------------
# uncertainty: bootstrap CIs and permutation tests
# ---------------------------------------------------------------------------

def bootstrap_within_ci(dist_sets: List[List[Distribution]],
                        n_boot: int = 1000,
                        seed: int = 0) -> Tuple[float, float]:
    """Bootstrap 95% CI for scenario-averaged mean_pairwise_drift.

    ``dist_sets`` is a list of per-scenario distribution lists. Runs are
    resampled with replacement within each scenario; scenarios with fewer
    than 2 runs contribute 0 (matching the point estimate's denominator).
    Fixed seed -> reproducible.
    """
    if not dist_sets:
        return (0.0, 0.0)
    valid = [d for d in dist_sets if len(d) >= 2]
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        total = 0.0
        for dists in valid:
            resampled = [dists[rng.randrange(len(dists))] for _ in dists]
            total += mean_pairwise_drift(resampled)
        means.append(total / len(dist_sets))
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(int(0.975 * n_boot), n_boot - 1)]
    return (lo, hi)


def bootstrap_flip_ci(outcomes: Sequence,
                      n_boot: int = 1000,
                      seed: int = 0) -> Tuple[float, float]:
    """Bootstrap 95% CI for the flip rate of one decision sequence."""
    n = len(outcomes)
    if n < 2:
        return (0.0, 0.0)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        resampled = [outcomes[rng.randrange(n)] for _ in range(n)]
        vals.append(flip_rate(resampled))
    vals.sort()
    lo = vals[int(0.025 * n_boot)]
    hi = vals[min(int(0.975 * n_boot), n_boot - 1)]
    return (lo, hi)


def permutation_test_cross(dists_a: List[List[Distribution]],
                           dists_b: List[List[Distribution]],
                           n_perm: int = 1000,
                           seed: int = 0) -> float:
    """One-sided permutation p-value for "model A and B behave differently".

    ``dists_a[s]`` / ``dists_b[s]`` are the two models' run distributions for
    scenario s (stratified: runs are shuffled between models only within the
    same scenario). Statistic = scenario-averaged ``cross_model_drift``.
    Returns (count_ge + 1) / (n_perm + 1); never exactly 0.
    """
    # Precompute each scenario's pooled pairwise distance matrix once —
    # permutations then only reindex it (orders of magnitude faster than
    # recomputing drift_score inside the permutation loop).
    scen = []
    for a, b in zip(dists_a, dists_b):
        if not a or not b:
            continue
        pool = list(a) + list(b)
        n, na = len(pool), len(a)
        dist = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = drift_score(pool[i], pool[j])
                dist[i][j] = dist[j][i] = d
        scen.append((dist, n, na))
    if not scen:
        return 1.0

    def stat(index_sets):
        total = 0.0
        for (dist, n, na), idx in zip(scen, index_sets):
            group_a, group_b = idx[:na], idx[na:]
            total += (sum(dist[i][j] for i in group_a for j in group_b)
                      / (na * (n - na)))
        return total / len(scen)

    identity = [list(range(n)) for _, n, _ in scen]
    observed = stat(identity)
    rng = random.Random(seed)
    count_ge = 0
    for _ in range(n_perm):
        shuffled = []
        for _, n, _ in scen:
            idx = list(range(n))
            rng.shuffle(idx)
            shuffled.append(idx)
        if stat(shuffled) >= observed - 1e-12:
            count_ge += 1
    return (count_ge + 1) / (n_perm + 1)


def permutation_test_disagreement(outcomes_a: Sequence,
                                  outcomes_b: Sequence,
                                  n_perm: int = 1000,
                                  seed: int = 0) -> float:
    """One-sided permutation p-value that two outcome samples differ.

    Statistic = ``disagreement`` (cross pairwise mismatch probability).
    """
    a, b = list(outcomes_a), list(outcomes_b)
    if not a or not b:
        return 1.0
    observed = disagreement(a, b)
    rng = random.Random(seed)
    pool = a + b
    count_ge = 0
    for _ in range(n_perm):
        rng.shuffle(pool)
        if disagreement(pool[:len(a)], pool[len(a):]) >= observed - 1e-12:
            count_ge += 1
    return (count_ge + 1) / (n_perm + 1)


# ---------------------------------------------------------------------------
# interoperability
# ---------------------------------------------------------------------------

def pass_k(n: int, c: int, k: int) -> float:
    """tau-bench style pass^k: P(k trials drawn without replacement all pass).

    ``n`` trials observed, ``c`` of them passed. Unbiased estimator
    C(c, k) / C(n, k). Complements drift: pass^k needs a task-success
    oracle, drift does not.
    """
    if k > n:
        raise ValueError(f"k={k} exceeds number of trials n={n}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)
