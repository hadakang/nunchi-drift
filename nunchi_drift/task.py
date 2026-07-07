"""DecisionTask and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .metrics import (
    bootstrap_flip_ci,
    disagreement,
    flip_rate,
    normalized_entropy,
    permutation_test_disagreement,
    to_distribution,
)


@dataclass(frozen=True)
class DecisionTask:
    """One decision point: fixed input, closed set of allowed actions.

    The action enum is enforced via provider tool/function calling, so every
    sample is directly countable — no output parsing, no free-text ambiguity.
    """

    prompt: str
    actions: Tuple[str, ...]
    system: str = "You are a decision-making agent. Pick exactly one action."
    name: Optional[str] = None

    def __post_init__(self):
        if len(self.actions) < 2:
            raise ValueError("DecisionTask needs at least 2 actions")
        if len(set(self.actions)) != len(self.actions):
            raise ValueError("DecisionTask actions must be unique")
        object.__setattr__(self, "actions", tuple(self.actions))


@dataclass
class StabilityResult:
    """Outcome of measuring one task on one model N times."""

    task: DecisionTask
    model: str
    requested: int
    samples: List[str]              # valid actions, in completion order
    failures: int = 0               # API errors after retries
    invalid: int = 0                # responses outside the action enum

    @property
    def n(self) -> int:
        return len(self.samples)

    @property
    def distribution(self) -> Dict[str, float]:
        return to_distribution(self.samples)

    @property
    def flip_rate(self) -> float:
        """P(two runs disagree). 0 = perfectly stable."""
        return flip_rate(self.samples)

    @property
    def ci(self) -> Tuple[float, float]:
        """Bootstrap 95% CI on the flip rate."""
        return bootstrap_flip_ci(self.samples)

    @property
    def majority(self) -> Optional[Tuple[str, float]]:
        dist = self.distribution
        if not dist:
            return None
        action = max(dist, key=dist.get)
        return action, dist[action]

    @property
    def entropy(self) -> float:
        return normalized_entropy(self.distribution)

    def stable(self, threshold: float = 0.1, strict: bool = False) -> bool:
        """Is the flip rate under ``threshold``?

        ``strict=True`` compares the CI upper bound instead of the point
        estimate — use it when a false "stable" verdict is expensive.
        """
        value = self.ci[1] if strict else self.flip_rate
        return value <= threshold

    def summary(self) -> str:
        maj = self.majority
        lo, hi = self.ci
        parts = [
            f"model={self.model}",
            f"n={self.n}/{self.requested}",
            f"flip_rate={self.flip_rate:.3f} [{lo:.3f}, {hi:.3f}]",
            f"majority={maj[0]} ({maj[1]:.0%})" if maj else "majority=n/a",
        ]
        if self.failures:
            parts.append(f"failures={self.failures}")
        if self.invalid:
            parts.append(f"invalid={self.invalid}")
        return " ".join(parts)


@dataclass
class CompareResult:
    """Cross-model comparison of two StabilityResults on the same task.

    The load-bearing idea: ``cross`` (disagreement between models) is only a
    *signal* when it exceeds both models' own noise floors (their flip
    rates). ``p_value`` is a stratified permutation test on the same claim.
    """

    a: StabilityResult
    b: StabilityResult
    n_perm: int = 1000
    seed: int = 0
    _p: Optional[float] = field(default=None, repr=False)

    def __post_init__(self):
        if tuple(self.a.task.actions) != tuple(self.b.task.actions):
            raise ValueError("CompareResult requires the same action enum on both sides")

    @property
    def cross(self) -> float:
        """P(a run of A and a run of B disagree)."""
        return disagreement(self.a.samples, self.b.samples)

    @property
    def noise_floor(self) -> float:
        return max(self.a.flip_rate, self.b.flip_rate)

    @property
    def signal(self) -> bool:
        return self.cross > self.noise_floor + 1e-12

    @property
    def p_value(self) -> float:
        if self._p is None:
            self._p = permutation_test_disagreement(
                self.a.samples, self.b.samples,
                n_perm=self.n_perm, seed=self.seed)
        return self._p

    def summary(self) -> str:
        return (f"{self.a.model} vs {self.b.model}: cross={self.cross:.3f} "
                f"floor={self.noise_floor:.3f} "
                f"{'SIGNAL' if self.signal else 'within noise'} "
                f"(p={self.p_value:.3f}, permutation n={self.n_perm})")
