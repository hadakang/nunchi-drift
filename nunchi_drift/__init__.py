"""nunchi-drift — decision-stability measurement for LLMs.

Ask one question well: *if I give this model the exact same decision N
times, how often does it change its mind?* — and answer it with statistics
you can defend (bootstrap CIs, permutation tests, noise-floor-normalized
cross-model comparison).
"""

from .measure import compare, measure
from .metrics import (
    bootstrap_flip_ci,
    bootstrap_within_ci,
    cross_model_drift,
    disagreement,
    drift_score,
    flip_rate,
    mean_pairwise_drift,
    normalized_entropy,
    pass_k,
    per_agent_cross_disagreement,
    per_agent_flip_rates,
    permutation_test_cross,
    permutation_test_disagreement,
    to_distribution,
)
from .providers import ProviderError, call_decision, required_key_env
from .task import CompareResult, DecisionTask, StabilityResult

__version__ = "0.1.1"

__all__ = [
    "DecisionTask", "StabilityResult", "CompareResult",
    "measure", "compare",
    "to_distribution", "drift_score", "mean_pairwise_drift",
    "flip_rate", "per_agent_flip_rates",
    "cross_model_drift", "disagreement", "per_agent_cross_disagreement",
    "bootstrap_within_ci", "bootstrap_flip_ci",
    "permutation_test_cross", "permutation_test_disagreement",
    "normalized_entropy", "pass_k",
    "call_decision", "required_key_env", "ProviderError",
    "__version__",
]
