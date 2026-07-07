"""Runners: measure() one model, compare() two models."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Optional

from .providers import ProviderError, call_decision
from .task import CompareResult, DecisionTask, StabilityResult

# caller signature: (model, system, prompt, actions, temperature) -> action|None
Caller = Callable[..., Optional[str]]


def measure(task: DecisionTask, model: str, runs: int = 10,
            temperature: float = 1.0, workers: int = 2,
            caller: Optional[Caller] = None,
            **provider_kw) -> StabilityResult:
    """Sample the same decision ``runs`` times and measure its stability.

    ``workers`` defaults to 2 on purpose: repeated identical calls are the
    worst case for rate limiters, and a failed run is lost signal. Raise it
    only if your tier comfortably absorbs the burst.

    ``caller`` swaps the provider layer (custom endpoints, tests, replays).
    API failures after retries are counted in ``failures``; answers outside
    the action enum in ``invalid`` — both reduce n, neither raises.
    """
    if runs < 2:
        raise ValueError("runs must be >= 2 to say anything about stability")
    call = caller or call_decision

    def one(_i: int) -> Optional[str]:
        return call(model, task.system, task.prompt, task.actions,
                    temperature=temperature, **provider_kw)

    samples, failures, invalid = [], 0, 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, i) for i in range(runs)]
        for fut in as_completed(futures):
            try:
                action = fut.result()
            except ProviderError:
                failures += 1
                continue
            if action is None:
                invalid += 1
            else:
                samples.append(action)

    return StabilityResult(task=task, model=model, requested=runs,
                           samples=samples, failures=failures, invalid=invalid)


def compare(task: DecisionTask, model_a: str, model_b: str, runs: int = 10,
            temperature: float = 1.0, workers: int = 2,
            caller: Optional[Caller] = None, n_perm: int = 1000,
            **provider_kw) -> CompareResult:
    """Measure both models on the identical task, then test the distance.

    Both models receive byte-identical system/prompt/action inputs — the
    fairness precondition for any cross-model claim.
    """
    a = measure(task, model_a, runs=runs, temperature=temperature,
                workers=workers, caller=caller, **provider_kw)
    b = measure(task, model_b, runs=runs, temperature=temperature,
                workers=workers, caller=caller, **provider_kw)
    return CompareResult(a=a, b=b, n_perm=n_perm)
