import itertools

import pytest

from nunchi_drift import (
    CompareResult,
    DecisionTask,
    ProviderError,
    compare,
    measure,
)
from nunchi_drift.providers import (
    anthropic_payload,
    openai_payload,
    parse_anthropic,
    parse_openai,
)

TASK = DecisionTask(
    prompt="Market is flat. What do you do?",
    actions=("buy", "sell", "hold"),
    name="demo",
)


def make_caller(script):
    """Deterministic fake provider: yields scripted answers per call."""
    it = iter(script)

    def caller(model, system, prompt, actions, temperature=1.0, **kw):
        item = next(it)
        if item is ProviderError:
            raise ProviderError("boom")
        return item
    return caller


def test_decision_task_validation():
    with pytest.raises(ValueError):
        DecisionTask(prompt="p", actions=("only",))
    with pytest.raises(ValueError):
        DecisionTask(prompt="p", actions=("a", "a"))


def test_measure_deterministic_caller_is_stable():
    # The library's own rule-strategy regression: a deterministic caller
    # must yield flip_rate 0 — if not, the harness itself is broken.
    r = measure(TASK, "fake", runs=10, workers=1, caller=make_caller(["hold"] * 10))
    assert r.n == 10 and r.flip_rate == 0.0 and r.ci == (0.0, 0.0)
    assert r.majority == ("hold", 1.0)
    assert r.stable(threshold=0.0)


def test_measure_counts_failures_and_invalid():
    script = ["buy", ProviderError, None, "buy", "sell"]
    r = measure(TASK, "fake", runs=5, workers=1, caller=make_caller(script))
    assert r.requested == 5
    assert r.failures == 1 and r.invalid == 1
    assert sorted(r.samples) == ["buy", "buy", "sell"]
    assert "failures=1" in r.summary() and "invalid=1" in r.summary()


def test_measure_rejects_single_run():
    with pytest.raises(ValueError):
        measure(TASK, "fake", runs=1, caller=make_caller(["buy"]))


def test_compare_signal_and_p_value():
    # model A always buys, model B always sells: cross=1, floors=0, tiny p.
    result = compare(TASK, "A", "B", runs=10, workers=1, n_perm=200,
                     caller=make_caller(["buy"] * 10 + ["sell"] * 10))
    assert result.cross == 1.0 and result.noise_floor == 0.0
    assert result.signal
    assert result.p_value < 0.01
    assert "SIGNAL" in result.summary()


def test_compare_same_behavior_no_signal():
    script = list(itertools.islice(itertools.cycle(["buy", "sell"]), 20))
    result = compare(TASK, "A", "B", runs=10, workers=1, n_perm=200,
                     caller=make_caller(script))
    assert not result.signal
    assert result.p_value > 0.1


def test_compare_requires_same_enum():
    a = measure(TASK, "A", runs=2, workers=1, caller=make_caller(["buy", "buy"]))
    other = DecisionTask(prompt="x", actions=("yes", "no"))
    b = measure(other, "B", runs=2, workers=1, caller=make_caller(["yes", "yes"]))
    with pytest.raises(ValueError):
        CompareResult(a=a, b=b)


def test_payload_builders_enforce_enum():
    ap = anthropic_payload("claude-x", "sys", "prompt", ("a", "b"), 1.0)
    assert ap["tool_choice"] == {"type": "tool", "name": "decide"}
    assert ap["tools"][0]["input_schema"]["properties"]["action"]["enum"] == ["a", "b"]

    op = openai_payload("gpt-x", "sys", "prompt", ("a", "b"), 1.0)
    fn = op["tools"][0]["function"]
    assert op["tool_choice"]["function"]["name"] == "decide"
    assert fn["parameters"]["properties"]["action"]["enum"] == ["a", "b"]


def test_parsers():
    assert parse_anthropic({"content": [
        {"type": "text", "text": "thinking..."},
        {"type": "tool_use", "name": "decide", "input": {"action": "buy"}},
    ]}) == "buy"
    assert parse_anthropic({"content": []}) is None

    assert parse_openai({"choices": [{"message": {"tool_calls": [
        {"function": {"name": "decide", "arguments": '{"action": "sell"}'}},
    ]}}]}) == "sell"
    assert parse_openai({"choices": [{"message": {"tool_calls": [
        {"function": {"name": "decide", "arguments": "not-json"}},
    ]}}]}) is None
    assert parse_openai({"choices": []}) is None
