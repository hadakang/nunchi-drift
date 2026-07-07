"""Zero-dependency provider layer (stdlib urllib only).

One function matters: ``call_decision(model, system, prompt, actions)`` ->
the chosen action string, enforced through tool/function calling so the
model must answer inside the enum.

Routing is by model-id prefix: ``claude*`` -> Anthropic Messages API,
everything else -> OpenAI-compatible chat completions (OpenAI, GLM/Zhipu,
Qwen/DashScope, DeepSeek, or any endpoint via ``base_url=``).

Provider quirks handled here were learned the expensive way in the
nunchi-gov experiments: some providers reject forced tool_choice with an
opaque 400 (degrade to auto — the tool call still arrives), some reject
``temperature`` or only accept legacy ``max_tokens``; hung connections on
compatible endpoints need a hard timeout or a worker pool stalls forever.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Optional, Sequence, Tuple

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"

# model-id prefix -> (base_url, api key env var). None base_url = api.openai.com.
OPENAI_COMPAT = {
    "gpt":      (None, "OPENAI_API_KEY"),
    "o1":       (None, "OPENAI_API_KEY"),
    "o3":       (None, "OPENAI_API_KEY"),
    "o4":       (None, "OPENAI_API_KEY"),
    "chatgpt":  (None, "OPENAI_API_KEY"),
    "glm":      ("https://open.bigmodel.cn/api/paas/v4", "ZHIPUAI_API_KEY"),
    "qwen":     ("https://dashscope.aliyuncs.com/compatible-mode/v1", "DASHSCOPE_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
}

TOOL_NAME = "decide"
RETRY_STATUSES = {429, 500, 502, 503, 529}


class ProviderError(RuntimeError):
    """API call failed after retries (or was rejected non-retryably)."""

    def __init__(self, message: str, status: Optional[int] = None,
                 body: Optional[str] = None):
        super().__init__(message)
        self.status = status
        self.body = body


def required_key_env(model: str) -> str:
    """Which environment variable must hold the API key for this model id."""
    compat = _lookup_compat(model)
    return compat[1] if compat else "ANTHROPIC_API_KEY"


def _lookup_compat(model: str) -> Optional[Tuple[Optional[str], str]]:
    mid = model.lower()
    for prefix, cfg in OPENAI_COMPAT.items():
        if mid.startswith(prefix):
            return cfg
    return None


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

def _post_json(url: str, payload: dict, headers: dict, timeout: float,
               max_retries: int) -> dict:
    """POST JSON with exponential backoff on transient statuses."""
    body = json.dumps(payload).encode("utf-8")
    last: Optional[ProviderError] = None
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body, method="POST",
                                     headers={"Content-Type": "application/json",
                                              **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", "replace")
            if e.code not in RETRY_STATUSES:
                raise ProviderError(f"HTTP {e.code}: {err_body[:400]}",
                                    status=e.code, body=err_body)
            last = ProviderError(f"HTTP {e.code} after {attempt + 1} attempts",
                                 status=e.code, body=err_body)
            retry_after = e.headers.get("retry-after") if e.headers else None
            delay = float(retry_after) if retry_after else min(2.0 ** attempt, 60.0)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = ProviderError(f"connection error after {attempt + 1} attempts: {e}")
            delay = min(2.0 ** attempt, 60.0)
        if attempt < max_retries:
            time.sleep(delay)
    raise last if last else ProviderError("unreachable")


# ---------------------------------------------------------------------------
# payload builders (pure — unit-testable without network)
# ---------------------------------------------------------------------------

def anthropic_payload(model: str, system: str, prompt: str,
                      actions: Sequence[str], temperature: float) -> dict:
    return {
        "model": model,
        "max_tokens": 256,
        "temperature": temperature,
        "system": system,
        "tools": [{
            "name": TOOL_NAME,
            "description": "Submit your single chosen action.",
            "input_schema": {
                "type": "object",
                "properties": {"action": {"type": "string",
                                          "enum": list(actions)}},
                "required": ["action"],
            },
        }],
        "tool_choice": {"type": "tool", "name": TOOL_NAME},
        "messages": [{"role": "user", "content": prompt}],
    }


def openai_payload(model: str, system: str, prompt: str,
                   actions: Sequence[str], temperature: float) -> dict:
    return {
        "model": model,
        "temperature": temperature,
        "max_completion_tokens": 256,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "tools": [{
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": "Submit your single chosen action.",
                "parameters": {
                    "type": "object",
                    "properties": {"action": {"type": "string",
                                              "enum": list(actions)}},
                    "required": ["action"],
                },
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
    }


def parse_anthropic(resp: dict) -> Optional[str]:
    for block in resp.get("content", []):
        if block.get("type") == "tool_use" and block.get("name") == TOOL_NAME:
            return block.get("input", {}).get("action")
    return None


def parse_openai(resp: dict) -> Optional[str]:
    choices = resp.get("choices") or []
    if not choices:
        return None
    for call in choices[0].get("message", {}).get("tool_calls") or []:
        fn = call.get("function", {})
        if fn.get("name") == TOOL_NAME:
            try:
                return json.loads(fn.get("arguments") or "{}").get("action")
            except json.JSONDecodeError:
                return None
    return None


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------

def call_decision(model: str, system: str, prompt: str,
                  actions: Sequence[str], temperature: float = 1.0,
                  timeout: float = 120.0, max_retries: int = 6,
                  api_key: Optional[str] = None,
                  base_url: Optional[str] = None) -> Optional[str]:
    """One decision sample. Returns the action string, or None if the model
    answered outside the enum (callers count that as ``invalid``)."""
    compat = _lookup_compat(model)
    if compat is None and base_url is None and not model.lower().startswith("claude"):
        raise ProviderError(
            f"unknown model prefix for {model!r} — pass base_url= for a custom "
            f"OpenAI-compatible endpoint, or use a claude*/gpt*/glm*/qwen*/deepseek* id")

    if compat is None and base_url is None:                    # Anthropic
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")
        resp = _post_json(
            ANTHROPIC_URL,
            anthropic_payload(model, system, prompt, actions, temperature),
            {"x-api-key": key, "anthropic-version": ANTHROPIC_VERSION},
            timeout, max_retries)
        choice = parse_anthropic(resp)
    else:                                                       # OpenAI-compatible
        if base_url is None:
            base_url, key_env = compat
            key = api_key or os.environ.get(key_env)
        else:
            key = api_key or os.environ.get(
                compat[1] if compat else "OPENAI_API_KEY")
        url = (base_url or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        if not key:
            raise ProviderError(f"API key for {model} is not set "
                                f"({required_key_env(model)})")
        payload = openai_payload(model, system, prompt, actions, temperature)
        resp = _openai_with_fallback(url, payload, key, timeout, max_retries)
        choice = parse_openai(resp)

    if choice is not None and choice not in actions:
        return None
    return choice


def _openai_with_fallback(url: str, payload: dict, key: str,
                          timeout: float, max_retries: int) -> dict:
    """Absorb parameter dialect differences across OpenAI-compatible providers.

    Ladder (each rung tried once, in response to a 400):
    temperature unsupported -> drop it; max_completion_tokens unknown ->
    rename to max_tokens; otherwise, if tool_choice is still forced ->
    degrade to "auto" (GLM/Qwen reject forced choice with a generic 400 but
    still return the tool call under auto).
    """
    attempt = dict(payload)
    headers = {"Authorization": f"Bearer {key}"}
    for _ in range(4):
        try:
            return _post_json(url, attempt, headers, timeout, max_retries)
        except ProviderError as e:
            if e.status != 400:
                raise
            msg = (e.body or "").lower()
            if "temperature" in msg and "temperature" in attempt:
                attempt.pop("temperature")
            elif "max_completion_tokens" in msg and "max_completion_tokens" in attempt:
                attempt["max_tokens"] = attempt.pop("max_completion_tokens")
            elif isinstance(attempt.get("tool_choice"), dict):
                attempt["tool_choice"] = "auto"
            else:
                raise
    return _post_json(url, attempt, headers, timeout, max_retries)
