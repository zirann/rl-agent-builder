"""Model clients behind one interface: complete(messages, tools) -> Reply.

OpenAIChat covers any OpenAI-compatible endpoint (DeepSeek, a local mlx_lm.server, vLLM).
Scripted replays fixed tool calls for tests and offline demos. A ProviderError means the model
could not be reached or answered incompletely; the harness marks such episodes unscored.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
import uuid
from dataclasses import dataclass, field

# USD per million tokens at peak hours, from https://api-docs.deepseek.com/quick_start/pricing (2026-12-15).
PRICES = {"deepseek-flash": {"input_miss": 0.30, "input_hit": 0.006, "output": 1.20}}


class ProviderError(Exception):
    """The provider failed (network, outage, server error). Never the model's fault: the episode is unscored."""


class ContextLimit(Exception):
    """The conversation outgrew the model's context window: the model's own trajectory, scored as no submission."""


def clean(text: str) -> str:
    return text.encode("utf-8", "replace").decode("utf-8")


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: str  # raw JSON text, parsed by the harness


@dataclass
class Reply:
    content: str
    tool_calls: list[ToolCallRequest]
    finish_reason: str
    model: str
    seconds: float
    usage: dict = field(default_factory=dict)  # prompt_tokens, completion_tokens, cached_tokens

    def message(self) -> dict:
        msg = {"role": "assistant", "content": self.content or ""}
        if self.tool_calls:
            msg["tool_calls"] = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
                                 for c in self.tool_calls]
        return msg


def validate_generation(max_tokens, temperature):
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("max_tokens must be a positive integer")
    if temperature is not None and (not math.isfinite(temperature) or temperature < 0):
        raise ValueError("temperature must be finite and nonnegative")


class OpenAIChat:
    def __init__(self, model: str, base_url: str, api_key_env: str | None = None, max_tokens: int = 6000,
                 temperature: float | None = None, extra_body: dict | None = None, timeout: float = 300,
                 max_retries: int = 4, label: str | None = None):
        validate_generation(max_tokens, temperature)
        from openai import OpenAI

        key = os.environ.get(api_key_env, "") if api_key_env else "local"
        if not key:
            raise ProviderError(f"environment variable {api_key_env} is not set")
        self._client = OpenAI(api_key=key, base_url=base_url, timeout=timeout, max_retries=max_retries)
        self.model, self.max_tokens, self.temperature, self.extra_body = model, max_tokens, temperature, extra_body
        self.label = label or model
        self.config = {"model": model, "base_url": base_url, "max_tokens": max_tokens, "temperature": temperature,
                       "extra_body": extra_body}

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        from openai import APIError, BadRequestError

        start = time.monotonic()
        kwargs = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens}
        if tools:
            kwargs["tools"] = tools
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        try:
            response = self._client.chat.completions.create(**kwargs)
        except BadRequestError as exc:
            if "context length" in str(exc).lower() or "context window" in str(exc).lower():
                raise ContextLimit(str(exc)[:300]) from None  # review-1, major 5
            raise ProviderError(f"{type(exc).__name__}: {str(exc)[:300]}") from None
        except APIError as exc:
            raise ProviderError(f"{type(exc).__name__}: {str(exc)[:300]}") from None
        choice = response.choices[0]
        if choice.finish_reason not in ("stop", "tool_calls", "length", "content_filter"):
            raise ProviderError(f"incomplete response (finish_reason={choice.finish_reason})")
        msg = choice.message
        # A reply cut off at the token limit or blocked by the provider's filter was produced by the model itself:
        # recorded and scored like any other reply, never a reason to drop the episode (review 3, minor findings).
        truncated = choice.finish_reason in ("length", "content_filter")
        usage = response.usage.model_dump() if response.usage else {}
        cached = (usage.get("prompt_cache_hit_tokens")
                  or (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        return Reply(
            content=clean(msg.content or ""),
            tool_calls=[] if truncated else [
                ToolCallRequest(c.id or uuid.uuid4().hex[:12], clean(c.function.name), c.function.arguments or "{}")
                for c in (msg.tool_calls or [])],
            finish_reason=choice.finish_reason, model=response.model, seconds=round(time.monotonic() - start, 3),
            usage={"prompt_tokens": usage.get("prompt_tokens", 0), "completion_tokens": usage.get("completion_tokens", 0),
                   "cached_tokens": cached})


class Scripted:
    """Replays a fixed list of steps: (thought, tool_name, arguments) or (thought, None, None) for no tool."""

    def __init__(self, steps: list[tuple[str, str | None, dict | None]], label: str = "scripted"):
        self._steps, self.label, self.model = list(steps), label, label
        # The content, not just the path and length, identifies a script: a batch resumed after the script file
        # changed must be refused, not credited with the old script's results (review 4, I4).
        digest = hashlib.sha256(json.dumps(list(steps), sort_keys=True).encode()).hexdigest()[:16]
        self.config = {"model": label, "steps": len(steps), "sha256": digest}

    def complete(self, messages: list[dict], tools: list[dict]) -> Reply:
        if not self._steps:
            raise ProviderError("script exhausted")
        thought, name, args = self._steps.pop(0)
        calls = [] if name is None else [ToolCallRequest(f"call_{uuid.uuid4().hex[:8]}", name, json.dumps(args or {}))]
        return Reply(thought, calls, "tool_calls" if calls else "stop", self.label, 0.0, {})


def deepseek(temperature: float | None = None) -> OpenAIChat:
    """deepseek-flash (DeepSeek-V4.1-Flash-1214, MIT-licensed open weights) in non-thinking mode."""
    return OpenAIChat("deepseek-flash", "https://api.deepseek.com", api_key_env="DEEPSEEK_API_KEY",
                      temperature=temperature, extra_body={"thinking": {"type": "disabled"}}, label="deepseek-flash")


def cost_usd(model: str, usage: dict) -> float | None:
    price = PRICES.get(model)
    if price is None:
        return None
    miss = usage.get("prompt_tokens", 0) - usage.get("cached_tokens", 0)
    return round((miss * price["input_miss"] + usage.get("cached_tokens", 0) * price["input_hit"]
                  + usage.get("completion_tokens", 0) * price["output"]) / 1e6, 6)
