"""Agent harness: drives one model through one OpenEnv episode and records everything it did.

The harness owns the agent loop and the context; the environment owns tools, budgets and reward.
History is append-only (prefix-consistent), which keeps provider prompt caches warm and lets one
trajectory become one multi-turn training example without re-rendering.

Episode status: submitted | no_submission | provider_error | infra_error | harness_error.
Only submitted and no_submission are model outcomes; the other three are unscored.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from .environment import ToolCall
from .models import ContextLimit, ProviderError, cost_usd

SYSTEM = (
    "You are an expert reinforcement learning engineer working through tools. In every reply, first write one "
    "or two sentences on what you will do next and why, then call exactly one tool. Base decisions on the "
    "experiment results: errors, training curves and returns. Submit once a development experiment is solved, "
    "or when your tool calls are nearly used up."
)
NO_TOOL = "Your reply did not call a tool. Call exactly one of the provided tools."
FILTERED = ("Your reply was blocked by the model provider's content filter, so no tool was run.")
TRUNCATED = ("Your reply was cut off at the output-token limit before it finished, so no tool was run. "
             "Keep replies shorter.")
# Which client code produced a trace: a digest of the agent loop and the model adapters. A hand-bumped version read
# "1" from candidate 1 to 5 although the loop changed in between.
HARNESS_VERSION = hashlib.sha256(b"".join((Path(__file__).parent / name).read_bytes()
                                          for name in ("harness.py", "models.py"))).hexdigest()[:12]


@dataclass(frozen=True)
class Limits:
    max_turns: int = 30            # model replies, including replies without a valid tool call
    max_calls_per_turn: int = 2

    def __post_init__(self):
        if any(type(x) is not int or x < 1 for x in (self.max_turns, self.max_calls_per_turn)):
            raise ValueError("turn and tool limits must be positive integers")


def parse_arguments(raw: str | None) -> dict:
    """A tool call's arguments as a JSON object. Raises on anything else, which is the model's format error."""
    arguments = json.loads(raw or "{}")
    if not isinstance(arguments, dict):
        raise ValueError("arguments must be a JSON object")
    # Lone surrogates cannot cross the wire, and NaN, Infinity or 1e400 (which parses as inf) are not JSON: a strict
    # provider would reject the history and leave the episode unscored (review 4, S3). Both are format errors.
    json.dumps(arguments, ensure_ascii=False, allow_nan=False).encode()
    return arguments


def sendable(reply) -> dict:
    """The assistant message as it goes back to the provider in later requests. Arguments that parse_arguments rejects
    become {}, as vLLM 0.35.0 does itself for malformed JSON (renderers/chat_utils/chat_message.py,
    _postprocess_messages). A provider that refused the history instead would fail every later request and leave the
    episode unscored, a way for the model to abstain (independent review of candidate 5). The model event in the
    trace keeps the raw text."""
    message = reply.message()
    for call in message.get("tool_calls", []):
        try:
            parse_arguments(call["function"]["arguments"])
        except Exception:
            call["function"]["arguments"] = "{}"
    return message


def tool_outcome(done, data, infra_errors):
    """The harness can stop in the middle of a group of tool calls."""
    if infra_errors >= 3 or (done and data.get("end_reason") == "infra_error"):
        return "infra_error"
    if done:
        return "submitted" if data.get("end_reason") == "submitted" else "no_submission"
    return None


async def run_episode(client, model, task_id: str, record, limits: Limits = Limits(), *, server=None) -> dict:
    """Run one episode. `record(event)` receives every event; the summary is returned and recorded."""
    started = time.monotonic()
    counters = {"turns": 0, "tool_calls": 0, "experiments": 0, "writes": 0, "no_tool_replies": 0,
                "bad_arguments": 0, "infra_errors": 0, "truncated_replies": 0, "filtered_replies": 0,
                "refunded_replies": 0, "model_seconds": 0.0, "tool_seconds": 0.0,
                "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    outcome = {"status": "no_submission", "reward": 0.0, "solved": False, "final": None}
    messages, tools = [], []

    def finish(**fields):
        outcome.update(fields)
        usage = {k: counters[k] for k in ("prompt_tokens", "completion_tokens", "cached_tokens")}
        summary = {"type": "end", "task_id": task_id, "model": model.label, **outcome, **counters,
                   "scored": outcome["status"] in ("submitted", "no_submission"),
                   "cost_usd": cost_usd(model.label, usage), "wall_seconds": round(time.monotonic() - started, 3)}
        record({"type": "transcript", "messages": messages, "tools": tools})  # exactly what the model saw
        record(summary)
        return summary

    try:
        reset = await client.reset(task_id=task_id)
        first = reset.observation
        info = first["data"]
        if info.get("task_id") != task_id or (server is not None and (
                not server.get("server_id") or info.get("server_id") != server["server_id"]
                or info.get("dispatch") != server["dispatch"][task_id]
                or first.get("remaining_tool_calls") != server["max_tool_calls"])):
            record({"type": "harness_error", "error": "reset does not match the requested task or server"})
            return finish(status="harness_error", reward=None, end_reason="server_mismatch")
        tools.extend({"type": "function", "function": spec} for spec in first["data"]["tools"])
        messages.extend([{"role": "system", "content": SYSTEM}, {"role": "user", "content": first["text"]}])
        record({"type": "start", "task_id": task_id, "episode_id": first["data"]["episode_id"], "model": model.label,
                "model_config": model.config, "limits": limits.__dict__, "harness_version": HARNESS_VERSION,
                "dispatch": info.get("dispatch"), "server_id": info.get("server_id"),
                "seed_given": first["data"].get("seed_given"), "lists": first["data"].get("lists"),
                "system": SYSTEM, "prompt": first["text"], "tools": tools})

        turn = charged = 0
        while charged < limits.max_turns:  # replies hit by an infrastructure failure are refunded (review 3, S3)
            turn += 1
            charged += 1
            counters["turns"] = turn
            try:
                reply = await asyncio.to_thread(model.complete, messages, tools)
            except ContextLimit as exc:
                if turn == 1:  # the environment's own first prompt did not fit: a deployment problem, not the model's
                    record({"type": "provider_error", "turn": turn, "error": f"first prompt rejected: {exc}"})
                    return finish(status="provider_error", reward=None)
                record({"type": "context_limit", "turn": turn, "error": str(exc)})
                return finish(status="no_submission", reward=0.0, end_reason="context_limit")
            except ProviderError as exc:
                record({"type": "provider_error", "turn": turn, "error": str(exc)})
                return finish(status="provider_error", reward=None)
            counters["model_seconds"] += reply.seconds
            for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
                counters[key] += reply.usage.get(key, 0)
            messages.append(sendable(reply))
            record({"type": "model", "turn": turn, "content": reply.content, "finish_reason": reply.finish_reason,
                    "served_model": reply.model, "seconds": reply.seconds, "usage": reply.usage,
                    "tool_calls": [c.__dict__ for c in reply.tool_calls]})
            if reply.finish_reason == "length":
                counters["truncated_replies"] += 1
                messages.append({"role": "user", "content": TRUNCATED})
                continue
            if reply.finish_reason == "content_filter":
                counters["filtered_replies"] += 1
                messages.append({"role": "user", "content": FILTERED})
                continue
            infra_this_turn = False
            if not reply.tool_calls:
                counters["no_tool_replies"] += 1
                messages.append({"role": "user", "content": NO_TOOL})
                continue
            for index, call in enumerate(reply.tool_calls):
                if index >= limits.max_calls_per_turn:
                    messages.append({"role": "tool", "tool_call_id": call.id,
                                     "content": f"Not executed: at most {limits.max_calls_per_turn} tool calls per reply."})
                    continue
                try:
                    arguments = parse_arguments(call.arguments)
                except Exception as exc:  # any unparseable model output is the model's format error (review 2, M3)
                    counters["bad_arguments"] += 1
                    text = f"Could not parse the arguments of {call.name} as a JSON object ({exc}). Nothing was executed."
                    messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
                    record({"type": "tool", "turn": turn, "name": call.name, "arguments": call.arguments,
                            "status": "bad_arguments", "text": text})
                    continue
                t0 = time.monotonic()
                step = await client.step(ToolCall(tool=call.name, arguments=arguments))
                seconds = round(time.monotonic() - t0, 3)
                obs = step.observation
                counters["tool_seconds"] += seconds
                counters["tool_calls"] += 1
                counters["experiments"] += call.name == "run_experiment" and obs["status"] == "ok"
                counters["writes"] += call.name == "write_file" and obs["status"] == "ok"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": obs["text"]})
                record({"type": "tool", "turn": turn, "name": call.name, "arguments": arguments, "status": obs["status"],
                        "text": obs["text"], "data": obs["data"], "remaining": obs["remaining_tool_calls"],
                        "done": step.done, "reward": step.reward, "seconds": seconds})
                if obs["status"] == "infra_error":
                    counters["infra_errors"] += 1
                    infra_this_turn = True
                status = tool_outcome(step.done, obs["data"], counters["infra_errors"])
                if status == "submitted":
                    verdict = obs["data"].get("verdict") or {}
                    return finish(status=status, reward=step.reward, solved=bool(verdict.get("solved")),
                                  final={"version": obs["data"].get("version"), "sha256": obs["data"].get("sha256"),
                                         "verdict": verdict, "learning_check": obs["data"].get("learning_check")})
                if status:
                    return finish(status=status, reward=None if status == "infra_error" else 0.0)
            if infra_this_turn:  # bounded: three infrastructure errors end the episode unscored
                charged -= 1
                counters["refunded_replies"] += 1
        return finish(status="no_submission", reward=0.0, end_reason="max_turns")
    except Exception as exc:  # connection loss, server crash, bugs: never count these against the model
        record({"type": "harness_error", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-2000:]})
        return finish(status="harness_error", reward=None)
