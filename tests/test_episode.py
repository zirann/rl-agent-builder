"""End-to-end: scripted model -> harness -> OpenEnv WebSocket -> environment -> Docker sandbox -> verifier."""
import asyncio
from pathlib import Path

import pytest
from openenv.core.generic_client import GenericEnvClient

from rlab.harness import Limits, run_episode
from rlab.models import ProviderError, Scripted
from rlab.sandbox import Sandbox
from rlab.server import build_app, running
from rlab.tasks import Task

pytestmark = pytest.mark.docker
REFERENCE = (Path(__file__).parent / "fixtures" / "cliffwalking_qlearning.py").read_text()
BROKEN = REFERENCE.replace("s, _ = env.reset(seed=seed)", "s = env.reset(seed=seed)")
assert BROKEN != REFERENCE
TASKS = {
    "t-repair": Task("t-repair", "CliffWalking-v1", "repair", "test", starter=BROKEN),
    "t-build": Task("t-build", "CliffWalking-v1", "build", "test"),
}


async def episode(model, task_id="t-repair", max_tool_calls=20, limits=Limits()):
    events = []
    app = build_app(TASKS, Sandbox(cpus=(0, 1)), max_tool_calls=max_tool_calls)
    async with running(app) as url:
        async with GenericEnvClient(base_url=url, message_timeout_s=600) as client:
            summary = await run_episode(client, model, task_id, events.append, limits)
    return summary, events


def last_tool(events):
    return [e for e in events if e["type"] == "tool"][-1]


def tools(events):
    return [(e["name"], e["status"]) for e in events if e["type"] == "tool"]


def test_repair_episode_scores_the_fixed_file():
    model = Scripted([
        ("Run the starter to see what fails.", "run_experiment", {"budget": 2000}),
        ("reset() returns (obs, info); unpack it.", "write_file", {"content": REFERENCE}),
        ("Test the fix.", "run_experiment", {}),
        ("Solved in development; submit.", "submit", {}),
    ])
    summary, events = asyncio.run(episode(model))
    assert tools(events) == [("run_experiment", "ok"), ("write_file", "ok"), ("run_experiment", "ok"), ("submit", "ok")]
    first = next(e for e in events if e["type"] == "tool")
    assert "status code_error" in first["text"] and "line" in first["text"]
    assert summary["status"] == "submitted" and summary["scored"]
    assert summary["reward"] == 1.0 and summary["solved"]
    assert summary["final"]["version"] == 2
    final = last_tool(events)["data"]["verdict"]
    assert [r["mean_return"] for r in final["runs"]] == [-13.0, -13.0]


def test_submitting_the_broken_starter_scores_zero():
    summary, _ = asyncio.run(episode(Scripted([("Submit as is.", "submit", {})])))
    assert summary["status"] == "submitted" and summary["reward"] == 0.0 and not summary["solved"]


def test_tool_budget_and_format_errors_count_against_the_model():
    model = Scripted([("thinking only", None, None), ("bad", "run_experiment", {"budget": "lots"}),
                      ("read", "read_file", {}), ("again", "read_file", {})])
    summary, events = asyncio.run(episode(model, max_tool_calls=3))
    assert summary["status"] == "no_submission" and summary["reward"] == 0.0 and summary["scored"]
    assert summary["no_tool_replies"] == 1 and summary["tool_calls"] == 3
    assert last_tool(events)["data"]["end_reason"] == "tool_budget_exhausted"
    assert [e["type"] for e in events[-2:]] == ["transcript", "end"]


def test_unknown_tool_and_unparseable_arguments_are_explained():
    class Raw(Scripted):
        def complete(self, messages, tools):
            reply = super().complete(messages, tools)
            if reply.tool_calls and reply.tool_calls[0].name == "write_file":
                reply.tool_calls[0].arguments = '{"content": "unterminated'
            return reply
    model = Raw([("x", "delete_file", {}), ("y", "write_file", {"content": "x"}), ("z", "submit", {})])
    summary, events = asyncio.run(episode(model, task_id="t-build"))
    statuses = [e.get("status") for e in events if e["type"] == "tool"]
    assert statuses == ["invalid_tool", "bad_arguments", "ok"]
    assert summary["bad_arguments"] == 1 and summary["reward"] == 0.0


def test_malformed_arguments_go_back_to_the_provider_as_an_empty_object():
    """Independent review of candidate 5: the raw text stayed in the history, so a provider that refuses it would fail
    every later request and the episode would end unscored. vLLM 0.35.0 turns it into {} itself; the harness now does
    the same for every provider, and the trace keeps the raw text."""
    sent = []

    class Raw(Scripted):
        def complete(self, messages, tools):
            sent.append([m for m in messages if m["role"] == "assistant"])
            reply = super().complete(messages, tools)
            if reply.tool_calls and reply.tool_calls[0].name == "write_file":
                reply.tool_calls[0].arguments = '{"content": "unterminated'
            return reply
    summary, events = asyncio.run(episode(Raw([("w", "write_file", {"content": "x"}), ("s", "submit", {})]),
                                          task_id="t-build"))
    assert sent[1][0]["tool_calls"][0]["function"]["arguments"] == "{}"
    raw = next(e for e in events if e["type"] == "model")["tool_calls"][0]["arguments"]
    assert raw == '{"content": "unterminated' and summary["bad_arguments"] == 1 and summary["scored"]


@pytest.mark.parametrize("raw", ['{"x": NaN}', '{"x": 1e400}'])
def test_non_finite_numbers_in_arguments_are_the_models_format_error(raw):
    """Review 4, S3: Python's JSON accepts NaN, and 1e400 parses as inf, so such arguments counted as valid and went
    back to the provider unchanged; a strict provider would then reject every request and the episode end unscored."""
    sent = []

    class Raw(Scripted):
        def complete(self, messages, tools):
            sent.append([m for m in messages if m["role"] == "assistant"])
            reply = super().complete(messages, tools)
            if reply.tool_calls and reply.tool_calls[0].name == "read_file":
                reply.tool_calls[0].arguments = raw
            return reply
    summary, _ = asyncio.run(episode(Raw([("r", "read_file", {}), ("s", "submit", {})])))
    assert summary["bad_arguments"] == 1 and summary["scored"]
    assert sent[1][0]["tool_calls"][0]["function"]["arguments"] == "{}"


def test_provider_failure_is_unscored():
    class Down:
        label, model, config = "down", "down", {}

        def complete(self, messages, tools):
            raise ProviderError("HTTP 503")
    summary, events = asyncio.run(episode(Down()))
    assert summary["status"] == "provider_error" and summary["reward"] is None and not summary["scored"]


def test_concurrent_episodes_do_not_share_files():
    fixed = Scripted([("fix", "write_file", {"content": REFERENCE}), ("go", "submit", {})], label="a")
    broken = Scripted([("go", "submit", {})], label="b")

    async def both():
        app = build_app(TASKS, Sandbox(cpus=(0, 1)))
        async with running(app) as url:
            async def one(model):
                events = []
                async with GenericEnvClient(base_url=url, message_timeout_s=600) as client:
                    return await run_episode(client, model, "t-repair", events.append)
            return await asyncio.gather(one(fixed), one(broken))
    a, b = asyncio.run(both())
    assert (a["reward"], b["reward"]) == (1.0, 0.0)


def test_truncated_reply_costs_a_turn_and_the_episode_continues():
    from rlab.models import Reply

    class Truncating(Scripted):
        first = True

        def complete(self, messages, tools):
            if self.first:
                self.first = False
                return Reply("def train(env, budget, seed):\n    x = [", [], "length", "t", 0.0, {})
            return super().complete(messages, tools)
    summary, events = asyncio.run(episode(Truncating([("submit as is", "submit", {})])))
    assert summary["truncated_replies"] == 1 and summary["status"] == "submitted" and summary["scored"]
    transcript = next(e for e in events if e["type"] == "transcript")["messages"]
    assert "cut off at the output-token limit" in transcript[3]["content"]


def test_context_overflow_is_scored_as_no_submission():
    """Once the model's own turns have grown the conversation, running out of context is its outcome. (The first
    prompt not fitting is a deployment problem: tests/test_attribution.py.)"""
    from rlab.models import ContextLimit

    class Overflowing(Scripted):
        def complete(self, messages, tools):
            if len(messages) > 2:
                raise ContextLimit("maximum context length is 65536 tokens")
            return super().complete(messages, tools)
    summary, _ = asyncio.run(episode(Overflowing([("look", "read_file", {})])))
    assert summary["status"] == "no_submission" and summary["scored"] and summary["reward"] == 0.0
    assert summary["end_reason"] == "context_limit" and summary["turns"] == 2


def test_lone_surrogate_in_tool_arguments_is_a_format_error_not_a_crash():
    class Raw(Scripted):
        def complete(self, messages, tools):
            reply = super().complete(messages, tools)
            if reply.tool_calls and reply.tool_calls[0].name == "write_file":
                reply.tool_calls[0].arguments = '{"content": "def train(e, b, s):\\n    pass  # \\ud800\\n"}'
            return reply
    summary, events = asyncio.run(episode(Raw([("w", "write_file", {"content": "x"}), ("s", "submit", {})]),
                                          task_id="t-build"))
    assert summary["status"] == "submitted" and summary["bad_arguments"] == 1 and summary["scored"]


def test_deeply_nested_arguments_are_a_format_error_not_an_abstention():
    class Nested(Scripted):
        def complete(self, messages, tools):
            reply = super().complete(messages, tools)
            if reply.tool_calls and reply.tool_calls[0].name == "read_file":
                reply.tool_calls[0].arguments = '{"x": ' + "[" * 3000 + "]" * 3000 + "}"
            return reply
    summary, _ = asyncio.run(episode(Nested([("r", "read_file", {}), ("s", "submit", {})])))
    assert summary["status"] == "submitted" and summary["scored"] and summary["bad_arguments"] == 1


def test_the_report_prompt_states_the_verified_outcome():
    from rlab.report import narrative

    class Capture:
        def complete(self, messages, tools):
            self.prompt = messages[-1]["content"]
            return type("Reply", (), {"content": "report"})()

    transcript = {"type": "transcript", "messages": [{"role": "user", "content": "task"}]}
    for end, expected in (({"status": "no_submission", "reward": 0.0, "solved": False}, "you did not submit"),
                          ({"status": "submitted", "reward": 0.99966, "solved": False}, "score was 0.999, not solved"),
                          ({"status": "submitted", "reward": 1.0, "solved": True}, "score was 1.000, solved")):
        model = Capture()
        narrative(model, [transcript, {"type": "end", **end}])
        assert expected in model.prompt and model.prompt.endswith("Do not call tools.")
