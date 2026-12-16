"""Distillation export uses the same batch records as resume and regrade."""
import json

import pytest

from rlab.distill import export
from rlab.models import Scripted
from rlab.report import load
from rlab.tasks import Task
from test_batch import batch, solver

TASKS = {"tr": Task("tr", "CliffWalking-v1", "build", "train"), "te": Task("te", "CliffWalking-v1", "build", "test")}


def test_keeps_only_solved_train_episodes_and_cuts_after_submit(tmp_path):
    root = tmp_path / "teacher"
    models = iter([solver(), Scripted([("test", "write_file", {"content": "# bad"}), ("done", "submit", {})]),
                   Scripted([("wait", None, None)] * 30)])
    results = batch(root, lambda: next(models), [("tr", i) for i in range(3)], concurrency=1, tasks=TASKS)
    assert [(r["status"], r["solved"]) for r in results] == [
        ("submitted", True), ("submitted", False), ("no_submission", False)]
    stats = export([root], TASKS, tmp_path / "sft.jsonl")
    rows = list(map(json.loads, (tmp_path / "sft.jsonl").read_text().splitlines()))
    transcript = next(e for e in load(root / "tr__s0" / "attempt-1") if e["type"] == "transcript")
    assert stats["examples"] == 1 and len(rows) == 1
    assert rows[0]["messages"] == transcript["messages"][:-1] and rows[0]["tools"] == transcript["tools"]
    assert rows[0]["messages"][-1]["tool_calls"][0]["function"]["name"] == "submit"
    assert [s["kept"] for s in stats["sources"]] == [True, False, False]


def test_refuses_test_split_episodes(tmp_path):
    root = tmp_path / "teacher"
    batch(root, solver, [("tr", 0), ("te", 0)], tasks=TASKS)
    with pytest.raises(ValueError, match="train-only"):
        export([root], TASKS, tmp_path / "sft.jsonl")


def test_inconsistent_solve_never_becomes_training_data(tmp_path):
    root, out = tmp_path / "teacher", tmp_path / "sft.jsonl"
    batch(root, solver, [("tr", 0)], tasks=TASKS)
    result = root / "tr__s0" / "attempt-1" / "result.json"
    result.write_text(json.dumps({**json.loads(result.read_text()), "reward": 0.25}))
    with pytest.raises(ValueError, match="end event"):
        export([root], TASKS, out)
    assert not out.exists()


@pytest.mark.parametrize("index", [0, 1, 2, 3, 4])
def test_export_reconciles_each_message_with_the_events(tmp_path, index):
    from rlab.models import Reply, ToolCallRequest

    class Two(Scripted):
        def complete(self, messages, tools):
            return Reply("plan", [ToolCallRequest("repeat", "write_file", '{"content": "# GOOD"}'),
                                  ToolCallRequest("repeat", "submit", "{}")], "tool_calls", self.label, 0.0)

    root, out = tmp_path / "batch", tmp_path / "edited.jsonl"
    batch(root, lambda: Two([]), [("tr", 0)], tasks=TASKS)
    assert export([root], TASKS, tmp_path / "good.jsonl")["examples"] == 1
    d = root / "tr__s0" / "attempt-1"
    events = load(d)
    # Also exercise the semantic check on unsealed archives. Avoid relying on the checksum alone.
    for event in events:
        event.pop("sample", None)
        event.pop("event_sha256", None)
    (d / "result.json").write_text(json.dumps(events[-1]))
    transcript = next(e for e in events if e["type"] == "transcript")
    if index == 2:
        transcript["messages"][index]["tool_calls"][0]["function"]["arguments"] = '{"content":"BAD"}'
    else:
        transcript["messages"][index]["content"] = "not the event"
    (d / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    with pytest.raises(ValueError):
        export([root], TASKS, out)
    assert not out.exists()
