"""Distillation export: train-split only, solved only, exact transcript cut after the submit turn."""
import json

import pytest

from rlab.distill import export
from rlab.tasks import Task

TASKS = {"tr": Task("tr", "CliffWalking-v1", "build", "train"), "te": Task("te", "CliffWalking-v1", "build", "test")}
SUBMIT = {"role": "assistant", "content": "Submit.", "tool_calls": [
    {"id": "c2", "type": "function", "function": {"name": "submit", "arguments": "{}"}}]}


def episode(root, task_id, sample, solved, reward=1.0, status="submitted"):
    d = root / f"{task_id}__s{sample}" / "attempt-1"
    d.mkdir(parents=True)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
                {"role": "assistant", "content": "Write.", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": '{"content": "x"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "Saved"}, SUBMIT,
                {"role": "tool", "tool_call_id": "c2", "content": "Final score: 1.0"}]
    events = [{"type": "start"}, {"type": "transcript", "messages": messages, "tools": [{"type": "function"}]},
              {"type": "end"}]
    (d / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    (d / "result.json").write_text(json.dumps({"status": status, "scored": True, "reward": reward, "solved": solved}))


def test_keeps_only_solved_train_episodes_and_cuts_after_submit(tmp_path):
    batch = tmp_path / "teacher"
    episode(batch, "tr", 0, solved=True)
    episode(batch, "tr", 1, solved=False, reward=0.4)
    episode(batch, "tr", 2, solved=False, reward=0.0, status="no_submission")
    stats = export([batch], TASKS, tmp_path / "sft.jsonl")
    rows = [json.loads(line) for line in (tmp_path / "sft.jsonl").read_text().splitlines()]
    assert stats["examples"] == 1 and len(rows) == 1
    assert rows[0]["messages"][-1] == SUBMIT and rows[0]["tools"] == [{"type": "function"}]
    assert [s["kept"] for s in stats["sources"]] == [True, False, False]


def test_refuses_test_split_episodes(tmp_path):
    batch = tmp_path / "teacher"
    episode(batch, "tr", 0, solved=True)
    episode(batch, "te", 0, solved=True)
    with pytest.raises(ValueError, match="train-only"):
        export([batch], TASKS, tmp_path / "sft.jsonl")
