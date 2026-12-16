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
