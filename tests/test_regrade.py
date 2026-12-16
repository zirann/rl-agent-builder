"""Regrade: stored programs and stored results scored again without any model (rlab/regrade.py).

Run archives are not published, so the rescore is checked on a minimal stored attempt: the trusted results that a
submit event keeps, without a transcript."""
import dataclasses
import json

import pytest

import rlab.envs as envs
from rlab.cli import main
from rlab.regrade import paired_runs, rescore
from rlab.tasks import load_tasks


def stored_attempt(batch, sample=0, submitted=True):
    """cliffwalking-build solved with mean return -13 on both runs (threshold -17), as its trace records it."""
    task = load_tasks()["cliffwalking-build"]
    runs = [{"name": name, "relabel": relabel, "budget": task.env.budget, "status": "ok", "error": None,
             "train": {"steps": 10, "episodes": 1, "seconds": 0.1, "curve": []},
             "eval": {"returns": [-13.0] * task.env.eval_episodes, "episodes": task.env.eval_episodes}}
            for name, relabel in (("standard", False), ("relabeled", True))]
    events = [{"type": "start", "task_id": task.id, "model": "scripted"}]
    if submitted:
        events.append({"type": "tool", "name": "submit", "status": "ok",
                       "data": {"version": 1, "runs": runs, "verdict": {"reward": 1.0, "solved": True}}})
    attempt = batch / f"{task.id}__s{sample}" / "attempt-1"
    attempt.mkdir(parents=True)
    (attempt / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    return attempt


def stricter_cliffwalking(monkeypatch):
    spec = envs.ENVS["CliffWalking-v1"]
    monkeypatch.setitem(envs.ENVS, "CliffWalking-v1", dataclasses.replace(spec, solved=-12.0))


def test_a_stored_verdict_is_reproduced_and_a_new_rule_reaches_it(tmp_path, monkeypatch):
    """Under unchanged rules the rescore gives back the recorded verdict. A stricter CliffWalking threshold turns the
    recorded solve into a miss, with no model and no sandbox."""
    attempt, tasks = stored_attempt(tmp_path), load_tasks()
    row = rescore(attempt, tasks)
    assert row["same"] and row["solved"] and row["reward"] == 1.0
    stricter_cliffwalking(monkeypatch)
    row = rescore(attempt, tasks)
    assert row["recorded_solved"] and not row["solved"] and not row["same"]


def test_the_command_rescores_submissions_and_lists_changed_verdicts(tmp_path, monkeypatch, capsys):
    stored_attempt(tmp_path, sample=0)
    stored_attempt(tmp_path, sample=1, submitted=False)  # nothing to rescore

    def regrade(*flags):
        with pytest.raises(SystemExit) as done:
            main(["regrade", str(tmp_path), *flags])
        assert done.value.code == 0
        return json.loads(capsys.readouterr().out)
    out = regrade()
    assert (out["submissions"], out["changed"], len(out["rows"])) == (1, 0, 1)
    stricter_cliffwalking(monkeypatch)
    out = regrade("--changed")
    assert (out["submissions"], out["changed"]) == (1, 1) and out["rows"][0]["attempt"].endswith("__s0/attempt-1")


def test_paired_runs_share_the_list_and_one_seed_per_pair():
    task = load_tasks()["pendulum-improve"]
    pairs = paired_runs(task, "development", seeds=3)
    assert len({p[0].train_seed for p in pairs}) == 3 and all(p[0].train_seed == p[1].train_seed for p in pairs)
    assert len({p[0].eval_seeds for p in pairs}) == 1 and all(p[0].budget == task.env.budget for p in pairs)
