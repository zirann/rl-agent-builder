"""Batch runner and metrics: resume, bounded retries of unscored attempts, isolation, concurrency.

Uses a fake sandbox so these tests exercise scheduling logic only; tests/test_episode.py covers Docker.
"""
import asyncio
import json
import os
import threading
import time

import pytest
from pathlib import Path

from rlab.harness import Limits
from rlab.metrics import collect, compare, summarize
from rlab.models import ProviderError, Scripted
from rlab.runs import run_batch
from rlab.sandbox import JobResult
from rlab.server import build_app, running
from rlab.tasks import Task

TASKS = {f"t{i}": Task(f"t{i}", "CliffWalking-v1", "build", "test") for i in range(4)}


def start_event(key):
    return {"type": "start", "task_id": key, "dispatch": TASKS[key].dispatch(), "limits": Limits().__dict__,
            "model": "good", "model_config": solver().config}


class FakeSandbox:
    """'GOOD' in the source solves the task; anything else crashes."""
    slots = 2

    def run(self, source, env, runs, queue_timeout=0):
        good = "GOOD" in source
        out = [{"name": r.name, "relabel": r.relabel, "budget": r.budget, "status": "ok" if good else "code_error",
                "error": None if good else "Traceback: boom", "train": {"steps": 10, "episodes": 1, "seconds": 0.1, "curve": []},
                "eval": {"returns": [-13.0] * len(r.eval_seeds), "episodes": len(r.eval_seeds)} if good else None}
               for r in runs]
        return JobResult(None, out, 0.0, 0.01, 0)


def solver(label="good", delay=0.0, gauge=None):
    class Model(Scripted):
        def complete(self, messages, tools):
            if gauge is not None:
                with gauge["lock"]:
                    gauge["now"] += 1
                    gauge["peak"] = max(gauge["peak"], gauge["now"])
            time.sleep(delay)
            if gauge is not None:
                with gauge["lock"]:
                    gauge["now"] -= 1
            return super().complete(messages, tools)
    return Model([("write", "write_file", {"content": "# GOOD\n"}), ("go", "submit", {})], label=label)


def batch(tmp_path, factory, jobs, concurrency=4, retries=2, timeout=60, identity=None, tasks=None):
    """Runs in a daemon thread with a deadline: an unbounded retry loop fails the test instead of hanging it, even a
    loop that never yields to the event loop (the pre-fix runner spun that way on an unwritable directory)."""
    async def go():
        async with running(build_app(tasks or TASKS, FakeSandbox())) as url:
            return await run_batch(url, factory, jobs, tmp_path, concurrency, retries, Limits(), log=lambda *_: None,
                                   identity=identity)
    box = {}

    def target():
        try:
            box["result"] = asyncio.run(go())
        except BaseException as exc:
            box["error"] = exc
    worker = threading.Thread(target=target, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        pytest.fail(f"run_batch did not finish within {timeout} s: unbounded retries")
    if "error" in box:
        raise box["error"]
    return box["result"]


def test_resume_skips_finished_jobs_and_keeps_partial_attempts(tmp_path):
    first = batch(tmp_path, solver, [("t0", 0), ("t1", 0)])
    assert [r["solved"] for r in first] == [True, True]
    crashed = tmp_path / "t2__s0" / "attempt-1"  # simulate a process killed mid-episode
    crashed.mkdir(parents=True)
    (crashed / "trace.jsonl").write_text(json.dumps(start_event("t2")) + "\n")
    calls = []
    results = batch(tmp_path, lambda: calls.append(1) or solver(), [("t0", 0), ("t1", 0), ("t2", 0)])
    assert len(calls) == 1 and all(r["solved"] for r in results)
    assert (crashed / "trace.jsonl").exists() and not (crashed / "result.json").exists()
    assert (tmp_path / "t2__s0" / "attempt-2" / "result.json").exists()
    assert not (tmp_path / "t0__s0" / "attempt-2").exists()


def test_unscored_attempts_are_retried_and_preserved(tmp_path):
    made = []

    class Flaky:
        label, model, config = "flaky", "flaky", {}

        def complete(self, messages, tools):
            raise ProviderError("HTTP 503")

    def factory():
        made.append(1)
        return Flaky() if len(made) == 1 else solver()
    result, = batch(tmp_path, factory, [("t0", 0)])
    assert result["status"] == "submitted" and result["solved"]
    first = json.loads((tmp_path / "t0__s0" / "attempt-1" / "result.json").read_text())
    assert first["status"] == "provider_error" and not first["scored"]
    row, = collect(tmp_path)
    assert row["attempts"] == 2 and row["unscored_attempts"] == ["provider_error"]


def test_retries_are_bounded(tmp_path):
    class Down:
        label, model, config = "down", "down", {}

        def complete(self, messages, tools):
            raise ProviderError("HTTP 503")
    result, = batch(tmp_path, Down, [("t0", 0)], retries=1)
    assert result["status"] == "provider_error"
    assert sorted(p.name for p in (tmp_path / "t0__s0").iterdir()) == ["attempt-1", "attempt-2"]


def test_a_crashing_episode_does_not_affect_others(tmp_path):
    class Buggy:
        label, model, config = "buggy", "buggy", {}

        def complete(self, messages, tools):
            raise RuntimeError("unexpected bug in a model adapter")
    picks = iter([Buggy(), solver(), solver(), Buggy(), Buggy()])
    results = batch(tmp_path, lambda: next(picks), [("t0", 0), ("t1", 0)], retries=1)
    by_task = {r["task_id"]: r for r in results}
    statuses = sorted(r["status"] for r in results)
    assert statuses in (["harness_error", "submitted"], ["submitted", "submitted"])
    assert any(r["solved"] for r in by_task.values())


def test_concurrency_is_bounded(tmp_path):
    gauge = {"now": 0, "peak": 0, "lock": threading.Lock()}
    jobs = [(t, k) for t in TASKS for k in range(2)]
    results = batch(tmp_path, lambda: solver(delay=0.2, gauge=gauge), jobs, concurrency=3)
    assert len(results) == 8 and all(r["solved"] for r in results)
    assert 2 <= gauge["peak"] <= 3


def test_metrics_exclude_unscored_and_pair_by_task():
    rows = [{"task_id": "a", "sample": 0, "scored": True, "reward": 1.0, "solved": True, "status": "submitted",
             "unscored_attempts": []},
            {"task_id": "a", "sample": 1, "scored": True, "reward": 0.5, "solved": False, "status": "submitted",
             "unscored_attempts": []},
            {"task_id": "b", "sample": 0, "scored": True, "reward": 0.0, "solved": False, "status": "no_submission",
             "unscored_attempts": ["provider_error"]},
            {"task_id": "c", "sample": 0, "scored": False, "reward": None, "solved": False, "status": "infra_error",
             "unscored_attempts": ["infra_error"]}]
    s = summarize(rows)
    assert s["scored"] == 3 and s["unscored"] == {"infra_error": 1} and s["solved"]["count"] == 1
    assert abs(s["reward"]["mean"] - (0.75 + 0.0) / 2) < 1e-9  # task-weighted: task a mean 0.75, task b 0
    assert s["reward"]["low"] <= s["reward"]["mean"] <= s["reward"]["high"]
    better = [dict(r, reward=1.0, solved=True) if r["task_id"] == "b" else r for r in rows]
    c = compare(rows, better)
    assert c["pairs"] == 3 and c["solved_new_only"] == 1 and c["solved_base_only"] == 0
    assert c["reward_diff"]["mean"] > 0
    assert summarize([rows[3]]).get("solved") is None  # zero scored: no rate


def test_trajectory_quality_is_recomputed_from_the_trace(tmp_path):
    from rlab.metrics import trajectory_quality

    def experiment(version, budget, ok):
        status = "ok" if ok else "code_error"
        return {"type": "tool", "name": "run_experiment", "status": "ok",
                "data": {"version": version, "budget": budget,
                         "verdict": {"runs": [{"status": status}, {"status": status}]}}}
    events = [{"type": "start"},
              {"type": "tool", "name": "write_file", "status": "ok", "data": {"version": 1}},
              experiment(1, 1000, ok=False),
              {"type": "tool", "name": "write_file", "status": "ok", "data": {"version": 2}},
              {"type": "tool", "name": "write_file", "status": "ok", "data": {"version": 3}},  # untested overwrite
              experiment(3, 1000, ok=True),
              experiment(3, 1000, ok=True),                                                   # identical repeat
              {"type": "tool", "name": "submit", "status": "ok", "data": {"version": 3, "verdict": {}}},
              {"type": "end"}]
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    q = trajectory_quality(tmp_path)
    assert q == {"tested_before_submit": True, "crashed_experiments": 1, "crashed_experiments_fixed_later": 1,
                 "recovered_after_crash": 1.0, "untested_overwrites": 1, "repeated_experiments": 1}
    events[-2]["data"]["version"] = 2  # submitting the untested version 2
    (tmp_path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    assert trajectory_quality(tmp_path)["tested_before_submit"] is False


def test_test_split_slices_are_derived_from_the_train_split():
    from rlab.metrics import grouped
    tasks = {"a": Task("a", "CartPole-v1", "build", "train"),
             "b": Task("b", "CartPole-v1", "repair", "test", starter="x"),
             "c": Task("c", "Acrobot-v1", "build", "test")}
    rows = [{"task_id": t, "sample": 0, "scored": True, "reward": 1.0, "solved": True, "status": "submitted",
             "unscored_attempts": []} for t in ("a", "b", "c")]
    g = grouped(rows, tasks)
    assert g["slice=in-distribution env"]["scored"] == 1 and g["slice=held-out env"]["scored"] == 1
    assert "slice=in-distribution env" not in {k for k, v in g.items() if v["planned"] == 0}


def test_retry_limit_survives_a_resume(tmp_path):
    class Down:
        label, model, config = "down", "down", {}

        def complete(self, messages, tools):
            raise ProviderError("HTTP 503")
    batch(tmp_path, Down, [("t0", 0)], retries=1)
    batch(tmp_path, Down, [("t0", 0)], retries=1)  # a resume must not grant fresh retries
    assert sorted(p.name for p in (tmp_path / "t0__s0").iterdir()) == ["attempt-1", "attempt-2"]


def test_missing_jobs_and_excluded_pairs_are_reported(tmp_path):
    batch(tmp_path, solver, [("t0", 0)])
    rows = collect(tmp_path, expected=[("t0", 0), ("t1", 0)])
    assert {r["task_id"]: r["status"] for r in rows} == {"t0": "submitted", "t1": "missing"}
    s = summarize(rows)
    assert s["planned"] == 2 and s["scored"] == 1 and s["unscored"] == {"missing": 1}
    c = compare(rows, [dict(r, scored=True, reward=1.0, solved=True) for r in rows])
    assert c["pairs"] == 1 and c["excluded"]["unscored_or_missing_in_base"] == 1


@pytest.mark.parametrize("pending", ["missing", "unfinished"])
def test_scorecard_rejects_incomplete_runs(tmp_path, pending):
    from scripts.scorecard import DATA, outcomes

    csv = tmp_path / "incomplete.csv"
    csv.write_text((DATA / "episodes.csv").read_text().replace(",no_submission,", f",{pending},", 1))
    with pytest.raises(ValueError, match="Invalid outcome"):
        outcomes(csv)


def test_decision_profile_counts_a_solved_last_call_and_identical_write_loops(tmp_path):
    from rlab.metrics import decision_profile

    def episode(name, calls):
        d = tmp_path / name
        d.mkdir()
        lines = [{"type": "tool", "name": tool, "arguments": {"content": content} if tool == "write_file" else {},
                  "data": {"verdict": {"solved": solved}} if tool == "run_experiment" else {}}
                 for tool, content, solved in calls]
        (d / "trace.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
        return {"scored": True, "dir": str(d)}

    w, run, ok, sub = ("write_file", "a", None), ("run_experiment", None, False), ("run_experiment", None, True), ("submit", None, None)
    rows = [episode("stops", [w, ok, sub]), episode("keeps_going", [w, ok, w, ok]), episode("loops", [w] * 5 + [run])]
    d = decision_profile(rows)
    assert d["reached_solved_experiment"] == 2 and d["identical_write_loops"] == 1
    assert d["after_solved"] == {"submit": 1, "write_file": 1, "(episode ended)": 1} and d["submit_after_solved"] == "1/3"
    assert d["repeated_identical_writes"] == "4/13"  # writes separated by an experiment are not repeats


def test_an_unscored_final_attempt_is_not_counted_as_retried():
    rows = [{"task_id": "a", "status": "submitted", "scored": True, "reward": 1.0, "unscored_attempts": ["provider_error"]},
            {"task_id": "b", "status": "provider_error", "scored": False, "unscored_attempts": ["provider_error"] * 3},
            {"task_id": "c", "status": "missing", "scored": False, "unscored_attempts": []}]
    assert summarize(rows)["retried_unscored_attempts"] == 3


class BadSubmitFirst(Scripted):
    """First reply: submit with arguments that are not JSON (the model's format error)."""
    def complete(self, messages, tools):
        if not getattr(self, "sent", False):
            self.sent = True
            from rlab.models import Reply, ToolCallRequest
            return Reply("", [ToolCallRequest("x", "submit", "{")], "tool_calls", "local", 0.0, {})
        return super().complete(messages, tools)


def test_a_bad_submit_call_does_not_lose_the_later_valid_submission(tmp_path):
    """review 3, S2: the bad call's tool event has no data, and building agent.py from it used to raise KeyError
    before result.json was written."""
    steps = [("write", "write_file", {"content": "# GOOD\n"}), ("go", "submit", {})]
    result, = batch(tmp_path, lambda: BadSubmitFirst(steps), [("t0", 0)], retries=0, timeout=20)
    attempt = tmp_path / "t0__s0" / "attempt-1"
    saved = json.loads((attempt / "result.json").read_text())
    assert result["status"] == saved["status"] == "submitted" and saved["reward"] == 1.0 and saved["bad_arguments"] == 1
    assert (attempt / "agent.py").read_text() == "# GOOD\n" and (attempt / "report.md").exists()


def test_every_failure_path_uses_up_the_retry_limit(tmp_path):
    """review 3, S2: a factory that raises, and run_to_dir raising after the episode, must not loop forever."""
    made = []

    def broken_factory():
        made.append(1)
        if len(made) > 10:
            raise SystemExit("unbounded retries")  # the test's own stop, should never trigger
        raise ConnectionError("model endpoint misconfigured")
    result, = batch(tmp_path / "factory", broken_factory, [("t0", 0)], retries=2, timeout=20)
    assert len(made) == 3 and result["status"] == "harness_error" and not result["scored"]
    assert sorted(p.name for p in (tmp_path / "factory" / "t0__s0").iterdir()) == ["attempt-1", "attempt-2", "attempt-3"]

    import rlab.runs as runs
    original, calls = runs.run_to_dir, []

    async def exploding(*args, **kwargs):
        calls.append(1)
        if len(calls) > 10:
            raise SystemExit("unbounded retries")
        raise KeyError("data")
    runs.run_to_dir = exploding
    try:
        result, = batch(tmp_path / "raises", solver, [("t0", 0)], retries=1, timeout=20)
    finally:
        runs.run_to_dir = original
    assert len(calls) == 2 and not result["scored"]


def test_an_unwritable_run_directory_stops_the_batch(tmp_path):
    """Retrying cannot fix a disk problem: the batch must stop at once, not loop until the timeout."""
    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(Exception) as stopped:
            batch(locked, solver, [("t0", 0), ("t1", 0)], retries=5, timeout=20)
    finally:
        locked.chmod(0o700)
    assert type(stopped.value).__name__ == "StorageError", repr(stopped.value)


def _break_views_fallback(monkeypatch):
    import rlab.runs as runs

    def load(out):  # the views fail, and so does writing views_error.txt
        (out / "views_error.txt").mkdir()
        raise RuntimeError("views broke")
    monkeypatch.setattr(runs, "load", load)


def _raise_after_the_outcome(monkeypatch):
    import rlab.runs as runs

    def write_views(out):
        raise RuntimeError("anything after result.json")
    monkeypatch.setattr(runs, "write_views", write_views)


@pytest.mark.parametrize("breakage", [_break_views_fallback, _raise_after_the_outcome])
def test_an_outcome_on_disk_is_never_rerun(tmp_path, monkeypatch, breakage):
    """Independent review of candidate 5: a failure after result.json used to send the job to a fresh attempt, so a
    scored outcome was redrawn."""
    breakage(monkeypatch)
    calls = []
    result, = batch(tmp_path, lambda: calls.append(1) or solver(), [("t0", 0)], retries=2, timeout=20)
    assert result["status"] == "submitted" and result["solved"] and len(calls) == 1
    assert sorted(p.name for p in (tmp_path / "t0__s0").iterdir()) == ["attempt-1"]


def test_a_trace_that_cannot_be_written_stops_the_batch(tmp_path, monkeypatch):
    """Independent review of candidate 5: an OSError from the trace used to become a lost attempt and a retry."""
    real_open = Path.open

    class FullDisk:
        def __init__(self, f):
            self.f, self.writes = f, 0

        def write(self, text):
            self.writes += 1
            if self.writes > 2:
                raise OSError(28, "No space left on device")
            return self.f.write(text)

        def flush(self):
            self.f.flush()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

    def open_(self, mode="r", *args, **kwargs):
        f = real_open(self, mode, *args, **kwargs)
        return FullDisk(f) if self.name == "trace.jsonl" else f
    monkeypatch.setattr(Path, "open", open_)
    with pytest.raises(Exception) as stopped:
        batch(tmp_path, solver, [("t0", 0)], retries=2, timeout=20)
    assert type(stopped.value).__name__ == "StorageError", repr(stopped.value)
    job = tmp_path / "t0__s0"
    assert sorted(p.name for p in job.iterdir()) == ["attempt-1"] and not (job / "attempt-1" / "result.json").exists()


def test_an_attempt_lost_without_an_outcome_counts_after_a_resume(tmp_path, monkeypatch):
    """Independent review of candidate 5: a lost attempt was counted only in memory, so every resume rerun it."""
    import rlab.runs as runs
    calls = []

    async def exploding(*args, **kwargs):
        calls.append(1)
        if len(calls) > 10:
            raise SystemExit("unbounded retries")
        raise KeyError("data")
    monkeypatch.setattr(runs, "run_to_dir", exploding)
    for _ in range(3):
        result, = batch(tmp_path, solver, [("t0", 0)], retries=1, timeout=20)
        assert result["status"] == "harness_error" and not result["scored"]
    assert len(calls) == 2


def test_an_outcome_is_kept_when_cancelled_while_the_session_closes(tmp_path, monkeypatch):
    """Independent review of candidate 5: a StorageError elsewhere cancels the batch's other episodes; one that had
    finished but was still closing its session lost its outcome, and a resume redrew it."""
    import rlab.runs as runs

    class Closing(runs.GenericEnvClient):
        async def __aexit__(self, *exc):
            await super().__aexit__(*exc)
            raise asyncio.CancelledError
    monkeypatch.setattr(runs, "GenericEnvClient", Closing)

    async def go():
        async with running(build_app(TASKS, FakeSandbox())) as url:
            with pytest.raises(asyncio.CancelledError):
                await runs.run_to_dir(url, solver(), "t0", tmp_path / "a")
    asyncio.run(go())
    saved = json.loads((tmp_path / "a" / "result.json").read_text())
    assert saved["status"] == "submitted" and saved["reward"] == 1.0


def test_an_outcome_in_the_trace_is_recovered_not_redrawn(tmp_path, monkeypatch):
    """Review 4, S2: the end event reached the trace but renaming result.json failed; the resume treated the attempt
    as unfinished, drew the episode again and kept the new score."""
    import rlab.runs as runs
    real = os.replace

    def full_disk(src, dst):
        if Path(dst).name == "result.json":
            raise OSError(28, "No space left on device")
        return real(src, dst)
    monkeypatch.setattr(runs.os, "replace", full_disk)
    with pytest.raises(Exception) as stopped:
        batch(tmp_path, solver, [("t0", 0)], retries=0, timeout=20)
    assert type(stopped.value).__name__ == "StorageError", repr(stopped.value)
    monkeypatch.setattr(runs.os, "replace", real)
    calls = []
    result, = batch(tmp_path, lambda: calls.append(1) or solver(), [("t0", 0)], retries=0, timeout=20)
    assert calls == [] and result["status"] == "submitted" and result["reward"] == 1.0
    assert sorted(p.name for p in (tmp_path / "t0__s0").iterdir()) == ["attempt-1"]
    assert json.loads((tmp_path / "t0__s0" / "attempt-1" / "result.json").read_text())["reward"] == 1.0


def test_a_second_writer_is_refused(tmp_path):
    """Review 4, S2: two writers on one batch directory both wrote attempts, and the later one replaced the score."""
    import fcntl
    holder = (tmp_path / ".batch.lock").open("a")
    fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)  # stands in for another process holding the batch
    try:
        with pytest.raises(Exception) as refused:
            batch(tmp_path, solver, [("t0", 0)], timeout=20)
    finally:
        holder.close()
    assert type(refused.value).__name__ == "BatchLocked", repr(refused.value)
    assert not (tmp_path / "t0__s0").exists()
    with pytest.raises(ValueError, match="appears twice"):  # two jobs on one directory inside one batch
        batch(tmp_path, solver, [("t0", 0), ("t0", 0)], timeout=20)


def test_a_model_that_cannot_be_created_leaves_a_trace(tmp_path):
    """Review 4, S2: the failure record had a result.json but no trace.jsonl."""
    def broken():
        raise ConnectionError("model endpoint misconfigured")
    result, = batch(tmp_path, broken, [("t0", 0)], retries=0, timeout=20)
    attempt = tmp_path / "t0__s0" / "attempt-1"
    events = [json.loads(line) for line in (attempt / "trace.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events][-2:] == ["harness_error", "end"] and "misconfigured" in events[-2]["error"]
    assert events[-1] == json.loads((attempt / "result.json").read_text()) == result


def test_interrupted_attempts_are_rerun_a_bounded_number_of_times(tmp_path):
    """An attempt killed mid-episode leaves no outcome and is rerun on resume; after three such attempts the job
    stops instead of spending model calls on every restart."""
    job = tmp_path / "t0__s0"
    for n in (1, 2, 3):
        (job / f"attempt-{n}").mkdir(parents=True)
        (job / f"attempt-{n}" / "trace.jsonl").write_text(json.dumps(start_event("t0")) + "\n")
    calls = []
    result, = batch(tmp_path, lambda: calls.append(1) or solver(), [("t0", 0)], timeout=20)
    assert calls == [] and result["status"] == "harness_error" and "interrupted" in result["error"]


def test_a_changed_script_is_a_different_model(tmp_path):
    """Review 4, I4: a script file edited in place kept its path, label and step count, so a resumed batch reused the
    old script's results as the new one's."""
    steps = [("write", "write_file", {"content": "# GOOD\n"}), ("go", "submit", {})]
    edited = [("write", "write_file", {"content": "# BAD\n"}), ("go", "submit", {})]
    first, second = Scripted(steps, label="s"), Scripted(edited, label="s")
    assert first.config != second.config
    batch(tmp_path, lambda: Scripted(steps, label="s"), [("t0", 0)], timeout=20,
          identity={"model": "scripted:fixture.json", "model_config": first.config})
    with pytest.raises(Exception) as refused:
        batch(tmp_path, lambda: Scripted(edited, label="s"), [("t0", 0)], timeout=20,
              identity={"model": "scripted:fixture.json", "model_config": second.config})
    assert type(refused.value).__name__ == "ConfigMismatch", repr(refused.value)


def test_a_batch_refuses_to_resume_under_another_configuration(tmp_path):
    """review 3, I8: resuming E4's directory with another model returned its 42 old results without running any."""
    from rlab.runs import ConfigMismatch
    first = batch(tmp_path, solver, [("t0", 0)], identity={"model": "a"})
    assert first[0]["solved"]
    manifest = json.loads((tmp_path / "batch.json").read_text())
    assert manifest["config"]["client"] == {"model": "a"} and manifest["config"]["server"]["tasks"]
    made = []
    with pytest.raises(ConfigMismatch, match="client"):
        batch(tmp_path, lambda: made.append(1) or solver(), [("t0", 0), ("t1", 0)], identity={"model": "b"})
    other_tasks = {**TASKS, "t9": Task("t9", "CliffWalking-v1", "build", "test")}
    with pytest.raises(ConfigMismatch, match="server"):
        batch(tmp_path, lambda: made.append(1) or solver(), [("t0", 0)], identity={"model": "a"}, tasks=other_tasks)
    assert made == []
    again = batch(tmp_path, lambda: made.append(1) or solver(), [("t0", 0), ("t1", 0)], identity={"model": "a"})
    assert len(made) == 1 and all(r["solved"] for r in again)  # same configuration: only the new job runs


def test_a_directory_without_a_manifest_is_not_resumed(tmp_path):
    from rlab.runs import ConfigMismatch
    batch(tmp_path, solver, [("t0", 0)])  # no identity: the library call of old, writes no manifest
    with pytest.raises(ConfigMismatch, match="no batch.json"):
        batch(tmp_path, solver, [("t0", 0)], identity={"model": "a"})


def test_the_concurrency_check_detects_swapped_results():
    """review 3, I10: the old check had two programs, so results swapped two places apart still matched. Every
    observable is now unique per session, and a shifted match must fail for every session."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("reliability", Path(__file__).parent.parent / "scripts" / "reliability.py")
    rel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rel)
    n = 8
    expected = [rel.session_expectation(k) for k in range(n)]
    observed = [{"sha256": e["sha256"], "reward": e["reward"], "logs": [f"... {e['tag']}\n"] * 4,
                 "steps": [e["steps"]] * 4, "returns": [e["return"]] * 10, "runs": 4} for e in expected]
    assert all(rel.session_mismatches(observed[k], expected[k]) == [] for k in range(n))
    for shift in (1, 2, 5):
        assert all(rel.session_mismatches(observed[k], expected[(k + shift) % n]) for k in range(n))
    mixed = dict(observed[0], returns=observed[1]["returns"])  # one field from another session is enough
    assert rel.session_mismatches(mixed, expected[0]) == ["returns"]


def test_a_batch_reads_its_script_once(tmp_path, monkeypatch):
    """Codex (public review): the manifest's digest came from one read of the script and every episode's model from
    another, so a script edited during a long batch ran new steps under the old digest."""
    import contextlib

    import rlab.cli as cli
    script = tmp_path / "script.json"
    script.write_text(json.dumps([["write", "write_file", {"content": "# GOOD\n"}], ["go", "submit", {}]]))
    seen = {}

    @contextlib.asynccontextmanager
    async def no_server(args, tasks):
        yield "http://unused"

    async def fake_run_batch(url, make, jobs, out, concurrency, retries, limits, identity):
        script.write_text(json.dumps([["write", "write_file", {"content": "# BAD\n"}], ["go", "submit", {}]]))
        model = make()  # an episode that starts after the edit
        seen.update(steps=model._steps, config=model.config, manifest=identity["model_config"])
        return []
    monkeypatch.setattr(cli, "environment", no_server)
    monkeypatch.setattr(cli, "run_batch", fake_run_batch)
    with pytest.raises(SystemExit):
        cli.main(["batch", "--model", f"scripted:{script}", "--task", "cliffwalking-build", "--out", str(tmp_path / "out")])
    assert seen["steps"][0][2] == {"content": "# GOOD\n"} and seen["config"] == seen["manifest"]


def test_an_end_event_followed_by_more_events_is_not_an_outcome(tmp_path):
    """Codex (fourth public review): resume took any end event, read from the back, even with events after it."""
    from rlab.runs import attempt_result
    end, = batch(tmp_path, lambda: Scripted([("wait", None, None)] * 30), [("t0", 0)])
    attempt = tmp_path / "t0__s0" / "attempt-1"
    events = list(map(json.loads, (attempt / "trace.jsonl").read_text().splitlines()))
    assert attempt_result(attempt) == end
    (attempt / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events + [{"type": "start", "task_id": "t0"}]))
    with pytest.raises(ValueError, match="end event|checksum"):
        attempt_result(attempt)



def test_empty_submission_keeps_its_zero_without_a_fictitious_evaluation(tmp_path):
    import dataclasses
    from rlab.regrade import rescore_batch
    result, = batch(tmp_path, lambda: Scripted([("s", "submit", {})], label="empty"), [("t0", 0)])
    assert result["scored"] and result["status"] == "submitted" and result["reward"] == 0
    row, = rescore_batch(tmp_path, TASKS)["rows"]
    assert summarize(collect(tmp_path))["outcomes"] == {"submitted:empty": 1}
    assert row["same"] and row["empty"] and row["reward"] == 0 and not row["solved"]
    # A different task file with starter code cannot justify the empty record.
    changed = {"t0": dataclasses.replace(TASKS["t0"], starter="# initial")}
    assert "error" in rescore_batch(tmp_path, changed)["rows"][0]


def test_read_failure_is_neither_an_interruption_nor_a_second_draw(tmp_path, monkeypatch):
    from rlab.regrade import rescore_batch
    jobs = [("t0", 0)]
    batch(tmp_path, solver, jobs)
    d = tmp_path / "t0__s0" / "attempt-1"
    (d / "result.json").unlink()
    original = Path.read_text
    failed, calls = [], []

    def one_failure(p, *args, **kwargs):
        if p == d / "trace.jsonl" and not failed:
            failed.append(p)
            raise OSError(5, "transient read failure")
        return original(p, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", one_failure)
    bad, good = batch(tmp_path, lambda: calls.append(1) or solver(), jobs + [("t1", 0)])
    assert bad["status"] == "record_error" and not bad["scored"] and good["solved"]
    assert calls == [1] and not (d.parent / "attempt-2").exists()
    failed.clear()
    assert sum("error" in row for row in rescore_batch(tmp_path, TASKS)["rows"]) == 1
    recovered, = batch(tmp_path, lambda: calls.append(1) or solver(), jobs)
    assert recovered["solved"] and calls == [1] and (d / "result.json").exists()


@pytest.mark.parametrize("case", ["missing_scored", "wrong_task", "skip", "version", "learning", "reward",
                                  "bad_submit", "double_end", "missing_trace", "bad_tail", "missing_runs",
                                  "wrong_source", "invalid_status", "nan", "false_zero", "wrong_returns", "episode_count",
                                  "loss_after_submit", "status_without_failure", "missing_sample"])
def test_resume_metrics_and_regrade_refuse_the_same_bad_record(tmp_path, case):
    from rlab.regrade import rescore_batch
    jobs = [("t0", 0)]
    batch(tmp_path, solver, jobs)
    d = tmp_path / "t0__s0" / "attempt-1"
    f, trace = d / "result.json", d / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))
    end = events[-1]
    submit = next(e for e in events if e.get("name") == "submit" and e["type"] == "tool")
    if case in ("missing_scored", "wrong_task", "bad_tail"):
        f.unlink()
    if case == "missing_scored":
        del end["scored"]
    elif case == "wrong_task":
        end["task_id"] = "t1"
    elif case == "skip":
        end["status"] = "no_submission"
        f.write_text(json.dumps(end))
    elif case == "version":
        submit["data"]["version"] += 1
    elif case == "learning":
        submit["data"]["learning_check"]["outcome"] = "unavailable"
    elif case == "reward":
        f.write_text(json.dumps({**end, "reward": 0.25}))
    elif case == "bad_submit":
        submit["reward"] = 0.25
    elif case == "double_end":
        events.append(end)
    elif case == "missing_runs":
        del submit["data"]["runs"]
    elif case == "wrong_source":
        submit["data"]["source"] = "# edited"
    elif case == "invalid_status":
        end["status"], end["scored"] = "invalid", False
        f.write_text(json.dumps(end))
    elif case == "loss_after_submit":
        events.insert(-2, {"type": "model", "turn": 3})
    elif case == "status_without_failure":
        events.remove(submit)
        end.update(status="provider_error", reward=None, solved=False, scored=False, final=None)
        f.write_text(json.dumps(end))
    elif case == "missing_sample":
        end.pop("sample")
        f.unlink()
    elif case == "wrong_returns":
        ev = submit["data"]["runs"][0]["eval"]
        ev["returns"] = [-100.0] * ev["episodes"]
    elif case == "episode_count":
        submit["data"]["runs"][0]["eval"]["episodes"] = 0
    elif case == "nan":
        submit["data"]["runs"][0]["eval"]["returns"][0] = float("nan")
    elif case == "false_zero":
        end["reward"] = True  # Python treats True == 1.0
        f.write_text(json.dumps(end))
    trace.write_text("".join(json.dumps(e) + "\n" for e in events) + ('{"type":' if case == "bad_tail" else ""))
    if case == "missing_trace":
        trace.unlink()
    calls = []
    result, = batch(tmp_path, lambda: calls.append(1) or solver(), jobs)
    assert result["status"] == "record_error" and not result["scored"] and not calls
    assert not (d.parent / "attempt-2").exists()
    with pytest.raises(ValueError):
        collect(tmp_path)
    out = rescore_batch(tmp_path, TASKS)
    assert out["skipped"] == {} and len(out["rows"]) == 1 and "error" in out["rows"][0]


@pytest.mark.parametrize("events", [
    [{"type": "start", "task_id": "t1"}],
    [start_event("t0"), {"type": "made_up"}],
    [start_event("t0"), {"type": "model"}, {"type": "start", "task_id": "t0"}],
    [{"type": "tool"}, {"type": "start", "task_id": "t0"}],
    [start_event("t0"), {"type": "transcript"}, {"type": "model"}],
])
def test_a_foreign_or_impossible_prefix_cannot_trigger_a_retry(tmp_path, events):
    from rlab.regrade import rescore_batch
    d = tmp_path / "t0__s0" / "attempt-1"
    d.mkdir(parents=True)
    (d / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    calls = []
    outcome, = batch(tmp_path, lambda: calls.append(1) or solver(), [("t0", 0)])
    assert not calls and outcome["status"] == "record_error"
    assert "error" in rescore_batch(tmp_path, TASKS)["rows"][0]


def test_new_records_bind_sample_and_superseded_damage_is_reported(tmp_path):
    from rlab.regrade import rescore_batch
    import shutil
    batch(tmp_path, solver, [("t0", 0)])
    job = tmp_path / "t0__s0"
    d = job / "attempt-1"
    assert json.loads((d / "result.json").read_text())["sample"] == 0
    other = tmp_path / "t0__s1" / "attempt-1"
    shutil.copytree(d, other)
    (other / "result.json").unlink()
    assert "error" in rescore_batch(tmp_path, TASKS)["rows"][1]
    other.parent.rename(tmp_path / "quarantined")
    d.rename(job / "attempt-2")
    d.mkdir()
    (d / "trace.jsonl").write_text('{"type":"st')
    row, = collect(tmp_path)
    assert row["solved"] and row["unreadable_prior_attempts"] == [1]


@pytest.mark.parametrize("damage", ["budget", "episodes", "prefix", "tool_name", "other_model"])
def test_job_is_bound_to_its_dispatch_and_model_calls(tmp_path, damage):
    from rlab.regrade import rescore_batch
    jobs, identity = [("t0", 0)], {"model_config": solver().config}
    batch(tmp_path, solver, jobs, identity=identity)
    d = tmp_path / "t0__s0" / "attempt-1"
    trace = d / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))
    submit = next(e for e in events if e.get("name") == "submit")
    if damage == "prefix":
        events = [events[0], {"type": "model"}, {"type": "tool"}]
        (d / "result.json").unlink()
    elif damage == "tool_name":
        events[1]["tool_calls"][0]["name"] = "read_file"
    elif damage == "other_model":
        other = tmp_path / "other"
        def make():
            return Scripted([("change", "write_file", {"content": "# GOOD 2"}), ("finish", "submit", {})],
                            label=solver().label)
        batch(other, make, jobs, identity={"model_config": make().config})
        src = other / "t0__s0" / "attempt-1"
        events = list(map(json.loads, (src / "trace.jsonl").read_text().splitlines()))
        (d / "result.json").write_bytes((src / "result.json").read_bytes())
    else:
        for run in submit["data"]["runs"]:
            if damage == "budget":
                run["budget"] += 5000
            else:
                run["eval"]["episodes"] *= 2
                run["eval"]["returns"] *= 2
    # Exercise semantic checks as well as the separate tests of event checksums.
    for event in events:
        event.pop("sample", None)
        event.pop("event_sha256", None)
    if events[-1]["type"] == "end":
        (d / "result.json").write_text(json.dumps(events[-1]))
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    calls = []
    outcome, = batch(tmp_path, lambda: calls.append(1) or solver(), jobs, identity=identity)
    assert not calls and outcome["status"] == "record_error"
    with pytest.raises(ValueError):
        collect(tmp_path)
    assert "error" in rescore_batch(tmp_path, TASKS)["rows"][0]


@pytest.mark.parametrize("kwargs", [{"task": ["missing"]}, {"samples": 0}, {"concurrency": 0}, {"retries": -1}])
def test_bad_selection_fails_before_creating_the_client(kwargs):
    from argparse import Namespace
    from rlab.cli import cmd_batch
    from rlab.tasks import DEFAULT_TASKS
    opts = dict(tasks=DEFAULT_TASKS, split=None, task=None, samples=1, concurrency=1, retries=1)
    with pytest.raises(SystemExit, match="batch"):
        cmd_batch(Namespace(**{**opts, **kwargs}))


def test_third_infra_error_ends_a_multi_call_turn(tmp_path, monkeypatch):
    from rlab.models import Reply, ToolCallRequest
    from rlab.runs import attempt_result

    def down(*args, **kwargs):
        return JobResult("temporary failure", [], 0.0, 0.0, None)

    monkeypatch.setattr(FakeSandbox, "run", down)

    class Busy(Scripted):
        def complete(self, messages, tools):
            if len(messages) == 2:
                return super().complete(messages, tools)
            calls = [ToolCallRequest("repeat", "run_experiment", "{}") for _ in range(2)]
            return Reply("test", calls, "tool_calls", self.label, 0)

    def make():
        return Busy([("write", "write_file", {"content": "# GOOD"})])

    result, = batch(tmp_path, make, [("t0", 0)], retries=1)
    assert result["status"] == "infra_error" and result["infra_errors"] == 3
    for i in (1, 2):
        assert attempt_result(tmp_path / "t0__s0" / f"attempt-{i}")["status"] == "infra_error"


def test_infrastructure_cannot_turn_into_a_scored_miss(tmp_path, monkeypatch):
    from rlab.regrade import rescore_batch
    monkeypatch.setattr(FakeSandbox, "run", lambda *a, **kw: JobResult("busy", [], 0.0, 0.0, None))
    jobs = [("t0", 0)]
    result, = batch(tmp_path, solver, jobs, retries=0)
    assert result["status"] == "infra_error"
    attempt = tmp_path / "t0__s0" / "attempt-1"
    (attempt / "result.json").unlink()
    trace = attempt / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))
    for event in events:  # legacy record, exercise the terminal rule without the checksum
        event.pop("sample", None)
        event.pop("event_sha256", None)
    events[-1].update(status="no_submission", scored=True, reward=0.0, solved=False)
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    result, = batch(tmp_path, solver, jobs)
    assert result["status"] == "record_error"
    assert "error" in rescore_batch(tmp_path, TASKS)["rows"][0]
    with pytest.raises(ValueError):
        collect(tmp_path)


@pytest.mark.parametrize("change", ["null", "digest", "runs"])
def test_damaged_submit_at_cutoff_cannot_trigger_new_draw(tmp_path, change):
    jobs = [("t0", 0)]
    batch(tmp_path, solver, jobs)
    d = tmp_path / "t0__s0" / "attempt-1"
    (d / "result.json").unlink()
    trace = d / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))[:-2]
    assert events[-1]["name"] == "submit"
    for event in events:
        event.pop("sample", None)
        event.pop("event_sha256", None)
    if change == "null":
        events[-1]["data"] = None
    elif change == "digest":
        events[-1]["data"]["sha256"] = "broken"
    else:
        events[-1]["data"]["runs"] = []
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    calls = []
    result, = batch(tmp_path, lambda: calls.append(1) or solver(), jobs)
    assert not calls and result["status"] == "record_error"


def test_same_limits_do_not_allow_switching_the_environment(tmp_path):
    from rlab.regrade import rescore_batch
    mountain = {"t0": Task("t0", "MountainCar-v0", "build", "test")}
    acrobot = {"t0": Task("t0", "Acrobot-v1", "build", "test")}
    assert mountain["t0"].env.eval_episodes == acrobot["t0"].env.eval_episodes
    assert mountain["t0"].env.budget == acrobot["t0"].env.budget
    batch(tmp_path, solver, [("t0", 0)], tasks=mountain)
    assert rescore_batch(tmp_path, mountain)["rows"][0]["same"]
    assert "error" in rescore_batch(tmp_path, acrobot)["rows"][0]


def test_unreadable_prior_is_visible_in_cli_summary(tmp_path, capsys):
    from rlab.cli import main
    batch(tmp_path, solver, [("t0", 0)])
    d = tmp_path / "t0__s0" / "attempt-1"
    d.rename(d.with_name("attempt-2"))
    d.mkdir()
    (d / "trace.jsonl").write_text("{")
    capsys.readouterr()
    catalog = tmp_path / "tasks.jsonl"
    catalog.write_text(json.dumps(TASKS["t0"].__dict__) + "\n")
    with pytest.raises(SystemExit) as status:
        main(["summarize", str(tmp_path), "--tasks", str(catalog)])
    assert status.value.code == 0
    summary = json.loads((tmp_path / "summary.json").read_text())["groups"]["all"]
    assert summary["unreadable_prior_attempts"] == ["t0__s0/attempt-1"]
    for output in ((tmp_path / "summary.md").read_text(), capsys.readouterr().out):
        assert "t0__s0/attempt-1" in output

def test_event_integrity_covers_a_changed_prompt_and_a_valid_prefix(tmp_path):
    from rlab.runs import attempt_result
    batch(tmp_path, solver, [("t0", 0)])
    d = tmp_path / "t0__s0" / "attempt-1"
    (d / "result.json").unlink()
    p = d / "trace.jsonl"
    lines = p.read_text().splitlines()
    for i in range(len(lines) - 1):
        p.write_text("\n".join(lines[:i+1]) + "\n")
        assert attempt_result(d) is None
    start = json.loads(lines[0])
    start["prompt"] += " extra"
    for rest in [[], lines[1:]]:
        p.write_text("\n".join([json.dumps(start)] + rest) + "\n")
        with pytest.raises(ValueError):
            attempt_result(d)


def test_batch_configuration_is_bound_even_when_model_names_match(tmp_path):
    from rlab.runs import attempt_result
    jobs = [("t0", 0)]
    batch(tmp_path, solver, jobs, identity={"model_config": solver().config})
    attempt = tmp_path / "t0__s0" / "attempt-1"
    path = tmp_path / "batch.json"
    assert attempt_result(attempt)["solved"]
    manifest = json.loads(path.read_text())
    manifest["config"]["server"]["image_id"] = "another build"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        attempt_result(attempt)
    path.unlink()
    with pytest.raises(ValueError):
        attempt_result(attempt)

def test_a_legacy_zero_must_have_an_explanation(tmp_path):
    from rlab.runs import attempt_result
    d = tmp_path / "t0__s0" / "attempt-1"
    d.mkdir(parents=True)
    end = {"type": "end", "task_id": "t0", "status": "no_submission", "scored": True, "reward": 0, "solved": False}
    (d / "trace.jsonl").write_text(json.dumps(start_event("t0")) + "\n" + json.dumps(end) + "\n")
    with pytest.raises(ValueError):
        attempt_result(d)


@pytest.mark.parametrize("on_base", [True, False])
def test_summary_binds_both_batches_to_selected_tasks(tmp_path, on_base):
    from rlab.cli import main
    tasks_file = tmp_path / "selected.jsonl"
    tasks_file.write_text(json.dumps(TASKS["t0"].__dict__) + "\n")
    other = {"t0": Task("t0", TASKS["t0"].env_id, "build", "train")}
    batch(tmp_path / "base", solver, [("t0", 0)], tasks=other if on_base else TASKS)
    batch(tmp_path / "new", solver, [("t0", 0)], tasks=TASKS if on_base else other)
    with pytest.raises(ValueError):
        main(["summarize", str(tmp_path / "new"), "--compare", str(tmp_path / "base"), "--tasks", str(tasks_file)])
    assert not (tmp_path / "new" / "summary.json").exists()


def test_wrong_server_dispatch_fails_before_any_model_reply(tmp_path, monkeypatch):
    from rlab import cli, runs
    import contextlib
    replies = []

    class Counting(Scripted):
        def complete(self, *a):
            replies.append(1)
            return super().complete(*a)

    monkeypatch.setattr(cli, "model_factory", lambda *a: lambda: Counting([("empty", "submit", {})]))
    client = Task("t0", "MountainCar-v0", "build", "test")
    catalog = tmp_path / "catalog.jsonl"
    catalog.write_text(json.dumps(client.__dict__) + "\n")
    server = {"t0": Task("t0", "Acrobot-v1", "build", "test")}

    @contextlib.asynccontextmanager
    async def fake_server(args, tasks):
        async with running(build_app(server, FakeSandbox())) as url:
            yield url

    monkeypatch.setattr(cli, "environment", fake_server)
    with pytest.raises(runs.ConfigMismatch):
        cli.main(["batch", "--server", "unused", "--model", "unused", "--tasks", str(catalog),
                  "--out", str(tmp_path / "runs")])
    assert not replies


def test_time_budget_includes_diagnostic_and_both_queues(tmp_path, monkeypatch):
    from rlab import runs
    deadlines, waits = [], []
    client, run = runs.GenericEnvClient, FakeSandbox.run

    def observing_client(**kw):
        deadlines.append(kw["message_timeout_s"])
        return client(**kw)

    def delayed(self, source, env, jobs, queue_timeout=900):
        waits.append(queue_timeout)
        job = run(self, source, env, jobs)
        job.queue_seconds = 600 if len(waits) == 1 else 0
        return job

    monkeypatch.setattr(runs, "GenericEnvClient", observing_client)
    monkeypatch.setattr(FakeSandbox, "run", delayed)
    outcome, = batch(tmp_path, solver, [("t0", 0)])
    assert outcome["solved"] and waits == [900, 300]
    task = TASKS["t0"].env
    assert deadlines[0] > 900 + 4 * (task.train_seconds + task.eval_seconds + 60)


def test_max_turns_has_to_allow_a_reply():
    with pytest.raises(ValueError):
        Limits(max_turns=0)


def test_legacy_experiment_echo_must_match_the_request(tmp_path):
    from rlab.runs import attempt_result
    actions = [("write", "write_file", {"content": "# GOOD"}), ("trial", "run_experiment", {"budget": 100}),
               ("go", "submit", {})]
    batch(tmp_path, lambda: Scripted(actions), [("t0", 0)])
    d = tmp_path / "t0__s0" / "attempt-1"
    trace = d / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))
    for e in events:
        e.pop("sample", None)
        e.pop("event_sha256", None)
    trial = next(e for e in events if e.get("name") == "run_experiment")
    trial["data"]["budget"] = 200
    for r in trial["data"]["runs"]:
        r["budget"] = 200
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    (d / "result.json").unlink()
    with pytest.raises(ValueError):
        attempt_result(d)

def historical_trace(root, change):
    """Recreate the old format: the prompt alone described the task and the final budget."""
    path = root / "t0__s0" / "attempt-1"
    trace = path / "trace.jsonl"
    events = list(map(json.loads, trace.read_text().splitlines()))
    for event in events:
        for field in ("sample", "event_sha256", "dispatch", "server_id"):
            event.pop(field, None)
    change(events)
    trace.write_text("".join(json.dumps(e) + "\n" for e in events))
    (path / "result.json").write_text(json.dumps(events[-1]))
    return path


@pytest.mark.parametrize("field", ["budget", "eval_episodes", "solved", "floor"])
@pytest.mark.parametrize("changed", ["base", "new"])
def test_legacy_summary_checks_requirements_on_either_side(tmp_path, monkeypatch, field, changed):
    from dataclasses import replace
    from rlab.cli import main
    from rlab.envs import ENVS
    task = TASKS["t0"]
    catalog = tmp_path / "tasks.jsonl"
    catalog.write_text(json.dumps(task.__dict__) + "\n")
    for side in ("base", "new"):
        with monkeypatch.context() as m:
            if side == changed:
                m.setitem(ENVS, task.env_id, replace(task.env, **{field: getattr(task.env, field) + 1}))
            batch(tmp_path / side, solver, [("t0", 0)])
            historical_trace(tmp_path / side, lambda _: None)
            assert collect(tmp_path / side, tasks=TASKS)[0]["solved"]
    with pytest.raises(ValueError):
        main(["summarize", str(tmp_path / "new"), "--compare", str(tmp_path / "base"), "--tasks", str(catalog)])


@pytest.mark.parametrize("field", ["budget", "relabel", "returns", "short", "unregistered_length"])
def test_old_experiment_runs_are_checked_individually(tmp_path, field, monkeypatch):
    from dataclasses import replace
    from rlab.envs import ENVS
    task = TASKS["t0"]
    monkeypatch.setitem(ENVS, task.env_id, replace(task.env, eval_episodes=20))
    from rlab.regrade import rescore_batch

    def edit(events):
        data = next(e for e in events if e.get("name") == "run_experiment")["data"]
        run = data["runs"][0]
        if field == "budget":
            run["budget"] += 1
        elif field == "relabel":
            run["relabel"] = True
        elif field == "returns":
            run["eval"]["returns"][0] -= 1
        else:  # old development sets could have only ten episodes
            count = 10 if field == "short" else 11
            for run in data["runs"]:
                run["eval"] = {"returns": [-13.0] * count, "episodes": count}

    steps = [("w", "write_file", {"content": "# GOOD"}), ("trial", "run_experiment", {"budget": 100}),
             ("go", "submit", {})]
    batch(tmp_path, lambda: Scripted(steps), [("t0", 0)])
    historical_trace(tmp_path, edit)
    row, = rescore_batch(tmp_path, TASKS)["rows"]
    if field == "short":
        assert row["same"] and collect(tmp_path, tasks=TASKS)[0]["solved"]
    else:
        assert "error" in row
        with pytest.raises(ValueError):
            collect(tmp_path, tasks=TASKS)


@pytest.mark.parametrize("field", ["floor", "solved"])
def test_live_server_scoring_must_match_before_model_use(tmp_path, monkeypatch, field):
    from dataclasses import replace
    from rlab.envs import ENVS
    from rlab.runs import ConfigMismatch

    task = TASKS["t0"]
    expected = {"dispatch": {task.id: task.dispatch()}}
    monkeypatch.setitem(ENVS, task.env_id, replace(task.env, **{field: getattr(task.env, field) + 1}))
    with pytest.raises(ConfigMismatch):
        batch(tmp_path, solver, [("t0", 0)], identity=expected)
    assert not (tmp_path / "t0__s0").exists()


@pytest.mark.parametrize("field", ["task_id", "dispatch", "server_id", "remaining_tool_calls"])
def test_session_reset_after_health_is_checked_before_first_reply(tmp_path, monkeypatch, field):
    from rlab.environment import RLBuilderEnvironment

    original = RLBuilderEnvironment.reset
    calls = []

    def swapped(self, *args, **kw):
        obs = original(self, *args, **kw)
        if field == "remaining_tool_calls":
            obs.remaining_tool_calls += 1
        else:
            obs.data[field] = TASKS["t1"].dispatch() if field == "dispatch" else "another"
        return obs

    class Counting(Scripted):
        def complete(self, *args):
            calls.append(1)
            return super().complete(*args)

    monkeypatch.setattr(RLBuilderEnvironment, "reset", swapped)
    expected = {"dispatch": {"t0": TASKS["t0"].dispatch()}}
    result, = batch(tmp_path, lambda: Counting([("go", "submit", {})]), [("t0", 0)], identity=expected)
    assert not calls and not result["scored"]
    row, = collect(tmp_path, tasks=TASKS)
    assert row["attempts"] == 1 and row["status"] == "harness_error"


def test_paired_summary_reports_the_baseline_exclusion(tmp_path, capsys):
    from rlab.cli import main
    for root in ("base", "new"):
        batch(tmp_path / root, solver, [("t0", 0)])
    first = tmp_path / "base" / "t0__s0" / "attempt-1"
    first.rename(first.with_name("attempt-2"))
    first.mkdir()
    (first / "trace.jsonl").write_text("{")
    catalog = tmp_path / "tasks.jsonl"
    catalog.write_text(json.dumps(TASKS["t0"].__dict__) + "\n")
    capsys.readouterr()
    with pytest.raises(SystemExit) as exit_status:
        main(["summarize", str(tmp_path / "new"), "--compare", str(tmp_path / "base"), "--tasks", str(catalog)])
    assert exit_status.value.code == 0
    paired = json.loads((tmp_path / "new" / "summary.json").read_text())["paired_vs"]
    assert paired["unreadable_prior_attempts"] == ["t0__s0/attempt-1"]
    for text in (capsys.readouterr().out, (tmp_path / "new" / "summary.md").read_text()):
        assert "t0__s0/attempt-1" in text and str(tmp_path / "base") in text


@pytest.mark.parametrize("option", ["--max-tool-calls", "--slots", "--sessions"])
def test_server_rejects_nonpositive_limits_before_startup(option, monkeypatch):
    from rlab import cli
    monkeypatch.setattr(cli, "cmd_serve", lambda args: None)
    for value in ("0", "-1"):
        with pytest.raises(SystemExit) as result:
            cli.main(["serve", option, value])
        assert result.value.code == 2


def test_empty_resource_budgets_fail_at_construction():
    from rlab.sandbox import Sandbox
    from rlab.environment import RLBuilderEnvironment
    with pytest.raises(ValueError):
        Sandbox(cpus=())
    with pytest.raises(ValueError):
        RLBuilderEnvironment(TASKS, FakeSandbox(), max_tool_calls=0)


@pytest.mark.parametrize("command,option", [("run", "--max-tokens"), ("batch", "--max-tokens"),
                                             ("run", "--budget")])
def test_bad_model_or_training_budget_stops_before_preflight(monkeypatch, command, option):
    from rlab import cli
    visited = []
    monkeypatch.setattr(cli, "cmd_" + command, lambda a: visited.append(a))
    extra = ["--env-id", "CartPole-v1"] if command == "run" else []
    for bad in ("0", "-1"):
        with pytest.raises(SystemExit) as status:
            cli.main([command, "--model", "unused", option, bad, *extra])
        assert status.value.code == 2 and not visited


@pytest.mark.parametrize("kwargs", [{"budget": 0}, {"budget": -1}, {"eval_episodes": 0}, {"solved": float("nan")}])
def test_adhoc_limits_precede_floor_measurement(monkeypatch, kwargs):
    from rlab import envs
    calls = []
    monkeypatch.setattr(envs, "measure_floor", lambda *a: calls.append(1) or {"anchor": 0})
    with pytest.raises(ValueError):
        envs.adhoc_spec("CartPole-v1", **kwargs)
    assert not calls


def test_model_limits_precede_client_construction(monkeypatch):
    from rlab import cli
    calls = []
    monkeypatch.setattr(cli.models, "deepseek", lambda temp: calls.append(1))
    for temperature, maximum in [(None, 0), (None, -1), (float("nan"), 1), (-1, 1)]:
        with pytest.raises(ValueError):
            cli.make_model("deepseek", temperature, maximum)
    assert not calls


def two_versions(root):
    script = [("w", "write_file", {"content": "# GOOD"}), ("r", "read_file", {}),
              ("trial", "run_experiment", {}), ("w", "write_file", {"content": "# GOOD 2"}), ("go", "submit", {})]
    batch(root, lambda: Scripted(script), [("t0", 0)])


@pytest.mark.parametrize("tool", ["write_file", "read_file", "run_experiment"])
@pytest.mark.parametrize("prefix", [False, True])
def test_no_credit_for_testing_a_future_version(tmp_path, tool, prefix):
    from rlab.runs import attempt_result

    def edit(events):
        event = next(e for e in events if e.get("name") == tool)
        event["data"]["version"] = 2
        if prefix:
            del events[events.index(event)+1:]

    two_versions(tmp_path)
    assert collect(tmp_path)[0]["quality"]["tested_before_submit"] is False
    path = historical_trace(tmp_path, edit)
    if prefix:
        (path / "result.json").unlink()
    with pytest.raises(ValueError):
        attempt_result(path)


@pytest.mark.parametrize("name", ["run_experiment", "submit"])
@pytest.mark.parametrize("missing", [False, True])
def test_null_or_missing_interval_needs_the_old_format(tmp_path, name, missing):
    def edit(events):
        data = next(e for e in events if e.get("name") == name)["data"]
        run = data["verdict"]["runs"][0]
        if missing:
            del run["interval"]
        else:
            run["interval"] = None
        if name == "submit":
            events[-1]["final"]["verdict"] = data["verdict"]

    two_versions(tmp_path)
    historical_trace(tmp_path, edit)
    with pytest.raises(ValueError):
        collect(tmp_path)


def test_old_verdict_format_without_intervals_still_loads(tmp_path):
    def edit(events):
        events[0]["harness_version"] = "1"
        for e in events:
            verdict = (e.get("data") or {}).get("verdict")
            if verdict:
                verdict.pop("close_call")
                for r in verdict["runs"]:
                    r.pop("interval")
        submit = next(e for e in events if e.get("name") == "submit")
        events[-1]["final"]["verdict"] = submit["data"]["verdict"]

    two_versions(tmp_path)
    historical_trace(tmp_path, edit)
    assert collect(tmp_path)[0]["solved"]


def test_stat_failure_does_not_cancel_adjacent_regrades(tmp_path, monkeypatch):
    import errno
    from rlab.regrade import rescore_batch
    batch(tmp_path, solver, [("t0", 0), ("t1", 0)])
    stat = Path.stat

    def io_error(p, *a, **kw):
        if p == tmp_path / "t0__s0":
            raise OSError(errno.EIO, "unreadable job")
        return stat(p, *a, **kw)

    monkeypatch.setattr(Path, "stat", io_error)
    bad, good = rescore_batch(tmp_path, TASKS)["rows"]
    assert "error" in bad and good["same"] and good["task"] == "t1"


def test_use_one_trace_snapshot_for_scoring_and_process_metrics(tmp_path, monkeypatch):
    two_versions(tmp_path)
    reads, original = [], Path.read_text

    def count(path, *a, **kw):
        if path.name == "trace.jsonl":
            reads.append(path)
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "read_text", count)
    row, = collect(tmp_path)
    assert row["quality"]["tested_before_submit"] is False and len(reads) == 1


def test_report_labels_the_learning_check_as_a_separate_diagnostic(tmp_path):
    from rlab.report import load, render
    batch(tmp_path, solver, [("t0", 0)])
    events = load(tmp_path / "t0__s0" / "attempt-1")
    data = next(e for e in events if e.get("name") == "submit")["data"]
    for outcome in ("independent", "dependent", "unavailable", "inconclusive"):
        data["learning_check"]["outcome"] = outcome
        assert f"Learning check · {outcome}" in render(events)


def test_invalid_export_cutoff_cannot_silently_select_nothing():
    from rlab.distill import select
    for cutoff in [float("nan"), float("inf"), -0.1, 1.1]:
        with pytest.raises(ValueError):
            select([], TASKS, cutoff)


def test_a_one_step_task_has_no_smaller_learning_budget():
    from rlab.evaluation import learning_check
    from rlab.tasks import evaluation_runs
    task = TASKS["t0"]
    calls = []

    class Observed(FakeSandbox):
        def run(self, source, env, runs, queue_timeout=0):
            calls.append(runs[0].budget)
            return super().run(source, env, runs, queue_timeout)

    outcome = learning_check(Observed(), task, "# GOOD", evaluation_runs(task, "final", 1))
    assert outcome["outcome"] == "inconclusive" and outcome["reason"] and calls == []
    for budget in (2, 99, 100, 199, 200):
        learning_check(Observed(), task, "# GOOD", evaluation_runs(task, "final", budget))
    assert calls == [1, 1, 1, 1, 2]


def test_standalone_runs_and_batch_jobs_can_share_a_directory(tmp_path):
    from rlab.regrade import rescore_batch
    for other in ("t0__scripted__20261216-120000", "train__s0-other", "file__s-1"):
        (tmp_path / other).mkdir()
    batch(tmp_path, solver, [("t0", 0)])
    stats = rescore_batch(tmp_path, TASKS)
    assert len(stats["rows"]) == 1 and stats["rows"][0]["same"] and not stats["skipped"]
    assert [(r["task_id"], r["sample"]) for r in collect(tmp_path)] == [("t0", 0)]


@pytest.mark.parametrize("middle,content,want", [([], "", 0), ([("r", "read_file", {})], "# GOOD 2", 1),
                                                 ([("x", "run_experiment", {})], "# GOOD 2", 0)])
def test_overwrite_counts_only_saved_untried_versions(tmp_path, middle, content, want):
    actions = [("w", "write_file", {"content": "# GOOD"}), *middle,
               ("v", "write_file", {"content": content}), ("go", "submit", {})]
    batch(tmp_path, lambda: Scripted(actions), [("t0", 0)])
    assert collect(tmp_path)[0]["quality"]["untested_overwrites"] == want


def test_legacy_tool_balance_must_match_the_actual_charges(tmp_path):
    batch(tmp_path, solver, [("t0", 0)])
    def edit(events):
        next(e for e in events if e.get("name") == "write_file")["remaining"] = 0
    historical_trace(tmp_path, edit)
    with pytest.raises(ValueError):
        collect(tmp_path)


def test_a_pre_interval_record_cannot_mix_interval_formats(tmp_path):
    def edit(events):
        events[0]["harness_version"] = "1"
        verdict = next(e for e in events if e.get("name") == "run_experiment")["data"]["verdict"]
        verdict.pop("close_call")
        verdict["runs"][0].pop("interval")
    two_versions(tmp_path)
    historical_trace(tmp_path, edit)
    with pytest.raises(ValueError):
        collect(tmp_path)


def test_regrade_cache_is_specific_to_the_scoring_rule_and_both_runs(monkeypatch):
    from dataclasses import replace
    from rlab.envs import ENVS
    from rlab.regrade import paired_runs, regrade
    task = TASKS["t0"]
    cache, sandbox = {}, FakeSandbox()
    pairs = paired_runs(task, seeds=1)
    assert regrade(sandbox, task, "# GOOD", pairs, cache)[0]["solved"]
    monkeypatch.setitem(ENVS, task.env_id, replace(task.env, solved=-12.0))
    assert not regrade(sandbox, task, "# GOOD", pairs, cache)[0]["solved"]
    pairs[0][1] = replace(pairs[0][1], train_seed=1 + pairs[0][1].train_seed)
    regrade(sandbox, task, "# GOOD", pairs, cache)
    assert len(cache) == 3


@pytest.mark.parametrize("task_id", ["group/cartpole", "../outside", "", "bad\nid", "id\0"])
def test_task_ids_must_round_trip_through_one_job_directory(tmp_path, task_id):
    from rlab.tasks import load_tasks

    path = tmp_path / "tasks.jsonl"
    path.write_text(json.dumps({"id": task_id, "env_id": "CartPole-v1", "kind": "build", "split": "test"}))
    with pytest.raises(ValueError, match="task id"):
        load_tasks(path)


def test_batch_rejects_nested_jobs_before_creating_the_output(tmp_path):
    out = tmp_path / "results"
    with pytest.raises(ValueError, match="task id"):
        batch(out, solver, [("group/t0", 0)])
    assert not out.exists()


@pytest.mark.parametrize("prefix", [False, True])
def test_legacy_attempt_cannot_exceed_the_reply_limit(tmp_path, prefix):
    from rlab.runs import attempt_result

    def edit(events):
        events[0]["limits"]["max_turns"] = 1
        if prefix:
            last = next(e for e in events if e["type"] == "model" and e["turn"] == 2)
            del events[events.index(last) + 1:]

    batch(tmp_path, solver, [("t0", 0)])
    path = historical_trace(tmp_path, edit)
    if prefix:
        (path / "result.json").unlink()
    with pytest.raises(ValueError):
        attempt_result(path)


@pytest.mark.parametrize("tool", ["write_file", "read_file", "run_experiment"])
def test_legacy_prefix_rejects_a_failed_tool_with_success_data(tmp_path, tool):
    from rlab.runs import attempt_result

    def edit(events):
        event = next(e for e in events if e.get("name") == tool)
        event["status"] = "error"
        del events[events.index(event) + 1:]

    two_versions(tmp_path)
    path = historical_trace(tmp_path, edit)
    (path / "result.json").unlink()
    with pytest.raises(ValueError):
        attempt_result(path)


def test_legacy_turn_with_an_outage_refunds_one_reply(tmp_path, monkeypatch):
    from rlab.runs import attempt_result

    original = FakeSandbox.run

    def temporary_outage(self, *args, **kwargs):
        monkeypatch.setattr(FakeSandbox, "run", original)
        return JobResult("temporary failure", [], 0.0, 0.0, None)

    monkeypatch.setattr(FakeSandbox, "run", temporary_outage)
    program = [("write", "write_file", {"content": "# GOOD"}),
               ("try", "run_experiment", {}), ("go", "submit", {})]
    batch(tmp_path, lambda: Scripted(program), [("t0", 0)])

    def edit(events):
        events[0]["limits"]["max_turns"] = 2

    result = attempt_result(historical_trace(tmp_path, edit))
    assert result["turns"] == 3 and result["refunded_replies"] == 1 and result["solved"]


@pytest.mark.parametrize("sample", [-1, True, "1"])
def test_direct_batch_requires_a_valid_sample_index(tmp_path, sample):
    with pytest.raises(ValueError):
        batch(tmp_path, solver, [("t0", sample)])


def test_a_missing_turn_limit_is_not_a_default(tmp_path):
    from rlab.runs import attempt_result

    batch(tmp_path, solver, [("t0", 0)])
    path = historical_trace(tmp_path, lambda events: events[0]["limits"].pop("max_turns"))
    with pytest.raises(ValueError):
        attempt_result(path)
