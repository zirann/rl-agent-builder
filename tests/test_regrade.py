"""Regrade: stored programs and stored results scored again without any model (rlab/regrade.py).

Run archives are not published, so the rescore is checked on a minimal stored attempt: the trusted results that a
submit event keeps, without a transcript."""
import dataclasses
import hashlib
import json

import pytest

import rlab.envs as envs
from rlab.cli import main
from rlab.harness import Limits
from rlab.regrade import paired_runs, rescore, rescore_batch
from rlab.tasks import load_tasks

SOURCE = "# simple program"
DIGEST = hashlib.sha256(SOURCE.encode()).hexdigest()


def full_runs():
    """cliffwalking-build solved with mean return -13 on both runs (threshold -17), as a submit event records it."""
    task = load_tasks()["cliffwalking-build"]
    return [{"name": name, "relabel": relabel, "budget": task.env.budget, "status": "ok", "error": None,
             "train": {"steps": 10, "episodes": 1, "seconds": 0.1, "curve": []},
             "eval": {"returns": [-13.0] * task.env.eval_episodes, "episodes": task.env.eval_episodes}}
            for name, relabel in (("standard", False), ("relabeled", True))]


def stored_attempt(batch, sample=0, submitted=True, attempt=1, runs=None, ended=True):
    """A stored attempt as rlab writes one: the submit event with the trusted results, the program digest and the
    verdict `verify` gives, then the end event and result.json carrying the same digest and verdict. `runs` replaces
    the stored results afterwards, as an edited record would."""
    from rlab.tasks import evaluation_runs, verify
    task = load_tasks()["cliffwalking-build"]
    verdict = verify(task.env, full_runs(), evaluation_runs(task, "final"))
    events = [{"type": "start", "task_id": task.id, "model": "scripted", "dispatch": task.dispatch(),
               "model_config": {}, "limits": vars(Limits())}]
    end = {"type": "end", "task_id": task.id, "status": "submitted" if submitted else "no_submission", "scored": True,
           "reward": verdict["reward"] if submitted else 0.0, "solved": submitted}
    if submitted:
        calls = [{"id": "w", "name": "write_file", "arguments": json.dumps({"content": SOURCE})},
                 {"id": "s", "name": "submit", "arguments": "{}"}]
        events.append({"type": "model", "turn": 1, "tool_calls": calls, "usage": {}, "finish_reason": "tool_calls"})
        events.append({"type": "tool", "turn": 1, "name": "write_file", "arguments": {"content": SOURCE},
                       "status": "ok", "done": False, "text": "saved", "data": {"version": 1, "sha256": DIGEST}})
        events.append({"type": "tool", "turn": 1, "name": "submit", "arguments": {}, "status": "ok",
                       "done": True, "text": "submitted", "reward": verdict["reward"],
                       "data": {"source": SOURCE, "end_reason": "submitted", "version": 1,
                                "runs": runs or full_runs(), "verdict": verdict, "sha256": DIGEST}})
        end["final"] = {"version": 1, "verdict": verdict, "sha256": DIGEST}
    else:
        events[0]["limits"]["max_turns"] = 1
        events.append({"type": "model", "turn": 1, "tool_calls": [], "usage": {}, "finish_reason": "stop"})
        end.update(turns=1, end_reason="max_turns")
    path = batch / f"{task.id}__s{sample}" / f"attempt-{attempt}"
    path.mkdir(parents=True)
    (path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events + [end] * ended))
    if ended:
        (path / "result.json").write_text(json.dumps(end))
    return path


def rewrite_end(attempt, drop=(), **changes):
    """Edit the end event in both places it is stored, the trace's last line and result.json, consistently."""
    lines = (attempt / "trace.jsonl").read_text().splitlines()
    end = {k: v for k, v in {**json.loads(lines[-1]), **changes}.items() if k not in drop}
    (attempt / "trace.jsonl").write_text("\n".join(lines[:-1] + [json.dumps(end)]) + "\n")
    (attempt / "result.json").write_text(json.dumps(end))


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


def test_a_record_that_lost_or_changed_a_run_is_refused(tmp_path):
    """Codex (public review): the expected runs were rebuilt from the record being checked, so deleting the failing
    relabeled run, changing a labeling or budget, or cutting the returns short still rescored as solved. They come
    from the task now."""
    tasks = load_tasks()
    assert rescore(stored_attempt(tmp_path / "ok"), tasks)["same"]
    standard_only = full_runs()[:1]
    swapped = full_runs()
    swapped[1]["relabel"] = False
    cheaper = full_runs()
    cheaper[0]["budget"] = cheaper[1]["budget"] = 10
    short = full_runs()
    short[0]["eval"]["returns"] = short[1]["eval"]["returns"] = [-13.0]
    for name, runs in (("standard_only", standard_only), ("swapped", swapped), ("cheaper", cheaper), ("short", short)):
        row = rescore(stored_attempt(tmp_path / name, runs=runs), tasks)
        assert not row["same"] and "do not match the task" in row["error"], name


def test_the_batch_result_must_agree_with_the_submit_event(tmp_path):
    rewrite_end(stored_attempt(tmp_path), reward=0.2, solved=False)
    row = rescore_batch(tmp_path, load_tasks())["rows"][0]
    assert not row["same"] and "differs" in row["error"]


def test_regrade_reads_only_the_attempt_each_job_adopted(tmp_path, capsys):
    """Codex (public review): every attempt was read. A damaged trace of an attempt that was later rerun stopped the
    whole regrade, and an interrupted attempt with a submit but no end event counted as a submission."""
    first = stored_attempt(tmp_path, sample=0, attempt=1, ended=False)
    (first / "trace.jsonl").write_text('{"type": "start", "task_id": "cliffwa')  # killed mid-write, then rerun
    stored_attempt(tmp_path, sample=0, attempt=2)
    stored_attempt(tmp_path, sample=1, attempt=1, ended=False)  # submitted, killed before its end event
    with pytest.raises(SystemExit) as done:
        main(["regrade", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert done.value.code == 0
    assert (out["submissions"], out["changed"], out["not_rescored"]) == (1, 0, {"unfinished": 1})
    assert out["rows"][0]["attempt"].endswith("__s0/attempt-2")


def test_a_new_rule_is_a_change_not_an_error(tmp_path, monkeypatch, capsys):
    """Codex (second public review): the batch's old result was compared with the new verdict, so every verdict a
    rule change flips was reported as a record that disagrees with itself."""
    stored_attempt(tmp_path)
    stricter_cliffwalking(monkeypatch)
    with pytest.raises(SystemExit):
        main(["regrade", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["submissions"], out["changed"], out["errors"]) == (1, 1, 0)


def test_a_trace_filed_under_another_job_is_refused(tmp_path):
    """Codex (second public review): the task came from the trace's start event alone, so a trace copied into another
    job's directory was rescored as that job."""
    attempt = stored_attempt(tmp_path)
    moved = tmp_path / "taxi-build__s0" / "attempt-1"
    moved.parent.mkdir()
    attempt.rename(moved)
    row = rescore_batch(tmp_path, load_tasks())["rows"][0]
    assert not row["same"] and "not the job's" in row["error"]


def test_errors_are_not_counted_as_changes_and_a_damaged_result_does_not_stop_the_batch(tmp_path, capsys):
    """Codex (third public review): a record that could not be rescored counted as a changed verdict, and a truncated
    result.json stopped the regrade of every other job. A trace swapped between two samples with the same score passed."""
    stored_attempt(tmp_path, sample=0)
    damaged = stored_attempt(tmp_path, sample=1)
    (damaged / "result.json").write_text('{"status": "subm')
    swapped = stored_attempt(tmp_path, sample=2)
    end = json.loads((swapped / "result.json").read_text())
    rewrite_end(swapped, final={**end["final"], "sha256": "another-program"})
    (stored_attempt(tmp_path, sample=3) / "result.json").write_text("[]")  # valid JSON, not a result (fourth review)
    with pytest.raises(SystemExit) as done:
        main(["regrade", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["submissions"], out["changed"], out["errors"]) == (4, 0, 3) and done.value.code == 1


def test_a_trace_swapped_with_another_sample_of_the_same_program_is_refused(tmp_path):
    """Codex (fourth public review): two samples with one program and one score but different returns could swap traces
    unnoticed, and a new rule would then credit one sample's returns to the other. The batch's final record keeps the
    full verdict, which must equal the trace's."""
    from rlab.tasks import evaluation_runs, verify
    tasks = load_tasks()
    task = tasks["cliffwalking-build"]
    paths = []
    for sample, value in ((0, -13.0), (1, -14.0)):  # both solve (threshold -17) with reward 1.0
        runs = full_runs()
        for r in runs:
            r["eval"]["returns"] = [value] * task.env.eval_episodes
        verdict = verify(task.env, runs, evaluation_runs(task, "final"))
        path = stored_attempt(tmp_path, sample=sample, runs=runs)
        events = [json.loads(line) for line in (path / "trace.jsonl").read_text().splitlines()]
        events[3]["data"]["verdict"] = verdict
        events[-1].update(reward=verdict["reward"], solved=verdict["solved"],
                          final={"verdict": verdict, "version": 1, "sha256": DIGEST})  # one program
        (path / "trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        (path / "result.json").write_text(json.dumps(events[-1]))
        paths.append(path / "trace.jsonl")
    assert [r["same"] for r in rescore_batch(tmp_path, tasks)["rows"]] == [True, True]
    first, second = paths[0].read_text(), paths[1].read_text()
    paths[0].write_text(second)
    paths[1].write_text(first)  # result.json stays: it no longer equals its trace's end event
    assert all(not r["same"] and "end event" in r["error"] for r in rescore_batch(tmp_path, tasks)["rows"])


def test_a_record_cannot_borrow_what_it_lacks_from_the_event_it_is_checked_against(tmp_path):
    """Codex (fifth public review): a result.json without its final record took the digest and verdict from the
    submit event being checked, so a trace swapped with another sample's still matched."""
    rewrite_end(stored_attempt(tmp_path), drop=("final",))
    row = rescore_batch(tmp_path, load_tasks())["rows"][0]
    assert not row["same"] and "differs" in row["error"]


def test_returns_edited_under_an_unchanged_verdict_are_refused(tmp_path):
    """Codex (fifth public review): editing the stored returns from -13 to -14 kept the recorded verdict and passed
    under the old threshold, then a new threshold of -13.5 reported a rule change that was a record change."""
    runs = full_runs()
    for r in runs:
        r["eval"]["returns"] = [-14.0] * len(r["eval"]["returns"])
    stored_attempt(tmp_path, runs=runs)
    row = rescore_batch(tmp_path, load_tasks())["rows"][0]
    assert not row["same"] and "disagree" in row["error"]


def test_malformed_fields_fail_their_job_only(tmp_path, capsys):
    """Codex (fifth public review): a reward stored as text raised an uncaught TypeError for the whole batch, and a
    result.json holding null was taken for an unfinished attempt."""
    stored_attempt(tmp_path, sample=0)
    text_reward = stored_attempt(tmp_path, sample=1)
    end = json.loads((text_reward / "result.json").read_text())
    (text_reward / "result.json").write_text(json.dumps({**end, "reward": "1.0"}))
    (stored_attempt(tmp_path, sample=2) / "result.json").write_text("null")
    with pytest.raises(SystemExit) as done:
        main(["regrade", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["submissions"], out["changed"], out["errors"], done.value.code) == (3, 0, 2, 1)
    assert out["not_rescored"] == {}


def test_an_emptied_or_edited_result_is_an_error_not_a_skipped_job(tmp_path, capsys):
    """Codex (sixth public review): an emptied result.json, or one without its status, was counted as unscored and the
    submission silently dropped; an end event edited in the trace was ignored while result.json existed; a trace whose
    last line is the JSON value null stopped the whole regrade."""
    stored_attempt(tmp_path, sample=0)
    (stored_attempt(tmp_path, sample=1) / "result.json").write_text("{}")
    edited = stored_attempt(tmp_path, sample=2)
    lines = (edited / "trace.jsonl").read_text().splitlines()
    end = json.loads(lines[-1])
    (edited / "trace.jsonl").write_text("\n".join(lines[:-1] + [json.dumps({**end, "reward": 0.0})]) + "\n")
    killed = stored_attempt(tmp_path, sample=3, ended=False)
    (killed / "trace.jsonl").write_text((killed / "trace.jsonl").read_text() + "null\n")
    with pytest.raises(SystemExit) as done:
        main(["regrade", str(tmp_path)])
    out = json.loads(capsys.readouterr().out)
    assert (out["submissions"], out["changed"], out["errors"], done.value.code) == (4, 0, 3, 1), out
    assert out["not_rescored"] == {}


def test_returns_edited_to_keep_their_mean_are_refused(tmp_path):
    """Codex (sixth public review): -13, -13 edited to -12, -14 keeps the mean; the recorded interval changes."""
    runs = full_runs()
    for r in runs:
        n = len(r["eval"]["returns"])
        r["eval"]["returns"] = [-12.0, -14.0] * (n // 2) + [-13.0] * (n % 2)
    stored_attempt(tmp_path, runs=runs)
    row = rescore_batch(tmp_path, load_tasks())["rows"][0]
    assert not row["same"] and "disagree" in row["error"]



def test_unrepresentable_return_does_not_abort_other_jobs(tmp_path):
    runs = full_runs()
    runs[0]["eval"]["returns"][0] = 10**309
    stored_attempt(tmp_path, sample=0, runs=runs)
    stored_attempt(tmp_path, sample=1)
    bad, good = rescore_batch(tmp_path, load_tasks())["rows"]
    assert "error" in bad and good["same"]
