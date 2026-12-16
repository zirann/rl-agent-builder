"""Regrade: score again without asking any model. Two paths.

- `rescore` / `rescore_batch` (the `rlab regrade` command): recompute each stored verdict from the trusted returns its
  trace already holds, with the current rule. No sandbox, no training; exact.
- `paired_runs` / `score` / `regrade` (scripts/verify_steps.py): train stored programs again, as below.


A trajectory's scores were measured once, with whatever budget the model chose and a training seed that changed with
every experiment. They cannot show on their own that a code change helped: 14 of the 56 recovery steps first picked
for fine-tuning also raised the budget, and pendulum-improve s0's 0.314 -> 0.907 came with 3,000 -> 12,000 steps
(Codex). A regrade fixes everything but the program: the image, the evaluation list, the budget (the task's full
budget unless given) and a set of training seeds shared by every program compared, so two versions of one program are
compared seed by seed. It reuses the sandbox and `verify`; stored artifacts (agent.py, written versions) are the only
input, the same idea as Harbor's regrade of a trial's artifacts with a new verifier.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from .tasks import DEFAULT_SALT, PROGRAM_FAILURES, ResultMismatch, derive_seeds, evaluation_runs, verify


SCORING_FILES = ("rlab/tasks.py", "rlab/envs.py", "rlab/sandbox.py", "rlab/evaluation.py", "rlab/regrade.py",
                 "sandbox/supervisor.py", "sandbox/envserver.py", "sandbox/learner.py", "sandbox/Dockerfile")


def scoring_digest() -> str:
    """Fingerprint of the code that decides a regrade's result (not the CLI or the harness): with the image id and the
    seed suite, what a stored regrade row must match before it is reused."""
    import pathlib
    root = pathlib.Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for name in SCORING_FILES:
        digest.update(name.encode() + b"\0" + (root / name).read_bytes())
    return digest.hexdigest()[:16]


def paired_runs(task, lists: str = "development", seeds: int = 3, budget: int | None = None,
                salt: str = DEFAULT_SALT) -> list[list]:
    """`seeds` pairs of runs (standard, relabeled) on one evaluation list; pair k trains with regrade seed k."""
    base = evaluation_runs(task, "final" if lists == "hidden" else "trial-1", budget, salt)
    return [[replace(run, train_seed=seed % 2**31) for run in base]
            for seed in derive_seeds(task.id, "regrade-train", seeds, salt)]


def score(sandbox, task, source: str, runs: list) -> dict:
    """One verdict, summarized; an infrastructure failure or a mismatched result is reported, never scored."""
    job = sandbox.run(source, task.env.sandbox_config(), runs)
    if job.infra_error:
        return {"infra_error": job.infra_error[:300]}
    try:
        verdict = verify(task.env, job.runs, runs)
    except ResultMismatch as exc:
        return {"infra_error": f"result mismatch: {exc}"[:300]}
    statuses = [r["status"] for r in verdict["runs"]]
    return {"reward": verdict["reward"], "solved": verdict["solved"], "statuses": statuses,
            "runs_ok": all(s == "ok" for s in statuses), "program_failure": any(s in PROGRAM_FAILURES for s in statuses),
            "means": [r["mean_return"] for r in verdict["runs"]], "train_seed": runs[0].train_seed}


def regrade(sandbox, task, source: str, pairs: list[list], cache: dict | None = None) -> list[dict]:
    """The program scored on every pair of runs, in order (cached by program, task and seed)."""
    digest = hashlib.sha256(source.encode()).hexdigest()
    out = []
    for runs in pairs:
        key = (task.id, digest, runs[0].train_seed, runs[0].budget, runs[0].eval_seeds)
        if cache is None or key not in cache:
            result = score(sandbox, task, source, runs)
            if cache is not None and "infra_error" not in result:
                cache[key] = result
        else:
            result = cache[key]
        out.append(result)
    return out


def rescore(attempt_dir, tasks, adopted: dict | None = None) -> dict | None:
    """Score a stored submission again from the returns its trace already holds, with the current scoring rule.

    No sandbox and no model: the trusted results of the final evaluation (per-episode returns, statuses, training
    steps, labeling, budget) are in the submit event, so a change of floor, threshold or reward shape can be applied
    to every past submission exactly. Under unchanged rules it must reproduce the recorded reward, which makes it an
    integrity check of the stored results (Harbor regrades a trial's artifacts the same way). Returns None for an
    attempt without a scored submission.

    What the results must match comes from the task, never from the record being checked: two runs, standard and
    relabeled, at the task's budget, each with one return per hidden episode. A record with a run removed, a labeling
    or budget changed, or returns cut short is reported as an error, not rescored (Codex, public review: rebuilding
    the dispatch from the results let a record without its failing run pass as solved). `adopted` is the result the
    batch reports for this attempt (result.json or the trace's end event); it must agree as well.
    """
    from .report import load
    events = load(attempt_dir)
    submit = next((e for e in events if e.get("type") == "tool" and e.get("name") == "submit"
                   and e.get("status") == "ok" and (e.get("data") or {}).get("runs")), None)
    if submit is None:
        return None
    start = next(e for e in events if e.get("type") == "start")
    task, recorded = tasks[start["task_id"]], submit["data"]["verdict"]
    row = {"task": task.id, "recorded_reward": recorded["reward"], "recorded_solved": recorded["solved"]}
    job_task = Path(attempt_dir).parent.name.rpartition("__s")[0]
    if job_task != task.id or (adopted is not None and adopted.get("task_id", task.id) != task.id):
        return {**row, "error": f"the trace's task {task.id} is not the job's ({job_task})", "same": False}
    try:  # the seeds do not matter here: names, labelings, budget and the number of hidden episodes do
        verdict = verify(task.env, submit["data"]["runs"], evaluation_runs(task, "final"))
    except ResultMismatch as exc:
        return {**row, "error": f"stored results do not match the task: {exc}", "same": False}
    # What no scoring rule changes must agree between the stored results and the recorded verdict: each run's
    # status, training steps and mean return (Codex, fifth public review: returns edited under an unchanged verdict).
    if not isinstance(recorded.get("runs"), list) or facts(recorded, recorded) != facts(verdict, recorded):
        return {**row, "error": "the submit event's results and its verdict disagree", "same": False}
    # The batch's record must equal the submit event it came from: score, program digest and the full verdict, none of
    # them filled in from the event being checked (Codex, second, fourth and fifth public reviews). Only the submit
    # event is compared with the new verdict, so a rule change is a change, not an error.
    final = (adopted or {}).get("final") or {}
    if adopted is not None and not (isinstance(adopted.get("reward"), (int, float)) and abs(adopted["reward"] - recorded["reward"]) < 1e-9
                                    and adopted.get("solved") is recorded["solved"]
                                    and isinstance(final.get("sha256"), str) and final["sha256"] == submit["data"].get("sha256")
                                    and final.get("verdict") == recorded):
        return {**row, "error": "the batch's result differs from the submit event", "same": False}
    same = abs(recorded["reward"] - verdict["reward"]) < 1e-9 and recorded["solved"] == verdict["solved"]
    return {**row, "reward": verdict["reward"], "solved": verdict["solved"], "same": same}


SCORED_STATUSES = ("submitted", "no_submission")


def check_result(attempt, result) -> None:
    """Raise ValueError unless the outcome a batch adopted is well formed: result.json, when present, is the copy of the
    trace's last event (the end event, written first), and its status is a known one that agrees with `scored`. An
    emptied result.json or an edited end event is an error, not a skipped job (Codex, sixth public review)."""
    from pathlib import Path

    from .runs import UNSCORED
    if (Path(attempt) / "result.json").exists():
        lines = [line for line in (Path(attempt) / "trace.jsonl").read_text().splitlines() if line.strip()]
        if not lines or json.loads(lines[-1]) != result:
            raise ValueError("result.json is not the trace's end event")
    if result is None:  # no outcome: killed mid-write is normal, but a trace of well-formed non-events is not
        try:
            events = [json.loads(line) for line in (Path(attempt) / "trace.jsonl").read_text().splitlines() if line.strip()]
        except (OSError, ValueError):
            return
        if not all(isinstance(e, dict) for e in events):
            raise ValueError("the trace holds a line that is not an event")
        return
    if not isinstance(result, dict) or result.get("type") != "end":
        raise ValueError("not an end event")
    status, scored = result.get("status"), result.get("scored")
    if status not in SCORED_STATUSES + UNSCORED or scored is not (status in SCORED_STATUSES):
        raise ValueError(f"status {status!r} with scored {scored!r}")


def facts(verdict: dict, recorded: dict) -> list:
    """The parts of a verdict that no scoring rule changes: per run, its name, status, training steps, mean return and,
    where the recorded run has one, the half-width of its interval. Returns edited so that their mean stays put still
    change the spread; an edit that keeps both is not detected, since a verdict does not store each return. Records
    from before candidate 5, and X5's arms that hid the interval, store none and are checked on the mean alone."""
    shown = [r.get("interval") is not None for r in recorded.get("runs", [])]
    return [(r.get("name"), r.get("status"), r.get("train_steps"),
             None if r.get("mean_return") is None else round(float(r["mean_return"]), 9),
             r.get("interval") if k < len(shown) and shown[k] else None) for k, r in enumerate(verdict.get("runs", []))]


def rescore_batch(batch_dir, tasks) -> dict:
    """Rescore the submissions a batch adopted: per job, its latest attempt, the one rlab.metrics.collect reports.
    Earlier attempts were interrupted or unscored and are not read, so a damaged trace there cannot stop the regrade
    and an interrupted submit is not counted (Codex, public review). What could not be rescored is counted by reason."""
    from collections import Counter
    from pathlib import Path

    from .runs import latest_attempt
    batch_dir = Path(batch_dir)
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"no batch directory {batch_dir}")
    rows, skipped = [], Counter()
    for job in sorted(p for p in batch_dir.iterdir() if p.is_dir() and "__s" in p.name):
        try:
            n, result = latest_attempt(job)
            check_result(job / f"attempt-{n}", result)
        except (OSError, ValueError, TypeError, AttributeError) as exc:  # fails this job, not the regrade (Codex)
            rows.append({"attempt": str(job), "task": job.name.rpartition("__s")[0], "same": False,
                         "error": f"invalid result: {exc}"[:200]})
            continue
        if result is None:
            skipped["unfinished"] += 1
            continue
        if result.get("status") != "submitted":
            skipped["scored without a submission" if result.get("scored") else "unscored"] += 1
            continue
        attempt = job / f"attempt-{n}"
        try:
            row = rescore(attempt, tasks, result)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration) as exc:  # one job's bad record
            row = {"task": job.name.rpartition("__s")[0], "error": f"unreadable record: {type(exc).__name__}", "same": False}
        if row is None:
            row = {"task": job.name.rpartition("__s")[0], "error": "submitted, but the trace has no submit event",
                   "same": False}
        rows.append({"attempt": str(attempt), **row})
    return {"rows": rows, "skipped": dict(skipped)}
