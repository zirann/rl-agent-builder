"""Two ways to evaluate an archived program without calling the model.

rescore and rescore_batch apply a scoring rule to recorded returns. A valid empty submission keeps its zero.
paired_runs and regrade retrain programs on matched seeds at one budget. Use these to compare two edits
when the original experiments also changed the budget or the training seed.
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
    """Cache within one sandbox image, keyed by program, complete dispatch, scoring code and both runs."""
    scope = None
    if cache is not None:
        scope = (hashlib.sha256(source.encode()).hexdigest(), scoring_digest(),
                 json.dumps(task.dispatch(), sort_keys=True), getattr(sandbox, "image", None))
    out = []
    for runs in pairs:
        key = (scope, tuple(runs))
        if cache is None or key not in cache:
            result = score(sandbox, task, source, runs)
            if cache is not None and "infra_error" not in result:
                cache[key] = result
        else:
            result = cache[key]
        out.append(result)
    return out


def _rescore(data, task, end):
    """The record already agrees with itself. Compare the old verdict with today's rule."""
    row = {"task": task.id, "recorded_reward": end["reward"], "recorded_solved": end["solved"]}
    recorded = data["verdict"]
    if recorded is None:
        if task.starter:
            raise ValueError("an empty submission cannot have starter code")
        return {**row, "same": True, "empty": True, "reward": 0.0, "solved": False}
    try:
        verdict = verify(task.env, data["runs"], evaluation_runs(task, "final"))
    except ResultMismatch as exc:
        return {**row, "error": f"stored results do not match the task: {exc}", "same": False}
    same = abs(recorded["reward"] - verdict["reward"]) < 1e-9 and recorded["solved"] is verdict["solved"]
    return {**row, "reward": verdict["reward"], "solved": verdict["solved"], "same": same}


def rescore(attempt_dir, tasks, adopted: dict | None = None) -> dict | None:
    """Rescore a completed batch submission. Validate both outcome copies even when called directly."""
    from .runs import read_attempt
    try:
        end, data = read_attempt(Path(attempt_dir), tasks, regrade=True)
    except ValueError as exc:
        return {"same": False, "error": f"stored results do not match the task or record: {exc}"}
    if adopted is not None and end != adopted:
        raise ValueError("adopted result differs from attempt")
    if data is None:
        return None
    return _rescore(data, tasks[end["task_id"]], end)

def rescore_batch(batch_dir, tasks) -> dict:
    """Rescore the latest attempt per job. A corrupt record fails its job without hiding the rest."""
    from collections import Counter

    from .runs import attempts, batch_jobs, read_attempt
    batch_dir = Path(batch_dir)
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"no batch directory {batch_dir}")
    rows, skipped = [], Counter()
    for job, task_id, _ in batch_jobs(batch_dir):
        attempt = job
        try:
            if not job.is_dir():
                raise ValueError("not a readable job directory")
            found = attempts(job)
            if not found:
                skipped["unfinished"] += 1
                continue
            _, attempt = found[-1]
            result, data = read_attempt(attempt, tasks, regrade=True)
            if result is None:
                skipped["unfinished"] += 1
                continue
            task = tasks[result["task_id"]]
            if data is None:
                skipped["scored without a submission" if result["scored"] else "unscored"] += 1
                continue
            row = _rescore(data, task, result)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
            row = {"task": task_id, "error": f"invalid result: {exc}", "same": False}
        rows.append({"attempt": str(attempt), **row})
    return {"rows": rows, "skipped": dict(skipped)}
