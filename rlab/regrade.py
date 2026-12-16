"""Two ways to evaluate an archived program without calling the model.

rescore and rescore_batch apply a scoring rule to recorded returns. A valid empty submission keeps its zero.
paired_runs and regrade retrain programs on matched seeds at one budget. Use these to compare two edits
when the original experiments also changed the budget or the training seed.
"""
from __future__ import annotations

import hashlib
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
    if not isinstance(recorded.get("runs"), list) or facts(recorded, recorded) != facts(verdict, recorded):
        return {**row, "error": "the submit event's results and its verdict disagree", "same": False}
    same = abs(recorded["reward"] - verdict["reward"]) < 1e-9 and recorded["solved"] is verdict["solved"]
    return {**row, "reward": verdict["reward"], "solved": verdict["solved"], "same": same}


def rescore(attempt_dir, tasks, adopted: dict | None = None) -> dict | None:
    """Rescore a completed batch submission. Validate both outcome copies even when called directly."""
    from .runs import read_attempt
    end, data = read_attempt(Path(attempt_dir))
    if adopted is not None and end != adopted:
        raise ValueError("adopted result differs from attempt")
    if data is None:
        return None
    return _rescore(data, tasks[end["task_id"]], end)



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
    """Rescore the latest attempt per job. A corrupt record fails its job without hiding the rest."""
    from collections import Counter

    from .runs import attempts, read_attempt
    batch_dir = Path(batch_dir)
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"no batch directory {batch_dir}")
    rows, skipped = [], Counter()
    for job in sorted(p for p in batch_dir.iterdir() if p.is_dir() and "__s" in p.name):
        attempt = job
        try:
            found = attempts(job)
            if not found:
                skipped["unfinished"] += 1
                continue
            _, attempt = found[-1]
            result, data = read_attempt(attempt)
            if result is None:
                skipped["unfinished"] += 1
                continue
            task = tasks[result["task_id"]]
            if data is None:
                skipped["scored without a submission" if result["scored"] else "unscored"] += 1
                continue
            row = _rescore(data, task, result)
        except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
            row = {"task": job.name.rpartition("__s")[0], "error": f"invalid result: {exc}", "same": False}
        rows.append({"attempt": str(attempt), **row})
    return {"rows": rows, "skipped": dict(skipped)}
