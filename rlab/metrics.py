"""Batch statistics recomputed from result.json and trace.jsonl files.

Confidence intervals are 95% percentile bootstraps that resample tasks (then samples within a task),
because samples of the same task are not independent. Unscored episodes (provider, infrastructure
or harness failures) are counted and excluded from rates; a group with zero scored episodes has no rate.
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from .report import load
from .runs import attempt_result, attempts as attempts_of, batch_jobs, read_attempt

RESAMPLES = 2000


def trajectory_quality(run_dir: Path) -> dict:
    """Process measures recomputed from trace.jsonl. None when the measure has no denominator."""
    return _trajectory_quality(load(Path(run_dir)))


def _trajectory_quality(events):
    tools = [e for e in events if e["type"] == "tool" and e.get("status") != "bad_arguments"]
    ok_versions, crashed_versions, seen, repeats, untested = set(), [], set(), 0, 0
    untried = None
    for e in tools:
        if e.get("status") != "ok":
            continue
        data = e.get("data") or {}
        if e["name"] == "write_file":
            untested += int(untried is not None)
            untried = data["version"]
        if e["name"] == "run_experiment" and data.get("verdict"):
            # A returned crash is an experiment. A refused or interrupted call is not.
            if data["version"] == untried:
                untried = None
            statuses = [r["status"] for r in data["verdict"]["runs"]]
            key = (data["version"], data["budget"])
            repeats += key in seen
            seen.add(key)
            if all(st == "ok" for st in statuses):
                ok_versions.add(data["version"])
            else:
                crashed_versions.append(data["version"])
    submit = next((e for e in tools if e["name"] == "submit" and (e.get("data") or {}).get("version")), None)
    recovered = [any(v > c for v in ok_versions) for c in crashed_versions]
    return {"tested_before_submit": None if submit is None else submit["data"]["version"] in ok_versions,
            "crashed_experiments": len(crashed_versions),
            "crashed_experiments_fixed_later": sum(recovered),  # pooled over experiments, not averaged per episode
            "recovered_after_crash": None if not recovered else sum(recovered) / len(recovered),
            "untested_overwrites": untested, "repeated_experiments": repeats}


def collect(batch_dir: Path, expected: list[tuple[str, int]] | None = None, *, tasks=None) -> list[dict]:
    """One row per job. With `expected`, jobs that never started appear as status "missing" (unscored)."""
    rows = []
    present = set()
    for job_dir, task_id, sample in batch_jobs(Path(batch_dir)):
        present.add((task_id, sample))
        found = attempts_of(job_dir)
        n, result, events = 0, None, []
        if found:
            n, path = found[-1]
            try:
                events = load(path)
            except (OSError, RecursionError) as exc:
                raise ValueError(f"cannot read {path}: {exc}") from exc
            result, _ = read_attempt(path, tasks, events=events)
        unscored, unreadable = [], []
        for i, path in found[:-1]:
            try:
                prior = attempt_result(path, tasks)
            except ValueError:
                unreadable.append(i)
                continue
            if prior and not prior["scored"]:
                unscored.append(prior["status"])
        if result and not result["scored"]:
            unscored.append(result["status"])
        row = {"task_id": task_id, "sample": sample, "attempts": n, "dir": str(job_dir / f"attempt-{n}"),
               "unscored_attempts": unscored}
        if unreadable:
            row["unreadable_prior_attempts"] = unreadable
        row.update(result or {"status": "unfinished", "scored": False})
        if result and result.get("status") == "submitted":
            verdict = (result.get("final") or {}).get("verdict") or {}
            row["final_statuses"] = [r["status"] for r in verdict.get("runs", [])]
            row["final_returns"] = [r["mean_return"] for r in verdict.get("runs", [])]
        if result and result.get("scored"):
            row["quality"] = _trajectory_quality(events)
        rows.append(row)
    for task_id, sample in sorted(set(expected or ()) - present):
        rows.append({"task_id": task_id, "sample": sample, "attempts": 0, "dir": None, "unscored_attempts": [],
                     "status": "missing", "scored": False})
    return rows


def bootstrap(values_by_task: dict[str, list[float]], seed: int = 0) -> tuple[float, float, float]:
    tasks = sorted(values_by_task)
    point = fmean(fmean(values_by_task[t]) for t in tasks)
    if len(tasks) < 2:
        return point, float("nan"), float("nan")
    rng, stats = random.Random(seed), []
    for _ in range(RESAMPLES):
        picks = [rng.choice(tasks) for _ in tasks]
        stats.append(fmean(fmean(rng.choice(values_by_task[t]) for _ in values_by_task[t]) for t in picks))
    stats.sort()
    return point, stats[int(0.025 * RESAMPLES)], stats[int(0.975 * RESAMPLES) - 1]


def unreadable_attempts(rows):
    return [f"{r['task_id']}__s{r['sample']}/attempt-{i}"
            for r in rows for i in r.get("unreadable_prior_attempts", [])]


def summarize(rows: list[dict]) -> dict:
    scored = [r for r in rows if r.get("scored")]
    by_task_reward, by_task_solved = defaultdict(list), defaultdict(list)
    for r in scored:
        by_task_reward[r["task_id"]].append(float(r["reward"] or 0.0))
        by_task_solved[r["task_id"]].append(1.0 if r.get("solved") else 0.0)
    out = {"planned": len(rows), "scored": len(scored),
           "unscored": dict(Counter(r["status"] for r in rows if not r.get("scored"))),
           # an unscored final attempt was not retried (review 1, item 14)
           "retried_unscored_attempts": sum(len(r["unscored_attempts"]) - (r["status"] in r["unscored_attempts"]
                                                                          and not r.get("scored")) for r in rows)}
    excluded = unreadable_attempts(rows)
    if excluded:
        out["unreadable_prior_attempts"] = excluded
    if scored:
        out["solved"] = dict(zip(("rate", "low", "high"), bootstrap(by_task_solved)))
        out["solved"]["count"] = int(sum(sum(v) for v in by_task_solved.values()))
        out["reward"] = dict(zip(("mean", "low", "high"), bootstrap(by_task_reward)))
        out["submitted"] = sum(r["status"] == "submitted" for r in scored)
        out["outcomes"] = dict(Counter(
            "solved" if r.get("solved") else
            "submitted:empty" if r["status"] == "submitted" and r.get("final_statuses") == [] else
            ("no_submission" if r["status"] != "submitted" else "submitted:" + "/".join(r.get("final_statuses", []) or ["?"]))
            for r in scored))
        for key in ("turns", "tool_calls", "experiments", "writes", "no_tool_replies", "bad_arguments",
                    "prompt_tokens", "completion_tokens", "cached_tokens", "model_seconds", "tool_seconds", "wall_seconds"):
            out.setdefault("mean", {})[key] = round(fmean(float(r.get(key) or 0) for r in scored), 2)
        quality = [r["quality"] for r in scored if r.get("quality")]
        if quality:
            submitted_q = [q["tested_before_submit"] for q in quality if q["tested_before_submit"] is not None]
            crashed = sum(q["crashed_experiments"] for q in quality)
            fixed = sum(q["crashed_experiments_fixed_later"] for q in quality)
            out["quality"] = {
                "tested_before_submit": f"{sum(submitted_q)}/{len(submitted_q)}" if submitted_q else "no submissions",
                "crashed_experiments_fixed_later": f"{fixed}/{crashed}",
                "episodes_with_crashes": sum(q["crashed_experiments"] > 0 for q in quality),
                "mean_untested_overwrites": round(fmean(q["untested_overwrites"] for q in quality), 2),
                "mean_repeated_experiments": round(fmean(q["repeated_experiments"] for q in quality), 2)}
        costs = [r["cost_usd"] for r in scored if r.get("cost_usd") is not None]
        out["cost_usd_total"] = round(sum(costs), 4) if costs else None
    return out


def grouped(rows: list[dict], tasks: dict) -> dict:
    groups = {"all": rows}
    train_envs = {t.env_id for t in tasks.values() if t.split == "train"}  # derived, never hand-listed
    for r in rows:
        task = tasks.get(r["task_id"])
        if task:
            groups.setdefault(f"split={task.split}", []).append(r)
            if task.split == "test":
                slice_name = "in-distribution env" if task.env_id in train_envs else "held-out env"
                groups.setdefault(f"slice={slice_name}", []).append(r)
            groups.setdefault(f"kind={task.kind}", []).append(r)
            groups.setdefault(f"env={task.env_id}", []).append(r)
    return {name: summarize(group) for name, group in groups.items()}


def compare(base: list[dict], new: list[dict], seed: int = 0) -> dict:
    """Paired comparison on (task, sample) pairs scored in both batches."""
    a = {(r["task_id"], r["sample"]): r for r in base if r.get("scored")}
    b = {(r["task_id"], r["sample"]): r for r in new if r.get("scored")}
    keys = sorted(a.keys() & b.keys())
    diff_by_task = defaultdict(list)
    for k in keys:
        diff_by_task[k[0]].append(float(b[k]["reward"] or 0) - float(a[k]["reward"] or 0))
    flips = Counter((bool(a[k].get("solved")), bool(b[k].get("solved"))) for k in keys)
    all_a = {(r["task_id"], r["sample"]) for r in base}
    all_b = {(r["task_id"], r["sample"]) for r in new}
    excluded = {"unscored_or_missing_in_base": len((all_a | all_b) - set(a)),
                "unscored_or_missing_in_new": len((all_a | all_b) - set(b))}
    out = {"pairs": len(keys), "tasks": len(diff_by_task), "excluded": excluded,
           "solved_base_only": flips[(True, False)], "solved_new_only": flips[(False, True)],
           "solved_both": flips[(True, True)], "solved_neither": flips[(False, False)]}
    if unreadable := unreadable_attempts(base):
        out["unreadable_prior_attempts"] = unreadable
    if diff_by_task:
        out["reward_diff"] = dict(zip(("mean", "low", "high"), bootstrap(diff_by_task, seed)))
    return out


def markdown(name: str, groups: dict) -> str:
    lines = [f"# {name}", "", "| Group | Scored / planned | Unscored | Solved (95% CI) | Mean reward (95% CI) | "
             "Submitted | Mean tool calls | Mean wall s | Cost |", "|---|---|---|---|---|---|---|---|---|"]
    for group, s in groups.items():
        if s["scored"]:
            solved = (f"{s['solved']['count']}/{s['scored']} episodes; task-weighted {s['solved']['rate']:.2f} "
                      f"[{s['solved']['low']:.2f}, {s['solved']['high']:.2f}]")
            reward = f"{s['reward']['mean']:.3f} [{s['reward']['low']:.3f}, {s['reward']['high']:.3f}]"
            extra = f"{s['submitted']} | {s['mean']['tool_calls']} | {s['mean']['wall_seconds']} | " + (
                f"${s['cost_usd_total']}" if s.get("cost_usd_total") is not None else "n/a")
        else:
            solved, reward, extra = "undefined (0 scored)", "–", "– | – | – | –"
        unscored = ", ".join(f"{k} {v}" for k, v in s["unscored"].items()) or "0"
        lines.append(f"| {group} | {s['scored']}/{s['planned']} | {unscored} | {solved} | {reward} | {extra} |")
    overall = groups["all"]
    if overall.get("unreadable_prior_attempts"):
        lines += ["", "Unreadable prior attempts excluded from retry counts",
                  *("- " + path for path in overall["unreadable_prior_attempts"])]
    if overall.get("quality"):
        q = overall["quality"]
        lines += ["", f"Trajectory quality (all scored): submitted version tested first {q['tested_before_submit']}; "
                  f"episodes with a crashed experiment {q['episodes_with_crashes']}; crashed experiments followed by a "
                  f"working later version {q['crashed_experiments_fixed_later']}; mean untested overwrites "
                  f"{q['mean_untested_overwrites']}; mean experiments repeating an already tested version and budget "
                  f"(each with a new training seed) {q['mean_repeated_experiments']}."]
    if overall.get("outcomes"):
        lines += ["", "Outcomes of scored episodes: " + ", ".join(f"{k} {v}" for k, v in sorted(overall["outcomes"].items()))]
    return "\n".join(lines) + "\n"


def decision_profile(rows: list[dict]) -> dict:
    """What a model does after a solved development experiment, and how often it loops on identical writes.

    Counts over scored episodes, recomputed from each episode's trace: episodes that reached a solved experiment,
    the next tool after every solved experiment, episodes with >=5 consecutive identical write_file payloads, and
    tool calls that repeat the immediately preceding write_file payload.
    """
    import hashlib
    from .report import load
    reached, loops, after, repeated, calls, first_then_submit = 0, 0, Counter(), 0, 0, 0
    for r in rows:
        if not r.get("scored") or not r.get("dir"):
            continue
        tools = [e for e in load(Path(r["dir"])) if e["type"] == "tool"]
        calls += len(tools)
        solved_flags = [e["name"] == "run_experiment" and bool(((e.get("data") or {}).get("verdict") or {}).get("solved"))
                        for e in tools]
        reached += any(solved_flags)
        if any(solved_flags):  # per episode: what came right after the first solved experiment (review 3, I4)
            first = solved_flags.index(True)
            first_then_submit += first + 1 < len(tools) and tools[first + 1]["name"] == "submit"
        for flag, nxt in zip(solved_flags, tools[1:]):
            if flag:
                after[nxt["name"]] += 1
        if solved_flags and solved_flags[-1]:
            after["(episode ended)"] += 1  # a solved experiment as the last call is a non-submission too (review 2)
        streak, best, prev = 0, 0, None
        for e in tools:
            content = e.get("arguments", {}).get("content") if isinstance(e.get("arguments"), dict) else None
            if e["name"] == "write_file" and content is not None:
                h = hashlib.sha256(content.encode()).hexdigest()
                streak = streak + 1 if h == prev else 1
                repeated += streak > 1
                prev, best = h, max(best, streak)
            else:
                prev, streak = None, 0
        loops += best >= 5
    total_after = sum(after.values())
    return {"episodes": sum(bool(r.get("scored")) for r in rows), "reached_solved_experiment": reached,
            "after_solved": dict(after), "submit_after_solved": f"{after['submit']}/{total_after}",
            "identical_write_loops": loops, "repeated_identical_writes": f"{repeated}/{calls}",
            "submit_after_first_solved": f"{first_then_submit}/{reached}"}


def close_calls(rows: list[dict]) -> dict:
    """Hidden-episode verdicts of submitted episodes that more episodes could plausibly flip, recomputed from the
    per-episode returns in each trace with the interval the environment now records (rlab.tasks.close_call)."""
    from .evaluation import interval
    from .report import load
    from .tasks import close_call
    out = {"submitted": 0, "solved": 0, "solved_close": 0, "unsolved": 0, "unsolved_close": 0}
    for r in rows:
        if r.get("status") != "submitted" or not r.get("dir"):
            continue
        submit = next((e for e in load(Path(r["dir"])) if e.get("type") == "tool" and e.get("name") == "submit"
                       and (e.get("data") or {}).get("verdict")), None)
        if submit is None:
            continue
        verdict, runs = submit["data"]["verdict"], {x["name"]: x for x in submit["data"].get("runs", [])}
        scored = []
        for v in verdict["runs"]:
            returns = ((runs.get(v["name"]) or {}).get("eval") or {}).get("returns")
            half = interval(returns)[1] if v["mean_return"] is not None and returns else None
            scored.append({"mean_return": v["mean_return"], "interval": None if half is None else half})
        threshold = submit["data"].get("threshold")
        if threshold is None:
            from .tasks import load_tasks
            threshold = load_tasks()[r["task_id"]].env.solved
        solved = bool(verdict.get("solved"))
        close = close_call(scored, threshold, solved)
        out["submitted"] += 1
        out["solved" if solved else "unsolved"] += 1
        out["solved_close" if solved else "unsolved_close"] += close
    return out
