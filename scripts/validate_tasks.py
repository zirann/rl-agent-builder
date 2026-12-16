"""Validate the repair and improve tasks in the real sandbox and record everything in tasks/validation.json.

For every repair/improve task and each of three validation salts, one final-purpose evaluation (both runs:
standard labels and the hidden relabeling, scored by rlab.tasks.verify) of
  - the starter: a repair starter must not be solved (reward < 1) in any salt; an improve starter must run
    (status ok in both runs) and not be solved in any salt;
  - the fix: for repair, undoing the injection must give the reference byte for byte, and that reference
    is evaluated under the task's own id; for improve, the environment's reference. Solved in >= 2 of 3.
Dataset checks: tasks.jsonl equals a fresh scripts/make_tasks.py build and loads with load_tasks().

    .venv/bin/python scripts/validate_tasks.py                      # all tasks (~156 sandbox jobs, 4 at a time)
    .venv/bin/python scripts/validate_tasks.py --task taxi-repair-a # re-run a subset, merged into the file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import make_tasks  # noqa: E402
from rlab.sandbox import IMAGE, Sandbox  # noqa: E402
from rlab.tasks import evaluation_runs, load_tasks, verify  # noqa: E402

SALTS = ("taskval-1", "taskval-2", "taskval-3")   # distinct from the public salt and any private test salt
OUT = ROOT / "tasks" / "validation.json"
HEAVY = ("Pendulum-v1", "Acrobot-v1", "CartPole-v1")  # scheduled first so the 4 slots stay busy


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def evaluate(sandbox: Sandbox, task, source: str, salt: str) -> dict:
    runs = evaluation_runs(task, "final", salt=salt)
    for attempt in (1, 2):  # one retry for infrastructure errors, which are never the program's fault
        job = sandbox.run(source, task.env.sandbox_config(), runs)
        if not job.infra_error:
            break
    if job.infra_error:
        return {"salt": salt, "infra_error": job.infra_error, "reward": None, "solved": None, "runs": []}
    result = verify(task.env, job.runs, runs)
    return {"salt": salt, "reward": round(result["reward"], 4), "solved": result["solved"],
            "seconds": job.seconds, "attempts": attempt,
            "runs": [{"name": r["name"], "status": r["status"], "train_steps": r["train_steps"],
                      "mean_return": None if r["mean_return"] is None else round(r["mean_return"], 3),
                      "error": (r["error"] or "")[-300:] or None} for r in result["runs"]]}


def judge(kind: str, starter: list[dict], fix: list[dict], fix_is_reference: bool) -> dict:
    complete = all(r["reward"] is not None for r in starter + fix)
    fix_solved = sum(bool(r["solved"]) for r in fix)
    criteria = {"no_infra_errors": complete, "fix_solved_in_at_least_2_of_3": fix_solved >= 2,
                "starter_never_solved": all(r["reward"] is not None and r["reward"] < 1 for r in starter)}
    if kind == "repair":
        criteria["fix_equals_reference_byte_for_byte"] = fix_is_reference
    else:
        criteria["starter_runs_ok_in_every_run"] = all(run["status"] == "ok" for r in starter for run in r["runs"])
    return {"criteria": criteria, "fix_solved": f"{fix_solved}/{len(fix)}",
            "starter_solved": f"{sum(bool(r['solved']) for r in starter)}/{len(starter)}",
            "passed": all(criteria.values())}


README = ROOT / "tasks" / "README.md"
TABLE_START, TABLE_END = "<!-- TASK TABLE START (scripts/validate_tasks.py) -->", "<!-- TASK TABLE END -->"


def task_table(report: dict) -> str:
    """Markdown table of every task, derived from tasks.jsonl metadata and the validation report."""
    built, meta = make_tasks.build()
    rows = ["| id | split | kind | env | bug type (effect) or weakness | validation: starter solved / fix solved (3 salts) |",
            "|---|---|---|---|---|---|"]
    for t in built:
        if t.kind == "build":
            rows.append(f"| {t.id} | {t.split} | build | {t.env_id} | - | not validated here (no starter) |")
            continue
        info, entry = meta[t.id], report["tasks"].get(t.id)
        what = f"{info['bug_type']} ({info['effect']})" if t.kind == "repair" else info["weakness"].split(";")[0]
        if entry is None:
            outcome = "not validated"
        else:
            outcome = (f"{'PASS' if entry['passed'] else 'FAIL'}: starter {entry['starter_solved']}, "
                       f"fix {entry['fix_solved']}")
        rows.append(f"| {t.id} | {t.split} | {t.kind} | {t.env_id} | {what} | {outcome} |")
    return "\n".join(rows)


def update_readme(report: dict) -> None:
    if not README.exists() or TABLE_START not in README.read_text():
        return
    text = README.read_text()
    head, _, rest = text.partition(TABLE_START)
    _, _, tail = rest.partition(TABLE_END)
    README.write_text(head + TABLE_START + "\n" + task_table(report) + "\n" + TABLE_END + tail)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", action="append", help="validate only these task ids (repeatable)")
    args = parser.parse_args(argv)

    built, meta = make_tasks.build()
    on_disk = make_tasks.TASKS_FILE.read_text()
    dataset = {"tasks_jsonl_equals_fresh_build": on_disk == make_tasks.render(built),
               "load_tasks_ok": True, "task_count": len(load_tasks()),
               "build_tasks": sorted(t.id for t in built if t.kind == "build")}
    tasks = load_tasks()
    selected = [tid for tid in meta if not args.task or tid in args.task]
    unknown = set(args.task or []) - set(meta)
    if unknown:
        raise SystemExit(f"unknown or build task ids: {sorted(unknown)}")

    sources = {}
    for tid in selected:
        task, info = tasks[tid], meta[tid]
        reference = (make_tasks.REFERENCES / info["reference"]).read_text()
        if info["kind"] == "repair":
            bug = next(b for b in make_tasks.BUGS if b.task_id == tid)
            fixed = make_tasks.undo(task.starter, bug, info["reference_line"])
            sources[tid] = (task.starter, fixed, fixed == reference)
        else:
            sources[tid] = (task.starter, reference, True)

    jobs = [(tid, role, salt) for tid in selected for role in ("starter", "fix") for salt in SALTS]
    jobs.sort(key=lambda j: tasks[j[0]].env_id not in HEAVY)
    sandbox = Sandbox(cpus=(0, 1, 2, 3))
    sandbox.remove_orphans(older_than_s=3600)
    started = time.monotonic()

    def work(job):
        tid, role, salt = job
        source = sources[tid][0] if role == "starter" else sources[tid][1]
        result = evaluate(sandbox, tasks[tid], source, salt)
        print(f"[{time.monotonic() - started:6.0f}s] {tid:22s} {role:7s} {salt}: reward {result['reward']} "
              f"solved {result['solved']} " + " ".join(f"{r['name']}={r['status']}:{r['mean_return']}"
                                                       for r in result["runs"]), flush=True)
        return job, result

    with ThreadPoolExecutor(max_workers=sandbox.slots) as pool:
        results = dict(pool.map(work, jobs))

    previous = json.loads(OUT.read_text()) if OUT.exists() and args.task else {}
    entries = previous.get("tasks", {})
    for tid in selected:
        task, info = tasks[tid], meta[tid]
        starter = [results[(tid, "starter", s)] for s in SALTS]
        fix = [results[(tid, "fix", s)] for s in SALTS]
        entry = {"env_id": task.env_id, "kind": task.kind, "split": task.split, "reference": info["reference"],
                 "starter_sha256": sha(task.starter), "fix_sha256": sha(sources[tid][1])}
        if info["kind"] == "repair":
            entry.update(bug_type=info["bug_type"], effect=info["effect"], reference_line=info["reference_line"])
        else:
            entry.update(starter_file=info["starter_file"], weakness=info["weakness"])
        entry.update(judge(info["kind"], starter, fix, sources[tid][2]), starter_runs=starter, fix_runs=fix)
        entries[tid] = entry
    ordered = {tid: entries[tid] for tid in meta if tid in entries}
    report = {"generated": time.strftime("%Y-%m-%d %H:%M:%S"), "image": IMAGE, "purpose": "final",
              "salts": list(SALTS), "dataset": dataset,
              "summary": {"passed": [t for t, e in ordered.items() if e["passed"]],
                          "failed": [t for t, e in ordered.items() if not e["passed"]],
                          "not_validated": [t for t in meta if t not in ordered]},
              "tasks": ordered}
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    update_readme(report)
    print(f"wrote {OUT.relative_to(ROOT)}: {len(report['summary']['passed'])} passed, "
          f"{len(report['summary']['failed'])} failed {report['summary']['failed']}, "
          f"dataset {dataset}, {time.monotonic() - started:.0f} s")
    return 0 if dataset["tasks_jsonl_equals_fresh_build"] and not report["summary"]["failed"] else 1


if __name__ == "__main__":
    sys.exit(main())
