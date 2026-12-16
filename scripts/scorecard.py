"""Recompute the published comparison from a fixed set of per-episode outcomes."""
import argparse
import csv
from pathlib import Path
from statistics import fmean

from rlab.metrics import compare
from rlab.tasks import load_tasks

DATA = Path(__file__).resolve().parents[1] / "benchmarks"
PLAN = {
    "E2": ("DeepSeek Flash", "test", 3),
    "E3": ("DeepSeek Flash", "train", 4),
    "E4": ("Qwen3.5-4B base", "test", 3),
    "E5": ("Qwen3.5-4B LoRA", "test", 3),
}


def outcomes(path):
    tasks = load_tasks()
    expected = {(batch, task.id, k) for batch, (_, split, n) in PLAN.items()
                for task in tasks.values() if task.split == split for k in range(n)}
    groups = {batch: [] for batch in PLAN}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["batch"], row["task_id"], int(row["sample"])
            if key not in expected:
                raise ValueError(f"Duplicate or unexpected sample {key}")
            expected.remove(key)
            reward = float(row["reward"])
            if row["status"] not in ("submitted", "no_submission") or not 0 <= reward <= 1:
                raise ValueError(f"Invalid outcome {key}")
            if row["solved"] not in ("0", "1") or (row["solved"] == "1") != (reward == 1):
                raise ValueError(f"Invalid solved flag {key}")
            if row["status"] == "no_submission" and reward:
                raise ValueError(f"Nonzero reward without submission {key}")
            groups[key[0]].append(dict(task_id=key[1], sample=key[2], reward=reward, scored=True,
                                       solved=bool(int(row["solved"])), submitted=row["status"] == "submitted"))
    if expected:
        raise ValueError(f"Missing {len(expected)} planned samples")
    return groups


def table(groups):
    lines = ["| Batch | Model | Split | Submitted | Solved | Mean reward |",
             "|---|---|---|---:|---:|---:|"]
    for batch, (model, split, _) in PLAN.items():
        rows = groups[batch]
        submitted = sum(r["submitted"] for r in rows)
        solved = sum(r["solved"] for r in rows)
        mean = fmean(r["reward"] for r in rows)
        lines.append(f"| {batch} | {model} | {split} | {submitted}/{len(rows)} | "
                     f"{solved}/{len(rows)} | {mean:.3f} |")
    paired = compare(groups["E4"], groups["E5"])
    d = paired["reward_diff"]
    lines += ["", f"E5 minus E4 over {paired['pairs']} pairs on {paired['tasks']} tasks was "
              f"**{d['mean']:+.3f}** in mean reward (95% task-clustered bootstrap interval "
              f"[{d['low']:+.3f}, {d['high']:+.3f}])."]
    tasks = load_tasks()
    train_envs = {task.env_id for task in tasks.values() if task.split == "train"}
    lines += ["", "| Student test slice | Base solved | LoRA solved |", "|---|---:|---:|"]
    for seen, label in [(True, "Environments in the training split"), (False, "Held-out environments")]:
        counts = []
        for batch in ("E4", "E5"):
            subset = [r for r in groups[batch] if (tasks[r["task_id"]].env_id in train_envs) == seen]
            counts.append(f"{sum(r['solved'] for r in subset)}/{len(subset)}")
        lines.append(f"| {label} | {counts[0]} | {counts[1]} |")
    return "\n".join(lines)


def check_table(readme, result):
    marker = "<!-- scorecard -->"
    if readme.count(marker) != 2 or readme.split(marker)[1].strip() != result:
        raise ValueError("README results differ from the episode data")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the results block in README.md")
    args = parser.parse_args()
    result = table(outcomes(DATA / "episodes.csv"))
    print(result)
    if args.check:
        readme = (DATA.parent / "README.md").read_text()
        check_table(readme, result)
