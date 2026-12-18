"""Rebuild the F1 tables from the three released CSVs with Python 3.11+. No model calls."""
import argparse
import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent
# Snapshot hashes detect changes even when the rounded summary is unchanged.
FILES = {
    "ablations.csv": "a2e21b14be4ee3a5b2a2097e15e2e420698ab1955e026b6f3370248b3f886031",
    "confirmatory-results.csv": "2802d4304b8106ff5469a9e5df6f38417ef3263c24b41383285869dda80fe9aa",
    "behavior-analysis.csv": "7d8491da9703a3e810bb782fc94746ed2bc7e09483c7407fa001ed289da6aec0",
}
DEV = ("Base", "A2", "B", "C", "D", "Bv", "Dv")
CONFIRM = ("Base", "A2", "B0", "B1")
HELD_OUT = ("acrobot-", "cliffwalking-", "mcc-")
REFERENCE_MISSES = {"mountaincar-confirm-crash", "acrobot-confirm-crash"}


def read(name, arms, n_tasks, samples):
    text = (ROOT / name).read_text(encoding="utf-8")
    if hashlib.sha256(text.encode()).hexdigest() != FILES[name]:
        raise ValueError(f"Changed F1 snapshot: {name}")
    groups = {a: {} for a in arms}
    for row in csv.DictReader(text.splitlines()):
        group = groups[row["arm"]]
        key = row["task_id"], int(row["sample"])
        if key in group:
            raise ValueError(f"Duplicate in {name}: {key}")
        group[key] = row
    tasks = {task for task, _ in groups["Base"]}
    expected = {(task, i) for task in tasks for i in range(samples)}
    if len(tasks) != n_tasks or any(g.keys() != expected for g in groups.values()):
        raise ValueError(f"Unmatched task/sample grid in {name}")
    return groups


def paired_interval(delta):
    """Resample whole tasks, then paired sample differences within each drawn task."""
    by_task = defaultdict(list)
    for (task, sample), value in sorted(delta.items()):
        by_task[task].append(value)
    tasks = sorted(by_task)
    rng = random.Random(0)
    draws = []
    for _ in range(2000):
        picks = [rng.choice(tasks) for _ in tasks]
        draws.append(fmean(fmean(rng.choice(by_task[t]) for _ in by_task[t]) for t in picks))
    draws.sort()
    # Match the original evaluator's zero-based percentile indices.
    return fmean(map(fmean, by_task.values())), draws[50], draws[1949]


def table(header, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(header), line(["---"] + ["---:"] * (len(header) - 1)), *map(line, rows)])


def results():
    dev = read("ablations.csv", DEV, 10, 1)
    final = read("confirmatory-results.csv", CONFIRM, 16, 2)
    behavior = read("behavior-analysis.csv", CONFIRM, 16, 2)
    keys = sorted(final["Base"])
    if sorted(behavior["Base"]) != keys:
        raise ValueError("Behavior and confirmation keys differ")

    def summary(group):
        rows = list(group.values())
        submitted = sum(r["status"] == "submitted" for r in rows)
        solved = sum(int(r["solved"]) for r in rows)
        return [f"{submitted}/{len(rows)}", f"{solved}/{len(rows)}", f"{fmean(float(r['reward']) for r in rows):.4f}"]

    scores = {a: fmean(float(r["reward"]) for r in dev[a].values()) for a in DEV}
    winner = max(("Dv", "D", "Bv", "B", "C"), key=scores.get)
    if winner != "B":
        raise ValueError("Selection disagrees with the B checkpoints used for confirmation")
    development = table(["Recipe", "Submitted", "Solved", "Mean reward"],
                        [[a, *summary(dev[a])] for a in DEV])

    def difference(a, subset):
        def reward(arm, k):
            if arm == "both":
                return (reward("B0", k) + reward("B1", k)) / 2
            return float(final[arm][k]["reward"])
        d, lo, hi = paired_interval({k: reward(a, k) - reward("Base", k) for k in subset})
        return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"

    confirmation = table(["Model", "Submitted", "Solved", "Mean reward", "Difference vs Base [95% interval]"],
                         [[a, *summary(final[a]), difference(a, keys) if a != "Base" else "—"]
                          for a in ("Base", "B0", "B1", "A2")] +
                         [["B seed average", "—", "—", "—", difference("both", keys)]])

    def actions(arm):
        rows = behavior[arm].values()

        def count(field):
            return sum(int(r[field]) for r in rows)

        def rate(n, d):
            return f"{count(n)}/{count(d)}"

        solved = sum(int(r["solved"]) for r in final[arm].values())
        return [arm, f"{count('runnable')}/{len(rows)}", rate("repeats", "writes"), rate("recovered", "failed"),
                rate("improved", "unsolved_runs"), rate("invalid", "tools"), f"{count('dependent')}/{solved}",
                f"{count('tokens') / len(rows):,.0f}", f"{fmean(float(r['wall_seconds']) for r in rows):.1f}"]

    diagnostics = table(["Model", "Ran", "Repeats", "Recovered", "Improved", "Invalid", "Budget sensitive",
                         "Tokens", "Seconds"], [actions(a) for a in CONFIRM])
    slices = {
        "Reference solved": [k for k in keys if k[0] not in REFERENCE_MISSES],
        "Crash": [k for k in keys if k[0].endswith("-crash")],
        "Silent": [k for k in keys if k[0].endswith("-silent")],
        "Environments held out of training": [k for k in keys if k[0].startswith(HELD_OUT)],
        "Familiar environments": [k for k in keys if not k[0].startswith(HELD_OUT)],
    }
    breakdown = table(["Subset", "Pairs", "B0 vs Base [95% interval]"],
                      [[s, len(subset), difference("B0", subset)] for s, subset in slices.items()])
    return {"confirmation": confirmation, "development": development,
            "behavior": diagnostics, "subsets": breakdown}


def check(readme, tables):
    for key, value in tables.items():
        parts = readme.split(f"<!-- f1-{key} -->")
        if len(parts) != 3 or parts[1].strip() != value:
            raise ValueError(f"README differs from F1 data: {key}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Also check the four published tables")
    args = parser.parse_args()
    tables = results()
    if args.check:
        check((ROOT / "README.md").read_text(encoding="utf-8"), tables)
    print("\n\n".join(tables.values()))
