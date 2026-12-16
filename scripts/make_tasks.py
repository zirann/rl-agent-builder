"""Generate tasks/tasks.jsonl: the existing build tasks plus the repair and improve tasks.

Repair starter = a reference learner from tasks/references/ with exactly one injected defect. Each
defect is an explicit (old, new) string replacement below. `inject` asserts that `old` occurs exactly
once in the reference and that undoing the replacement gives the reference back byte for byte, so the
dataset is reproducible and every defect is auditable.
Improve starter = a weak learner stored verbatim in tasks/references/weak_*.py.
Build tasks are carried over unchanged (ids, splits, order) from the current tasks.jsonl.

Splits: train environments get <env>-repair-a, -repair-b and -improve in "train" and <env>-repair-c in
"test" (a bug type the environment's train tasks do not use). Held-out environments get <env>-repair and
<env>-improve, both "test".

    .venv/bin/python scripts/make_tasks.py           # rewrite tasks/tasks.jsonl
    .venv/bin/python scripts/make_tasks.py --check   # exit 1 if tasks.jsonl differs from a fresh build
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from rlab.tasks import Task, load_tasks  # noqa: E402

TASKS_FILE = ROOT / "tasks" / "tasks.jsonl"
REFERENCES = ROOT / "tasks" / "references"

ENV_IDS = {"cartpole": "CartPole-v1", "mountaincar": "MountainCar-v0", "frozenlake": "FrozenLake-v1",
           "taxi": "Taxi-v3", "pendulum": "Pendulum-v1", "acrobot": "Acrobot-v1",
           "cliffwalking": "CliffWalking-v1", "mcc": "MountainCarContinuous-v0"}
TRAIN_ENVS = ("cartpole", "mountaincar", "frozenlake", "taxi", "pendulum")
HELD_OUT_ENVS = ("acrobot", "cliffwalking", "mcc")

# The learner that solves each environment (evidence: tasks/validation.json).
REFERENCE = {"cartpole": "cartpole_reinforce.py", "mountaincar": "mountaincar_sarsa_lambda.py",
             "frozenlake": "frozenlake_model_based.py", "taxi": "taxi_dyna_q.py",
             "pendulum": "pendulum_sarsa_lambda.py", "acrobot": "acrobot_sarsa_lambda.py",
             "cliffwalking": "cliffwalking_qlearning.py", "mcc": "mcc_sarsa_lambda.py"}

# Improve starters: (file, weakness in plain words).
WEAK = {
    "cartpole": ("weak_cartpole_qlearning.py",
                 "tabular Q-learning on a coarse 3x3x8x8 grid; unstable, never reliably balances for 475+ steps "
                 "(calibration: best 303 at 200k steps)"),
    "mountaincar": ("weak_mountaincar_qlearning.py",
                    "tabular Q-learning with epsilon-greedy dithering; random exploration almost never reaches "
                    "the flag within 50k steps, so it stays at -200"),
    "frozenlake": ("weak_frozenlake_mc_control.py",
                   "first-visit Monte Carlo control with a decaying epsilon-soft policy; high-variance returns, "
                   "greedy policy far below 0.6"),
    "taxi": ("weak_taxi_qlearning.py",
             "tabular Q-learning with step size 0.1 (poor hyperparameter); with this budget it essentially "
             "never delivers the passenger (calibration: alpha 0.5 reaches the optimum)"),
    "pendulum": ("weak_pendulum_qlearning.py",
                 "tabular Q-learning on a 20x20 grid with epsilon-greedy exploration; far too slow, around -1000"),
    "acrobot": ("weak_acrobot_qlearning.py",
                "tabular Q-learning on a 6^4 grid with epsilon-greedy exploration; around -300 to -400"),
    "cliffwalking": ("weak_cliffwalking_mc_control.py",
                     "first-visit Monte Carlo control with a decaying epsilon-soft policy; long, cliff-heavy "
                     "episodes make the estimates too noisy within 25k steps"),
    "mcc": ("weak_mcc_qlearning.py",
            "tabular Q-learning with zero-initialised values and epsilon-greedy dithering; random exploration "
            "never reaches the flag, so it learns to apply no force (return about 0)"),
}


@dataclass(frozen=True)
class Bug:
    task_id: str
    bug_type: str
    effect: str   # "crash": the run errors and the message points at the cause; "silent": runs, learns badly
    old: str
    new: str
    words: str


BUGS = [
    # ---------------------------------------------------------------- CartPole (REINFORCE)
    Bug("cartpole-repair-a", "old-gym-api-step", "crash",
        old="""            obs, r, terminated, truncated, _ = env.step(a)
            steps += 1
            xs.append(x)
            actions.append(a)
            rewards.append(r)
            done = terminated or truncated
""",
        new="""            obs, r, done, _ = env.step(a)
            steps += 1
            xs.append(x)
            actions.append(a)
            rewards.append(r)
""",
        words="env.step is unpacked as the old Gym 4-tuple `obs, r, done, _` and the `done = terminated or "
              "truncated` line is removed; the first step raises ValueError (too many values to unpack)."),
    Bug("cartpole-repair-b", "returns-in-wrong-direction", "silent",
        old="        for t in reversed(range(len(rewards))):\n",
        new="        for t in range(len(rewards)):\n",
        words="the returns-to-go loop runs forward instead of backward, so G_t accumulates past rewards and "
              "grows with t; after normalisation the update reinforces the actions just before the pole falls."),
    Bug("cartpole-repair-c", "truncation-not-handled", "crash",
        old="            done = terminated or truncated\n",
        new="            done = terminated\n",
        words="the episode loop ends only on `terminated`; once training is good enough to reach the 500-step "
              "time limit (truncated), the next env.step raises 'call env.reset() ... after an episode ends'. "
              "The crash appears late in training, not at the first step."),
    # ---------------------------------------------------------------- MountainCar (Sarsa(lambda), tile coding)
    Bug("mountaincar-repair-a", "old-gym-api-reset", "crash",
        old="    obs, _ = env.reset(seed=seed)\n",
        new="    obs = env.reset(seed=seed)\n",
        words="the first env.reset() result is used as a single value (old Gym API), so `obs` is the tuple "
              "(obs, info) and tiles() fails converting it to a float array."),
    Bug("mountaincar-repair-b", "step-size-not-scaled", "silent",
        old="alpha=0.5 / N_TILINGS,",
        new="alpha=0.5,",
        words="the tile-coding step size is not divided by the number of tilings (0.5 instead of 0.5/16); "
              "with 16 active features per update the weights diverge (overflow, then NaN) and the greedy "
              "policy degenerates to a constant action."),
    # Rejected for this slot after a local screen: bootstrapping through the terminal state and treating
    # truncation as termination both still solved MountainCar in 3/4 and 5/6 seed sets (too weak a defect).
    Bug("mountaincar-repair-c", "feature-normalisation", "silent",
        old="    x = np.clip((np.asarray(obs, dtype=float) - LOW) / (HIGH - LOW), 0.0, 1.0) * N_TILES\n",
        new="    x = np.clip((np.asarray(obs, dtype=float) - LOW) / HIGH, 0.0, 1.0) * N_TILES\n",
        words="the tile coder normalises by HIGH instead of the range HIGH - LOW; after clipping, every position "
              "right of -0.6 and every positive velocity fall into the same edge tile, so the learner cannot see "
              "where the car is on the right side of the valley."),
    # ---------------------------------------------------------------- FrozenLake (counts + value iteration)
    Bug("frozenlake-repair-a", "action-is-array", "crash",
        old="        a = int(rng.integers(n_actions))\n",
        new="        a = rng.integers(n_actions, size=1)\n",
        words="the exploratory action is drawn with size=1, so env.step receives a shape-(1,) array instead of "
              "an int and raises 'invalid action array([..])'."),
    Bug("frozenlake-repair-b", "exploration-off-by-one", "silent",
        old="        a = int(rng.integers(n_actions))\n",
        new="        a = int(rng.integers(n_actions - 1))\n",
        words="exploration draws from rng.integers(n_actions - 1) (exclusive upper bound), so the last action "
              "index is never tried; its estimated value stays 0 and it is never chosen. Without it the best "
              "possible success rate is about 0.22 in either labeling (value iteration on the true model)."),
    Bug("frozenlake-repair-c", "old-gym-api-reset", "crash",
        old="    s, _ = env.reset(seed=seed)\n",
        new="    s = env.reset(seed=seed)\n",
        words="the first env.reset() result is used as a single value (old Gym API), so `s` is the tuple "
              "(obs, info) and indexing the count table with it raises IndexError."),
    # ---------------------------------------------------------------- Taxi (Dyna-Q)
    Bug("taxi-repair-a", "no-reset-after-episode-end", "crash",
        old="""        if terminated or truncated:
            s2, _ = env.reset()
""",
        new="",
        words="the env.reset() after an episode ends is removed; the first step after a drop-off or time limit "
              "raises 'call env.reset() before env.step() and after an episode ends'."),
    Bug("taxi-repair-b", "wrong-state-in-target", "silent",
        old="        target = r if terminated else r + gamma * np.max(q[s2])\n",
        new="        target = r if terminated else r + gamma * np.max(q[s])\n",
        words="the TD target bootstraps from max Q(s, .) of the current state instead of the next state s2, "
              "so value never propagates along paths and the greedy policy cannot navigate."),
    Bug("taxi-repair-c", "act-returns-value-not-action", "crash",
        old="        return int(np.argmax(self.q[int(obs)]))\n",
        new="        return np.max(self.q[int(obs)])\n",
        words="GreedyPolicy.act returns the maximal Q-value (a float) instead of the argmax action; training "
              "runs normally, then evaluation fails because a float is not a valid Discrete action. The error "
              "has no agent.py frame (it is raised when the action is encoded)."),
    # ---------------------------------------------------------------- Pendulum (Sarsa(lambda), tile coding)
    Bug("pendulum-repair-a", "discrete-api-on-box-space", "crash",
        old="    n_actions = len(TORQUES)\n",
        new="    n_actions = env.action_space.n\n",
        words="the number of actions is read from env.action_space.n, which a Box space does not have "
              "(AttributeError at the start of train)."),
    Bug("pendulum-repair-b", "act-returns-index-not-torque", "silent",
        old="        return float(TORQUES[np.argmax(self.w[:, tiles(obs)].sum(axis=1))])\n",
        new="        return int(np.argmax(self.w[:, tiles(obs)].sum(axis=1)))\n",
        words="GreedyPolicy.act returns the discrete action index (0..4) instead of the torque TORQUES[index]; "
              "the env clips it to [-2, 2], so evaluation only ever applies torque 0, 1 or 2 in one direction. "
              "Training (which uses TORQUES[a]) looks fine; only evaluation is wrong."),
    Bug("pendulum-repair-c", "td-error-sign", "silent",
        old="            delta = r - w[a, f].sum()\n",
        new="            delta = w[a, f].sum() - r\n",
        words="the TD error is computed as prediction minus reward instead of reward minus prediction (the "
              "bootstrap term is still added), so updates push values away from their targets and diverge."),
    # ---------------------------------------------------------------- held-out environments
    Bug("acrobot-repair", "old-gym-api-seed", "crash",
        old="    obs, _ = env.reset(seed=seed)\n",
        new="    env.seed(seed)\n    obs, _ = env.reset()\n",
        words="seeding uses the removed old Gym call env.seed(seed) before a plain env.reset(); raises "
              "AttributeError ('Env' object has no attribute 'seed') at the start of train."),
    Bug("cliffwalking-repair", "state-not-advanced", "silent",
        old="""            s2, _ = env.reset()
        s = s2
""",
        new="""            s2, _ = env.reset()
""",
        words="the `s = s2` line is removed, so the learner keeps acting and updating as if it were always in "
              "the first state; the Q-table is never filled in for other states and the greedy policy loops "
              "until the time limit."),
    Bug("mcc-repair", "no-optimistic-initialisation", "silent",
        old="q0=100.0",
        new="q0=0.0",
        words="the action values start at 0 instead of the optimistic 100 (the goal bonus); with no exploration "
              "noise the zero-force action (reward 0) looks best forever, the car never finds the flag and the "
              "return stays about 0."),
]


def repair_ids(env: str) -> list[tuple[str, str]]:
    if env in TRAIN_ENVS:
        return [(f"{env}-repair-a", "train"), (f"{env}-repair-b", "train"), (f"{env}-repair-c", "test")]
    return [(f"{env}-repair", "test")]


def improve_split(env: str) -> str:
    return "train" if env in TRAIN_ENVS else "test"


def inject(reference: str, bug: Bug) -> str:
    count = reference.count(bug.old)
    assert count == 1, f"{bug.task_id}: replacement must match the reference exactly once, matched {count}"
    starter = reference.replace(bug.old, bug.new)
    assert starter != reference, f"{bug.task_id}: replacement changes nothing"
    assert undo(starter, bug, defect_line(reference, bug)) == reference, f"{bug.task_id}: replacement does not invert"
    return starter


def undo(starter: str, bug: Bug, line: int) -> str:
    """Reverse an injection. A deletion is re-inserted at `line` (the defect's 1-based line in the reference)."""
    if bug.new:
        assert starter.count(bug.new) == 1, f"{bug.task_id}: injected text is not unique in the starter"
        return starter.replace(bug.new, bug.old)
    lines = starter.splitlines(keepends=True)
    return "".join(lines[:line - 1]) + bug.old + "".join(lines[line - 1:])


def defect_line(reference: str, bug: Bug) -> int:
    return reference.count("\n", 0, reference.index(bug.old)) + 1


def build(existing: Path = TASKS_FILE) -> tuple[list[Task], dict[str, dict]]:
    """Return (tasks in file order, maintainer metadata per new task id)."""
    builds = [t for t in load_tasks(existing).values() if t.kind == "build"]
    expected = {f"{env}-build": ENV_IDS[env] for env in ENV_IDS}
    assert {t.id: t.env_id for t in builds} == expected, "build tasks differ from the expected eight"
    for t in builds:
        assert t.split == ("train" if t.id.split("-")[0] in TRAIN_ENVS else "test"), f"{t.id}: unexpected split"

    bugs = {b.task_id: b for b in BUGS}
    assert len(bugs) == len(BUGS), "duplicate bug task ids"
    tasks, meta = list(builds), {}
    for env, env_id in ENV_IDS.items():
        ref_name = REFERENCE[env]
        reference = (REFERENCES / ref_name).read_text()
        for task_id, split in repair_ids(env):
            bug = bugs.pop(task_id)
            starter = inject(reference, bug)
            line = defect_line(reference, bug)
            notes = (f"[maintainer-only] repair; bug type: {bug.bug_type} ({bug.effect}). Injected: {bug.words} "
                     f"Location: reference line {line}. Reference: tasks/references/{ref_name} (the fix; undo the "
                     f"replacement in scripts/make_tasks.py BUGS to recover it byte for byte).")
            tasks.append(Task(task_id, env_id, "repair", split, starter=starter, notes=notes))
            meta[task_id] = {"kind": "repair", "env": env, "reference": ref_name, "bug_type": bug.bug_type,
                             "effect": bug.effect, "reference_line": line, "old": bug.old, "new": bug.new}
        weak_name, weakness = WEAK[env]
        task_id = f"{env}-improve"
        notes = (f"[maintainer-only] improve; weakness: {weakness}. Starter: tasks/references/{weak_name}. "
                 f"A learner that solves it: tasks/references/{ref_name}.")
        tasks.append(Task(task_id, env_id, "improve", improve_split(env),
                          starter=(REFERENCES / weak_name).read_text(), notes=notes))
        meta[task_id] = {"kind": "improve", "env": env, "reference": ref_name, "starter_file": weak_name,
                         "weakness": weakness}
    assert not bugs, f"bugs for unknown task ids: {sorted(bugs)}"
    for task in tasks:
        task.validate()
    return tasks, meta


def render(tasks: list[Task]) -> str:
    return "".join(json.dumps(asdict(t)) + "\n" for t in tasks)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with tasks.jsonl instead of writing it")
    args = parser.parse_args(argv)
    tasks, _ = build()
    text = render(tasks)
    if args.check:
        same = TASKS_FILE.read_text() == text
        print("tasks.jsonl is up to date" if same else "tasks.jsonl differs from a fresh build")
        return 0 if same else 1
    TASKS_FILE.write_text(text)
    load_tasks(TASKS_FILE)
    kinds = {k: sum(t.kind == k for t in tasks) for k in ("build", "repair", "improve")}
    splits = {s: sum(t.split == s for t in tasks) for s in ("train", "test")}
    print(f"wrote {len(tasks)} tasks to {TASKS_FILE.relative_to(ROOT)}: {kinds}, {splits}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
