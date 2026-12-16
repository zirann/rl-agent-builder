"""Task instances (the dataset format) and the trusted verifier.

A task is declarative: an environment, a kind (build / repair / improve), an optional starter
agent.py and a split. There is no per-task verification code; every task is scored by `verify`,
parameterized by its environment's anchors. Seeds are derived from the task id and a salt that is
never shown to the model.
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import secrets
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

from .envs import ENVS, EnvSpec
from .evaluation import interval
from .sandbox import Run

KINDS = ("build", "repair", "improve")
SPLITS = ("train", "test", "adhoc")  # adhoc: a user-chosen environment, never in the dataset
DEFAULT_TASKS = Path(__file__).resolve().parent.parent / "tasks" / "tasks.jsonl"
DEFAULT_SALT = "rlab-public-salt-v1"  # the formal runs' salt; opt in with RLAB_PUBLIC_SALT=1 to reproduce them


def _process_salt() -> tuple[str, str]:
    """Fail closed: hidden episodes stay hidden unless a salt is chosen on purpose (review 2, M5).

    RLAB_SEED_SALT sets a private salt of at least 32 random characters (independent review of candidate 5: the
    fingerprint of "resume-check" was recovered from a 7-word dictionary). RLAB_PUBLIC_SALT=1 selects the public one
    used by the formal runs (anyone who knows this repository can then derive the run identity and the hidden
    episodes). Otherwise each process draws a random salt, so results are not reproducible across processes but
    nothing is derivable."""
    if os.environ.get("RLAB_SEED_SALT"):
        salt = os.environ["RLAB_SEED_SALT"]
        if len(salt) < 32:  # its fingerprint is public: a short or chosen word can be found by trying candidates
            raise ValueError("RLAB_SEED_SALT must be at least 32 random characters, e.g. the output of python -c "
                             "'import secrets; print(secrets.token_hex(16))'. The suite fingerprint on /health and "
                             "in batch.json would let anyone test guesses of a shorter salt and derive the hidden "
                             "episodes.")
        return salt, "chosen"
    if os.environ.get("RLAB_PUBLIC_SALT") == "1":
        return DEFAULT_SALT, "public"
    return "random-" + secrets.token_hex(16), "random"


# Where the salt came from is recorded, not inferred from its text: a chosen salt that happens to start with
# "random-" must never be redrawn (review 4, I2).
PROCESS_SALT, SALT_SOURCE = _process_salt()


def random_salt() -> str:
    """A new random salt for a server whose drawn suite failed certification (rlab.evaluation.certify_suite). It is
    not written back to the process: each server keeps the salt it certified, so a second server built in the same
    process cannot change the seeds of the first (Codex, second public review)."""
    return "random-" + secrets.token_hex(16)


def suite_identity(salt: str | None = None, source: str | None = None) -> dict:
    """Non-secret identity of a seed suite: whether it is public, private or random, and a fingerprint that tells
    two suites apart. The fingerprint does not reveal a random salt of 32 or more characters; a guessable one could be
    found by hashing candidates, which is why RLAB_SEED_SALT must be long and random."""
    salt = salt if salt is not None else PROCESS_SALT
    if source is None:
        source = SALT_SOURCE if salt == PROCESS_SALT else "public" if salt == DEFAULT_SALT else "chosen"
    mode = {"chosen": "private"}.get(source, source)
    return {"mode": mode, "fingerprint": hashlib.sha256(f"rlab-suite|{salt}".encode()).hexdigest()[:16]}


def tasks_digest(tasks: dict) -> str:
    """Fingerprint of the task set as the server sees it (ids, environments, starters, hints)."""
    canonical = json.dumps([asdict(t) for t in sorted(tasks.values(), key=lambda t: t.id)], sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def validate_task_id(task_id: str) -> None:
    """A job is one directory whose basename must round-trip through batch_jobs."""
    if not isinstance(task_id, str) or not task_id or any(c in task_id for c in "/\\\n\r\0"):
        raise ValueError("task id must be a nonempty single path component")


@dataclass(frozen=True)
class Task:
    id: str
    env_id: str
    kind: str
    split: str
    starter: str | None = None   # initial agent.py for repair and improve
    hint: str = ""               # extra instruction shown to the model
    notes: str = ""              # maintainer-only: the injected defect or weakness and its provenance

    @property
    def env(self) -> EnvSpec:
        return ENVS[self.env_id]

    def dispatch(self) -> dict:
        """Fixed evaluation requirements. Scoring thresholds may change during a regrade."""
        return {"budget": self.env.budget, "episodes": self.env.eval_episodes,
                "scoring": {"solved": self.env.solved, "floor": self.env.floor},
                "environment": self.env.sandbox_config(), "task": tasks_digest({self.id: self}),
                "train_seconds": self.env.train_seconds, "eval_seconds": self.env.eval_seconds,
                "starter": hashlib.sha256(self.starter.encode()).hexdigest() if self.starter else None}

    def validate(self) -> None:
        validate_task_id(self.id)
        if self.env_id not in ENVS:
            raise ValueError(f"{self.id}: unknown environment {self.env_id}")
        if self.kind not in KINDS or self.split not in SPLITS:
            raise ValueError(f"{self.id}: bad kind or split")
        if (self.kind == "build") != (self.starter is None):
            raise ValueError(f"{self.id}: build tasks start empty; repair and improve tasks need a starter")


def load_tasks(path: Path | str = DEFAULT_TASKS) -> dict[str, Task]:
    tasks = {}
    for line in Path(path).read_text().splitlines():
        if line.strip():
            task = Task(**json.loads(line))
            task.validate()
            if task.id in tasks:
                raise ValueError(f"duplicate task id {task.id}")
            tasks[task.id] = task
    return tasks


def save_tasks(tasks: list[Task], path: Path | str = DEFAULT_TASKS) -> None:
    Path(path).write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))


def derive_seeds(task_id: str, purpose: str, n: int, salt: str | None = None,
                 episode: int | None = None) -> tuple[int, ...]:
    """`episode` (the seed a client passes to reset) gives each episode its own seeds, e.g. for RL training, so
    hidden episodes are not the same in every episode of a task. None keeps them fixed per task and salt, which
    paired comparisons between models need."""
    salt = salt if salt is not None else PROCESS_SALT
    scope = f"{salt}|{task_id}|{purpose}" if episode is None else f"{salt}|{task_id}|ep{int(episode)}|{purpose}"
    return tuple(int.from_bytes(hashlib.sha256(f"{scope}|{i}".encode()).digest()[:8], "big") >> 1 for i in range(n))


def evaluation_runs(task: Task, purpose: str, budget: int | None = None, salt: str | None = None,
                    episode: int | None = None) -> list[Run]:
    """The two runs behind every score: standard action labels and the hidden relabeling.

    purpose "final" uses hidden evaluation episodes; "trial-N" uses development episodes and a
    training seed that changes with N, so repeated experiments show seed-to-seed variation.
    Development episodes are as many as hidden ones: with 10, taxi-improve's fixed set averaged 6.30 under the
    optimal policy against a threshold of 7.0, so no experiment could ever report "Solved: yes" (candidate 4).
    Both labelings train with the same seed (candidate 5): with two seeds, a program could guess its labeling from
    the seed (parity, or a seed remembered from an earlier episode) and pass both runs without learning (review 3,
    S1). With one seed, any function of the seed makes the same guess in both runs, so it is wrong in one of them.
    """
    spec = task.env
    final = purpose == "final"
    episodes = spec.eval_episodes
    eval_seeds = derive_seeds(task.id, "final-eval" if final else "dev-eval", episodes, salt, episode)
    train_seed = derive_seeds(task.id, f"{purpose}-train", 1, salt, episode)[0] % 2**31
    return [Run(name, relabel, budget or spec.budget, train_seed, eval_seeds, spec.train_seconds, spec.eval_seconds)
            for name, relabel in (("standard", False), ("relabeled", True))]


# A run that ends in one of these scores 0: the submitted program caused it (crash, invalid action, timeout, memory,
# exiting, never stepping, breaking the protocol). Anything else from the sandbox is not a scorable result.
PROGRAM_FAILURES = ("code_error", "invalid_action", "timeout", "memory_limit", "learner_exit", "no_training",
                    "protocol_error")


class ResultMismatch(ValueError):
    """The trusted side returned results that do not match the runs it was given: never scored (review 3, I1)."""


def finite_return(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:  # JSON integers can exceed the range of a float.
        return False


def run_facts(result: dict) -> dict:
    """Observed quantities independent of the task's thresholds and normalization."""
    name, status = result["name"], result["status"]
    budget = result.get("budget")
    if type(budget) is not int or budget < 1:
        raise ResultMismatch(f"run {name}: invalid budget")
    steps = (result.get("train") or {}).get("steps")
    if status == "ok":
        evaluation = result.get("eval") or {}
        returns = evaluation.get("returns")
        if (not isinstance(returns, list) or not returns or type(evaluation.get("episodes")) is not int
                or evaluation["episodes"] != len(returns) or not all(map(finite_return, returns))):
            raise ResultMismatch(f"run {name}: expected one finite return per evaluation episode")
        if type(steps) is not int or not 1 <= steps <= budget:
            raise ResultMismatch(f"run {name}: training steps {steps!r} outside [1, {budget}]")
        mean, half = interval(returns)
        if not finite_return(mean):
            raise ResultMismatch(f"run {name}: nonfinite mean")
    elif status in PROGRAM_FAILURES:
        mean = half = None
    else:
        raise ResultMismatch(f"run {name}: status {status!r} is not a scorable outcome")
    return {"name": name, "status": status, "mean_return": mean,
            "interval": None if half is None or math.isinf(half) else round(half, 4),
            "train_steps": steps, "error": result.get("error")}


def verify(spec: EnvSpec, results: list[dict], expected: list[Run]) -> dict:
    """Score = the lower of the two runs' normalized mean returns; solved = both reach the threshold.

    Each dispatched run must come back exactly once, by name, with the labeling and budget it was dispatched with.
    A run with status "ok" must carry one finite return
    per dispatched evaluation episode and between 1 and `budget` training steps, as counted by the trusted
    process. Missing, duplicated, incomplete or unknown results raise ResultMismatch instead of being scored.
    A program failure scores 0.
    """
    by_name: dict = {}
    for result in results:
        name = result.get("name")
        if name in by_name:
            raise ResultMismatch(f"run {name!r} returned twice")
        by_name[name] = result
    names = [run.name for run in expected]
    if len(set(names)) != len(names) or set(by_name) != set(names):
        raise ResultMismatch(f"expected results for {names}, got {sorted(map(str, by_name))}")
    scored = []
    for run in expected:
        result = by_name[run.name]
        if result.get("relabel") is not run.relabel or result.get("budget") != run.budget:  # review 4, S1
            raise ResultMismatch(f"run {run.name}: labeling or budget differs from what was dispatched")
        fact = run_facts(result)
        if fact["status"] == "ok" and result["eval"]["episodes"] != len(run.eval_seeds):
            raise ResultMismatch(f"run {run.name}: expected {len(run.eval_seeds)} finite returns")
        mean = fact["mean_return"]
        scored.append({**fact, "score": spec.normalize(mean) if mean is not None else 0.0})
    solved = all(r["mean_return"] is not None and r["mean_return"] >= spec.solved for r in scored)
    return {"reward": min(r["score"] for r in scored), "solved": solved, "close_call": close_call(scored, spec.solved, solved),
            "runs": scored}


def close_call(scored: list[dict], threshold: float, solved: bool) -> bool:
    """Whether more evaluation episodes could plausibly flip the verdict: a solved verdict with a run whose interval
    reaches below the threshold, or an unsolved one whose every failing run is an ok run whose interval reaches the
    threshold. Program failures are never close. Recorded beside the verdict; the verdict itself is unchanged."""
    def half(r):
        return math.inf if r["interval"] is None else r["interval"]
    if solved:
        return any(r["mean_return"] - half(r) < threshold for r in scored)
    failing = [r for r in scored if r["mean_return"] is None or r["mean_return"] < threshold]
    return bool(failing) and all(r["mean_return"] is not None and r["mean_return"] + half(r) >= threshold for r in failing)
