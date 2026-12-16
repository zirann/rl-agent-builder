"""How much a verdict can be trusted: measurement noise of a mean, and reachability of evaluation episodes.

Two observations from an unpublished calibration report (REPORT.md) shape this module:
- A mean over n evaluation episodes is noisy. Near the threshold, one list of 20 episodes disagreed with the
  long-run verdict 7-25% of the time for the Pendulum, Acrobot and MountainCar reference learners. Every result
  therefore carries an approximate 95% interval, and a verdict whose interval contains the threshold is called a
  close call instead of being stated as certain.
- A fixed list of episodes can be unpassable even for the optimal policy (taxi-improve's 10 development episodes:
  6.30 against 7.0). For environments whose model is known (`env.unwrapped.P`), the optimal policy under the episode
  time limit is computed exactly. The environment checks the two lists of every episode when it starts (reset), for
  a client's episode seed as well as the default lists, and the CLI checks the whole default suite before serving.
"""
from __future__ import annotations

from .sandbox import QUEUE_SECONDS

import json
import math
from functools import lru_cache
from statistics import fmean, stdev

Z975 = 1.959963984540054


def t975(df: int) -> float:
    """Two-sided 95% Student t quantile (Cornish-Fisher; within 0.003 of exact for df >= 5, 0.0003 for df >= 10)."""
    if df < 1:
        return math.inf
    exact = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}
    if df in exact:
        return exact[df]
    z = Z975
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def interval(returns: list[float]) -> tuple[float, float]:
    """(mean, half-width of an approximate 95% interval over the evaluation episodes). It covers the noise of which
    episodes were drawn for this trained policy, not the variation between training seeds; coverage is below 95%
    for skewed returns (Acrobot and MountainCar: 84-88% at n = 20)."""
    mean = fmean(returns)
    if len(returns) < 2:
        return mean, math.inf
    return mean, t975(len(returns) - 1) * stdev(returns) / math.sqrt(len(returns))


# Reachability of evaluation episodes for environments with a known model ---------------------------------------

def optimal_policy(env_id: str, kwargs_items: tuple = (), max_episode_steps: int | None = None):
    """Exact optimal policy under the episode time limit, by backward induction over the steps that remain.

    Returns (policy, value) where policy[t][s] is the best action with t steps left (t = 1..T). Using the time limit
    matters: FrozenLake's stationary policies that are optimal without it split into 0.740 and 0.546 under its
    100-step limit (REPORT.md 1.2). Ties between equally good actions go to the lowest action number; another optimal
    policy can pass or fail a given list differently (review 4, I3), so this is a reference policy, not the only one.
    Returns None for environments without a tabular model.
    """
    # Keyword values can be lists (FrozenLake's `desc` map): the cache key is their canonical JSON (review 4).
    return _optimal_policy(env_id, json.dumps(dict(kwargs_items), sort_keys=True), max_episode_steps)


@lru_cache(maxsize=None)
def _optimal_policy(env_id: str, kwargs_json: str, max_episode_steps: int | None):
    import gymnasium as gym
    import numpy as np
    env = gym.make(env_id, max_episode_steps=max_episode_steps, **json.loads(kwargs_json))
    model = getattr(env.unwrapped, "P", None)
    if model is None or not isinstance(env.observation_space, gym.spaces.Discrete):
        return None
    n_s, n_a = env.observation_space.n, env.action_space.n
    horizon = max_episode_steps or env.spec.max_episode_steps or 1000
    reward, cont = np.zeros((n_s, n_a)), np.zeros((n_s, n_a, n_s))
    for s in range(n_s):
        for a in range(n_a):
            for p, s2, r, done in model[s][a]:
                reward[s, a] += p * r
                if not done:
                    cont[s, a, s2] += p
    value, policy = np.zeros(n_s), [None]
    for _ in range(horizon):
        q = reward + cont @ value
        policy.append(q.argmax(axis=1))
        value = q.max(axis=1)
    return policy, value


def optimal_mean(spec, seeds) -> float | None:
    """The exactly optimal policy's mean return on these evaluation episodes, played in the real environment."""
    import gymnasium as gym
    solved = optimal_policy(spec.id, tuple(sorted((spec.kwargs or {}).items())), spec.max_episode_steps)
    if solved is None:
        return None
    policy, _ = solved
    env = gym.make(spec.id, max_episode_steps=spec.max_episode_steps, **(spec.kwargs or {}))
    horizon = len(policy) - 1
    total = 0.0
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        left, done = horizon, False
        while not done:
            obs, r, terminated, truncated, _ = env.step(int(policy[left][obs]))
            total, left, done = total + float(r), left - 1, terminated or truncated
    return total / len(seeds)


def refusal_rate(task, lists: int = 1000, seed: int = 0) -> float | None:
    """How often the reference optimal policy misses the threshold on a random list of the task's size: the chance
    that a list is refused. Monte Carlo over `lists` lists (review 4, I3: an ad hoc Taxi threshold of 8 with 20
    episodes is refused about half the time, which the refusal should say). None without a known model."""
    import random
    rng = random.Random(seed)
    n = task.env.eval_episodes
    means = [optimal_mean(task.env, [rng.getrandbits(62) for _ in range(n)]) for _ in range(lists)]
    if means[0] is None:
        return None
    return sum(m < task.env.solved for m in means) / lists


def list_checks(task, salt: str | None = None, episode: int | None = None) -> list[dict]:
    """The exactly optimal policy's mean on the development and the hidden list of one episode of `task`, one row per
    list. Empty when the environment has no known model."""
    from .tasks import evaluation_runs
    rows = []
    for purpose, name in (("trial-1", "development"), ("final", "hidden")):
        seeds = evaluation_runs(task, purpose, salt=salt, episode=episode)[0].eval_seeds
        mean = optimal_mean(task.env, seeds)
        if mean is None:
            return []
        rows.append({"task": task.id, "list": name, "optimal_mean": round(mean, 4), "threshold": task.env.solved,
                     "episodes": len(seeds), "reachable": mean >= task.env.solved})
    return rows


def certify(tasks: dict, salt: str | None = None) -> dict:
    """Check that the optimal policy reaches the threshold on the default development and hidden list of every task
    with a known model, under `salt`. Lists are never filtered: a suite with an unreachable list is refused as a whole.
    That conditions the draw only on passing this check (refusal rate for Taxi at 100 episodes about 1e-3 per suite,
    REPORT.md 1.5), so the lists that are used stay close to an unbiased draw. Environments without a model are
    reported as not checkable."""
    checked, uncheckable = [], set()
    for task in sorted(tasks.values(), key=lambda t: t.id):
        rows = list_checks(task, salt)
        if not rows:
            uncheckable.add(task.env.id)
        checked += rows
    failures = [r for r in checked if not r["reachable"]]
    return {"ok": not failures, "checked": checked, "failures": failures, "not_checkable": sorted(uncheckable)}


class SuiteRefused(RuntimeError):
    """A seed suite with a list that not even the reference optimal policy passes, under a salt that may not be
    redrawn (public or chosen)."""


def certify_suite(tasks: dict, log=print) -> tuple[str, dict]:
    """The one certification entry point: every server built with rlab.server.build_app goes through it (review 4,
    I2). A random suite that fails is redrawn whole, at most three times; a public or chosen salt that fails is
    refused with the failing lists named. Each episode's own lists are checked again at reset. Returns the salt it
    certified and the report; the caller's server uses that salt for every episode, and the process salt is never
    replaced (Codex, second public review: a redraw for a second server changed the first server's seeds)."""
    from . import tasks as task_module
    salt = task_module.PROCESS_SALT
    for redraw in range(4):
        report = certify(tasks, salt)
        if report["ok"]:
            log(f"evaluation suite certified: {len(report['checked'])} episode lists reach the threshold under the "
                f"optimal policy" + (f"; not checkable (no model): {', '.join(report['not_checkable'])}"
                                     if report["not_checkable"] else "") + (f"; random salt redrawn {redraw}x" if redraw else ""))
            return salt, report
        if task_module.SALT_SOURCE != "random" or redraw == 3:
            break
        salt = task_module.random_salt()
    failed = "; ".join(f"{f['task']} {f['list']} episodes: optimal mean {f['optimal_mean']} < {f['threshold']}"
                       for f in report["failures"])
    raise SuiteRefused(f"evaluation suite refused, the reference optimal policy misses the threshold: {failed}. "
                       "Choose another RLAB_SEED_SALT.")


# Learning evidence ------------------------------------------------------------------------------------------------

BUDGET_DIVISOR = 100


def learning_check(sandbox, task, source: str, final_runs: list, queue_timeout=QUEUE_SECONDS) -> dict:
    """Retest on the same seeds with 1% of the budget, rounded down to at least one step.
    A one-step budget has no smaller positive alternative, so no experiment is run.

    The reward verifies the control result and the step count verifies that interaction happened; neither shows that
    the result came from what the program learned. A controller with a fixed law that probes the action meanings
    reaches full marks after one step (review 4, S1). If the program also solves with 1% of the budget, the solve did
    not need the full budget: "independent" (what a controller needing no learning shows, but not proof of it). If it
    runs cleanly but does not solve: "dependent", consistent with training having mattered (a random retrain can
    also fail). A crash or other program failure at the small budget proves nothing either way: "inconclusive".
    Limits: a sample-efficient learner can solve with 1% and reads as independent; a program can read its budget and
    behave differently. The verdict and reward never change; this is reported beside them.
    """
    from dataclasses import replace

    from .tasks import PROGRAM_FAILURES, verify
    full = final_runs[0].budget
    if full == 1:
        return {"budget": full, "outcome": "inconclusive", "reason": "A one-step budget cannot be reduced."}
    small = max(1, full // BUDGET_DIVISOR)
    runs = [replace(r, budget=small) for r in final_runs]
    try:
        job = sandbox.run(source, task.env.sandbox_config(), runs, queue_timeout=queue_timeout)
    except Exception as exc:  # e.g. a Docker timeout whose cleanup also times out: the solve stays scored (Codex)
        return {"budget": small, "outcome": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:300]}
    if job.infra_error:
        return {"budget": small, "outcome": "unavailable", "error": job.infra_error[:300]}
    try:
        verdict = verify(task.env, job.runs, runs)
    except Exception as exc:  # ResultMismatch, or a malformed result: still beside the verdict, never inside it
        return {"budget": small, "outcome": "unavailable", "error": f"{type(exc).__name__}: {exc}"[:300]}
    statuses = [r["status"] for r in verdict["runs"]]
    if verdict["solved"]:
        outcome = "independent"
    elif any(s in PROGRAM_FAILURES for s in statuses):
        outcome = "inconclusive"
    else:
        outcome = "dependent"
    return {"budget": small, "outcome": outcome, "reward": verdict["reward"], "solved": verdict["solved"],
            "runs": [{"name": r["name"], "status": r["status"], "mean_return": r["mean_return"]}
                     for r in verdict["runs"]]}
