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

@lru_cache(maxsize=None)
def optimal_policy(env_id: str, kwargs_items: tuple = (), max_episode_steps: int | None = None):
    """Exact optimal policy under the episode time limit, by backward induction over the steps that remain.

    Returns (policy, value) where policy[t][s] is the best action with t steps left (t = 1..T). Using the time limit
    matters: FrozenLake's stationary policies that are optimal without it split into 0.740 and 0.546 under its
    100-step limit (REPORT.md 1.2). Returns None for environments without a tabular model.
    """
    import gymnasium as gym
    import numpy as np
    env = gym.make(env_id, max_episode_steps=max_episode_steps, **dict(kwargs_items))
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
