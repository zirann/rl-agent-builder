"""Tabular Sarsa for CliffWalking with the Sutton & Barto Example 6.6 settings:
epsilon 0.1 (constant), alpha 0.5, gamma 1, Q = 0. Greedy policy returned.
Truncation (harness TimeLimit of 200) bootstraps; only termination cuts the target.

Ablation variant: identical to the base learner except that ties between equal Q-values are broken
uniformly at random (in training and in the returned greedy policy) instead of by np.argmax (lowest index).
"""
import numpy as np


def argmax_random_tie(values, rng):
    return int(rng.choice(np.flatnonzero(values == values.max())))


class GreedyPolicy:
    def __init__(self, q, seed):
        self.q, self.rng = q, np.random.default_rng(seed + 1)

    def act(self, obs):
        return argmax_random_tie(self.q[int(obs)], self.rng)


def train(env, budget, seed, alpha=0.5, gamma=1.0, eps_start=0.1, eps_end=0.1):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((env.observation_space.n, n_actions))

    def choose(s, step):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (0.5 * budget))
        return int(rng.integers(n_actions)) if rng.random() < eps else argmax_random_tie(q[s], rng)

    s, _ = env.reset(seed=seed)
    a = choose(s, 0)
    for step in range(budget):
        s2, r, terminated, truncated, _ = env.step(a)
        a2 = choose(s2, step + 1)
        target = r if terminated else r + gamma * q[s2, a2]
        q[s, a] += alpha * (target - q[s, a])
        if terminated or truncated:
            s2, _ = env.reset()
            a2 = choose(s2, step + 1)
        s, a = s2, a2
    return GreedyPolicy(q, seed)
