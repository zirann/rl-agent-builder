"""Tabular Q-learning (Sutton & Barto 6.5) for Taxi.

Convention: alpha 0.1, gamma 0.99, Q = 0, epsilon 1.0 -> 0.05 linearly over the first half of the
budget, greedy policy returned. Truncation bootstraps; only termination cuts the target.

Sensitivity variant: identical to taxi_qlearning.py except alpha = 0.5 (the step size Sutton & Barto
use for deterministic gridworlds, e.g. Example 6.6), to separate the budget from the alpha = 0.1 choice."""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, alpha=0.5, gamma=0.99, eps_start=1.0, eps_end=0.05):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((env.observation_space.n, n_actions))

    def choose(s, step):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (0.5 * budget))
        return int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(q[s]))

    s, _ = env.reset(seed=seed)
    for step in range(budget):
        a = choose(s, step)
        s2, r, terminated, truncated, _ = env.step(a)
        target = r if terminated else r + gamma * np.max(q[s2])
        q[s, a] += alpha * (target - q[s, a])
        if terminated or truncated:
            s2, _ = env.reset()
        s = s2
    return GreedyPolicy(q)
