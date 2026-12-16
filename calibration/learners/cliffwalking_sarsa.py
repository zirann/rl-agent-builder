"""Tabular Sarsa for CliffWalking with the Sutton & Barto Example 6.6 settings:
epsilon 0.1 (constant), alpha 0.5, gamma 1, Q = 0. Greedy policy returned.
Truncation (harness TimeLimit of 200) bootstraps; only termination cuts the target."""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, alpha=0.5, gamma=1.0, eps_start=0.1, eps_end=0.1):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((env.observation_space.n, n_actions))

    def choose(s, step):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (0.5 * budget))
        return int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(q[s]))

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
    return GreedyPolicy(q)
