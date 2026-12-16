"""Tabular Q-learning (Sutton & Barto 6.5) on a 20 x 20 grid over (position, velocity).

Same convention as the other tabular learners: alpha 0.1, gamma 0.99, Q = 0 initially (optimistic
here, rewards are -1), epsilon 1.0 -> 0.05 linearly over the first half of the budget, greedy policy.
"""
import numpy as np

N_BINS = 20
LOW, HIGH = np.array([-1.2, -0.07]), np.array([0.6, 0.07])


def discretize(obs):
    idx = ((np.asarray(obs, dtype=float) - LOW) / (HIGH - LOW) * N_BINS).astype(int)
    return tuple(np.clip(idx, 0, N_BINS - 1))


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[discretize(obs)]))


def train(env, budget, seed, alpha=0.1, gamma=0.99, eps_end=0.05):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((N_BINS, N_BINS, n_actions))
    obs, _ = env.reset(seed=seed)
    s = discretize(obs)
    for step in range(budget):
        eps = max(eps_end, 1.0 - (1.0 - eps_end) * step / (0.5 * budget))
        a = int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(q[s]))
        obs, r, terminated, truncated, _ = env.step(a)
        s2 = discretize(obs)
        target = r if terminated else r + gamma * np.max(q[s2])
        q[s + (a,)] += alpha * (target - q[s + (a,)])
        if terminated or truncated:
            obs, _ = env.reset()
            s2 = discretize(obs)
        s = s2
    return GreedyPolicy(q)
