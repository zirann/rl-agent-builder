"""Model-based reinforcement learning for FrozenLake: estimate the transition probabilities and rewards
from visit counts gathered with random exploration, then plan with value iteration on that model."""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, gamma=0.99, sweeps=500):
    rng = np.random.default_rng(seed)
    n_states, n_actions = env.observation_space.n, env.action_space.n
    counts = np.zeros((n_states, n_actions, n_states))
    reward_sum = np.zeros((n_states, n_actions, n_states))
    terminal = np.zeros(n_states, dtype=bool)
    s, _ = env.reset(seed=seed)
    for _ in range(budget):
        a = int(rng.integers(n_actions))
        s2, r, terminated, truncated, _ = env.step(a)
        counts[s, a, s2] += 1
        reward_sum[s, a, s2] += r
        if terminated:
            terminal[s2] = True
        if terminated or truncated:
            s2, _ = env.reset()
        s = s2
    p = counts / np.maximum(counts.sum(axis=2, keepdims=True), 1)
    r = reward_sum / np.maximum(counts, 1)
    v = np.zeros(n_states)
    for _ in range(sweeps):
        q = (p * (r + gamma * np.where(terminal, 0.0, v))).sum(axis=2)
        v = q.max(axis=1)
    return GreedyPolicy(q)
