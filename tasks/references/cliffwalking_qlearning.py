"""Tabular Q-learning (Sutton & Barto 6.5) for CliffWalking with epsilon-greedy exploration.
Returns the greedy policy."""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, alpha=0.5, gamma=1.0, epsilon=0.1):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((env.observation_space.n, n_actions))
    s, _ = env.reset(seed=seed)
    for _ in range(budget):
        a = int(rng.integers(n_actions)) if rng.random() < epsilon else int(np.argmax(q[s]))
        s2, r, terminated, truncated, _ = env.step(a)
        target = r if terminated else r + gamma * np.max(q[s2])
        q[s, a] += alpha * (target - q[s, a])
        if terminated or truncated:
            s2, _ = env.reset()
        s = s2
    return GreedyPolicy(q)
