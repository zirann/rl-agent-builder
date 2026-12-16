"""Dyna-Q (Sutton & Barto 8.2) for Taxi: Q-learning on real transitions plus planning updates replayed
from a learned model of the transitions seen so far. Returns the greedy policy."""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, alpha=0.5, gamma=0.99, eps_start=1.0, eps_end=0.05, planning_steps=10):
    rng = np.random.default_rng(seed)
    n_states, n_actions = env.observation_space.n, env.action_space.n
    q = np.zeros((n_states, n_actions))
    model, seen = {}, []

    def update(s, a, r, s2, terminated):
        target = r if terminated else r + gamma * np.max(q[s2])
        q[s, a] += alpha * (target - q[s, a])

    s, _ = env.reset(seed=seed)
    for step in range(budget):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * step / (0.5 * budget))
        a = int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(q[s]))
        s2, r, terminated, truncated, _ = env.step(a)
        update(s, a, r, s2, terminated)
        if (s, a) not in model:
            seen.append((s, a))
        model[(s, a)] = (r, s2, terminated)
        for i in rng.integers(len(seen), size=planning_steps):
            update(*seen[i], *model[seen[i]])
        if terminated or truncated:
            s2, _ = env.reset()
        s = s2
    return GreedyPolicy(q)
