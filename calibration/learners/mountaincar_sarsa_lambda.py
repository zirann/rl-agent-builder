"""Sarsa(lambda) with tile coding and replacing traces (Sutton & Barto 12.7; Example 10.1 setup).

8 tilings of 8x8 tiles over (position, velocity), asymmetric offsets, alpha 0.5/8, lambda 0.9,
gamma 1, epsilon 0: exploration comes from the optimistic initial Q = 0 (every reward is -1).
Truncation at the time limit bootstraps from Q(s', a').
"""
import numpy as np

N_TILINGS, N_TILES = 8, 8
LOW, HIGH = np.array([-1.2, -0.07]), np.array([0.6, 0.07])
OFFSETS = (np.arange(N_TILINGS)[:, None] * np.array([1, 3]) / N_TILINGS) % 1.0
STRIDES = np.array([1, N_TILES + 1])
BASE = np.arange(N_TILINGS) * (N_TILES + 1) ** 2
N_FEATURES = N_TILINGS * (N_TILES + 1) ** 2


def tiles(obs):
    x = np.clip((np.asarray(obs, dtype=float) - LOW) / (HIGH - LOW), 0.0, 1.0) * N_TILES
    return BASE + np.floor(x + OFFSETS).astype(int) @ STRIDES


class GreedyPolicy:
    def __init__(self, w):
        self.w = w

    def act(self, obs):
        return int(np.argmax(self.w[:, tiles(obs)].sum(axis=1)))


def train(env, budget, seed, alpha=0.5 / N_TILINGS, lam=0.9, gamma=1.0, epsilon=0.0):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    w = np.zeros((n_actions, N_FEATURES))

    def choose(f):
        if rng.random() < epsilon:
            return int(rng.integers(n_actions))
        return int(np.argmax(w[:, f].sum(axis=1)))

    steps = 0
    obs, _ = env.reset(seed=seed)
    while steps < budget:
        z = np.zeros_like(w)
        f = tiles(obs)
        a = choose(f)
        while steps < budget:
            obs, r, terminated, truncated, _ = env.step(a)
            steps += 1
            delta = r - w[a, f].sum()
            z[a, f] = 1.0
            if terminated:
                w += alpha * delta * z
                break
            f2 = tiles(obs)
            a2 = choose(f2)
            delta += gamma * w[a2, f2].sum()
            w += alpha * delta * z
            z *= gamma * lam
            if truncated:
                break
            f, a = f2, a2
        obs, _ = env.reset()
    return GreedyPolicy(w)
