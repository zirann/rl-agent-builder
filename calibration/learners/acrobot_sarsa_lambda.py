"""Sarsa(lambda) with tile coding and replacing traces (Sutton & Barto 12.7; Acrobot, S&B 1st ed. 11.3).

Angles are recovered with atan2. 8 tilings of 6 tiles per dimension over
(theta1, theta2, theta1_dot, theta2_dot) on the observation bounds, alpha 0.2/8, lambda 0.9,
gamma 1, epsilon 0 with optimistic Q = 0 (every reward is -1). Truncation bootstraps.
"""
import numpy as np

N_TILINGS, N_TILES, DIM = 8, 6, 4
LOW = np.array([-np.pi, -np.pi, -4 * np.pi, -9 * np.pi])
HIGH = -LOW
OFFSETS = (np.arange(N_TILINGS)[:, None] * np.array([1, 3, 5, 7]) / N_TILINGS) % 1.0
STRIDES = (N_TILES + 1) ** np.arange(DIM)
BASE = np.arange(N_TILINGS) * (N_TILES + 1) ** DIM
N_FEATURES = N_TILINGS * (N_TILES + 1) ** DIM


def tiles(obs):
    o = np.asarray(obs, dtype=float)
    s = np.array([np.arctan2(o[1], o[0]), np.arctan2(o[3], o[2]), o[4], o[5]])
    x = np.clip((s - LOW) / (HIGH - LOW), 0.0, 1.0) * N_TILES
    return BASE + np.floor(x + OFFSETS).astype(int) @ STRIDES


class GreedyPolicy:
    def __init__(self, w):
        self.w = w

    def act(self, obs):
        return int(np.argmax(self.w[:, tiles(obs)].sum(axis=1)))


def train(env, budget, seed, alpha=0.2 / N_TILINGS, lam=0.9, gamma=1.0, epsilon=0.0):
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
