"""Sarsa(lambda) with tile coding and replacing traces (Sutton & Barto 12.7) on MountainCarContinuous,
with the force discretised to {-1, 0, 1}. Returns the greedy policy."""
import numpy as np

N_TILINGS, N_TILES = 8, 8
LOW, HIGH = np.array([-1.2, -0.07]), np.array([0.6, 0.07])
OFFSETS = (np.arange(N_TILINGS)[:, None] * np.array([1, 3]) / N_TILINGS) % 1.0
STRIDES = np.array([1, N_TILES + 1])
BASE = np.arange(N_TILINGS) * (N_TILES + 1) ** 2
N_FEATURES = N_TILINGS * (N_TILES + 1) ** 2
FORCES = np.array([-1.0, 0.0, 1.0])


def tiles(obs):
    x = np.clip((np.asarray(obs, dtype=float) - LOW) / (HIGH - LOW), 0.0, 1.0) * N_TILES
    return BASE + np.floor(x + OFFSETS).astype(int) @ STRIDES


class GreedyPolicy:
    def __init__(self, w):
        self.w = w

    def act(self, obs):
        return float(FORCES[np.argmax(self.w[:, tiles(obs)].sum(axis=1))])


def train(env, budget, seed, alpha=0.5 / N_TILINGS, lam=0.9, gamma=0.99, q0=100.0):
    n_actions = len(FORCES)
    w = np.full((n_actions, N_FEATURES), q0 / N_TILINGS)

    def choose(f):
        return int(np.argmax(w[:, f].sum(axis=1)))

    steps = 0
    obs, _ = env.reset(seed=seed)
    while steps < budget:
        z = np.zeros_like(w)
        f = tiles(obs)
        a = choose(f)
        while steps < budget:
            obs, r, terminated, truncated, _ = env.step(FORCES[a])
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
