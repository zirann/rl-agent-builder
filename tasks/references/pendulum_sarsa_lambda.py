"""Sarsa(lambda) with tile coding and replacing traces (Sutton & Barto 12.7) for Pendulum, with the torque
discretised to {-2, -1, 0, 1, 2} and the angle recovered with atan2. Exploration comes from the initial
action values. Returns the greedy policy."""
import numpy as np

N_TILINGS, N_TILES = 8, 10
LOW, HIGH = np.array([-np.pi, -8.0]), np.array([np.pi, 8.0])
OFFSETS = (np.arange(N_TILINGS)[:, None] * np.array([1, 3]) / N_TILINGS) % 1.0
STRIDES = np.array([1, N_TILES + 1])
BASE = np.arange(N_TILINGS) * (N_TILES + 1) ** 2
N_FEATURES = N_TILINGS * (N_TILES + 1) ** 2
TORQUES = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])


def tiles(obs):
    o = np.asarray(obs, dtype=float)
    s = np.array([np.arctan2(o[1], o[0]), o[2]])
    x = np.clip((s - LOW) / (HIGH - LOW), 0.0, 1.0) * N_TILES
    return BASE + np.floor(x + OFFSETS).astype(int) @ STRIDES


class GreedyPolicy:
    def __init__(self, w):
        self.w = w

    def act(self, obs):
        return float(TORQUES[np.argmax(self.w[:, tiles(obs)].sum(axis=1))])


def train(env, budget, seed, alpha=0.2 / N_TILINGS, lam=0.9, gamma=0.99):
    n_actions = len(TORQUES)
    w = np.zeros((n_actions, N_FEATURES))

    def choose(f):
        return int(np.argmax(w[:, f].sum(axis=1)))

    steps = 0
    obs, _ = env.reset(seed=seed)
    while steps < budget:
        z = np.zeros_like(w)
        f = tiles(obs)
        a = choose(f)
        while steps < budget:
            obs, r, terminated, truncated, _ = env.step(TORQUES[a])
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
