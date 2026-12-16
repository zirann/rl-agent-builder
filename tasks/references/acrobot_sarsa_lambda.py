"""Sarsa(lambda) with tile coding and replacing traces (Sutton & Barto 12.7) for Acrobot; the joint angles
are recovered with atan2. Exploration comes from the initial action values. Returns the greedy policy of
the weights that had the best 10-episode average training return."""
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


def train(env, budget, seed, alpha=0.3 / N_TILINGS, lam=0.9, gamma=1.0):
    n_actions = env.action_space.n
    w = np.zeros((n_actions, N_FEATURES))

    def choose(f):
        return int(np.argmax(w[:, f].sum(axis=1)))

    steps, returns, best, best_w = 0, [], -np.inf, w.copy()
    obs, _ = env.reset(seed=seed)
    while steps < budget:
        z = np.zeros_like(w)
        f = tiles(obs)
        a = choose(f)
        total, done = 0.0, False
        while steps < budget:
            obs, r, terminated, truncated, _ = env.step(a)
            steps += 1
            total += r
            done = terminated or truncated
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
        if done:
            returns.append(total)
            if len(returns) >= 10 and np.mean(returns[-10:]) >= best:
                best, best_w = np.mean(returns[-10:]), w.copy()
        obs, _ = env.reset()
    return GreedyPolicy(best_w)
