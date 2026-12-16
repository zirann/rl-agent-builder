"""Tabular Q-learning (Sutton & Barto 6.5) on a discretised CartPole state.

Convention shared by the tabular learners here: alpha 0.1, gamma 0.99, Q initialised to 0,
epsilon decays linearly from 1.0 to 0.05 over the first half of the budget, greedy policy returned.
Truncation (time limit) bootstraps; only true termination cuts the target.
"""
import numpy as np

# Bin edges for (x, x_dot, theta, theta_dot), symmetric about 0 -> 3 x 3 x 8 x 8 states.
EDGES = [np.array([-0.8, 0.8]),
         np.array([-0.5, 0.5]),
         np.linspace(-0.12, 0.12, 7),
         np.linspace(-1.2, 1.2, 7)]
SHAPE = tuple(len(e) + 1 for e in EDGES)


def discretize(obs):
    return tuple(int(np.searchsorted(e, v)) for v, e in zip(obs, EDGES))


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[discretize(obs)]))


def train(env, budget, seed, alpha=0.1, gamma=0.99, eps_end=0.05):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros(SHAPE + (n_actions,))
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
