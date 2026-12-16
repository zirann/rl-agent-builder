"""On-policy first-visit Monte Carlo control with epsilon-soft policies (Sutton & Barto 5.4).

Q is the running average of first-visit returns (gamma 0.99). Epsilon decays linearly from 1.0 to 0.05 over
the first half of the budget, greedy policy returned. An episode cut by the time limit is treated as ending
there (plain MC has no bootstrap).
"""
import numpy as np


class GreedyPolicy:
    def __init__(self, q):
        self.q = q

    def act(self, obs):
        return int(np.argmax(self.q[int(obs)]))


def train(env, budget, seed, gamma=0.99, eps_start=1.0, eps_end=0.05):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    q = np.zeros((env.observation_space.n, n_actions))
    counts = np.zeros_like(q)
    steps, first = 0, True
    while steps < budget:
        s, _ = env.reset(seed=seed if first else None)
        first = False
        episode, done = [], False
        while not done and steps < budget:
            eps = max(eps_end, eps_start - (eps_start - eps_end) * steps / (0.5 * budget))
            a = int(rng.integers(n_actions)) if rng.random() < eps else int(np.argmax(q[s]))
            s2, r, terminated, truncated, _ = env.step(a)
            steps += 1
            episode.append((int(s), a, r))
            s, done = s2, terminated or truncated
        first_visit = {}
        for t, (s_t, a_t, _) in enumerate(episode):
            first_visit.setdefault((s_t, a_t), t)
        g = 0.0
        for t in reversed(range(len(episode))):
            s_t, a_t, r_t = episode[t]
            g = r_t + gamma * g
            if first_visit[(s_t, a_t)] == t:
                counts[s_t, a_t] += 1
                q[s_t, a_t] += (g - q[s_t, a_t]) / counts[s_t, a_t]
    return GreedyPolicy(q)
