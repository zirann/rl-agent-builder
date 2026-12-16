"""REINFORCE (Sutton & Barto 13.3) with a linear softmax policy over scaled state + bias.

Returns-to-go are normalised within each episode (a common variance-reduction baseline).
Plain gradient ascent, step size 0.01, gamma 0.99. The returned policy acts greedily.
"""
import numpy as np

SCALE = np.array([2.4, 3.0, 0.21, 3.0])


def features(obs):
    return np.append(np.asarray(obs, dtype=float) / SCALE, 1.0)


def softmax_rows(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class GreedyPolicy:
    def __init__(self, theta):
        self.theta = theta

    def act(self, obs):
        return int(np.argmax(self.theta @ features(obs)))


def train(env, budget, seed, lr=0.01, gamma=0.99):
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n
    theta = np.zeros((n_actions, 5))
    steps, first = 0, True
    while steps < budget:
        obs, _ = env.reset(seed=seed if first else None)
        first = False
        xs, actions, rewards, done = [], [], [], False
        while not done and steps < budget:
            x = features(obs)
            p = softmax_rows(theta @ x)
            a = int(rng.choice(n_actions, p=p))
            obs, r, terminated, truncated, _ = env.step(a)
            steps += 1
            xs.append(x)
            actions.append(a)
            rewards.append(r)
            done = terminated or truncated
        returns, g = np.zeros(len(rewards)), 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t] + gamma * g
            returns[t] = g
        adv = (returns - returns.mean()) / (returns.std() + 1e-8)
        X = np.array(xs)
        P = softmax_rows(X @ theta.T)                       # (T, n_actions)
        onehot = np.eye(n_actions)[actions]
        theta += lr * (onehot - P).T @ (adv[:, None] * X)   # sum_t adv_t * grad log pi(a_t|s_t)
    return GreedyPolicy(theta)
