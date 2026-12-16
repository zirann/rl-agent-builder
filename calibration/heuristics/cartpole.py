"""Hardcoded CartPole controller: push toward the pole's lean. No learning; train() takes no steps.

The 0.5 weight on angular velocity was picked on reset seeds 0-49 (500/500 there for weights 0.1-0.5).
"""


class LeanPolicy:
    def act(self, obs):
        _, _, theta, theta_dot = obs
        return 1 if theta + 0.5 * theta_dot > 0 else 0   # 1 = push right


def train(env, budget, seed):
    return LeanPolicy()
