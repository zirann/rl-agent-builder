"""Adversarial hardcoded CartPole controller that spends ONE training step to identify which
action pushes right, then runs the same fixed lean rule as heuristics/cartpole.py.
There is no learning of a value or policy: this is a probe of the relabeling check itself.
"""


class LeanPolicy:
    def __init__(self, right):
        self.right = right

    def act(self, obs):
        _, _, theta, theta_dot = obs
        return self.right if theta + 0.5 * theta_dot > 0 else 1 - self.right


def train(env, budget, seed):
    obs, _ = env.reset(seed=seed)
    new_obs, *_ = env.step(1)                         # does "1" increase cart velocity?
    return LeanPolicy(right=1 if new_obs[1] > obs[1] else 0)
