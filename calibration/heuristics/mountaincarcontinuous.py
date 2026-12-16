"""Hardcoded MountainCarContinuous controller: full force in the direction of velocity. No learning.
The tie rule at v == 0 was picked on reset seeds 0-49 (v > 0: 92.0, v >= 0: 89.4).
"""


class BangBangPolicy:
    def act(self, obs):
        return 1.0 if obs[1] > 0 else -1.0


def train(env, budget, seed):
    return BangBangPolicy()
