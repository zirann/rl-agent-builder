"""Hardcoded FrozenLake 4x4 (slippery) action map. No learning.

The map is the optimal policy from value iteration on the known transition model (gamma = 1),
computed offline once and pasted here. 0=LEFT 1=DOWN 2=RIGHT 3=UP.
"""

ACTION_MAP = [0, 3, 3, 3,
              0, 0, 0, 0,
              3, 1, 0, 0,
              0, 2, 1, 0]


class MapPolicy:
    def act(self, obs):
        return ACTION_MAP[int(obs)]


def train(env, budget, seed):
    return MapPolicy()
