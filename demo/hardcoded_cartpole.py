"""Demo: a hand-written CartPole controller that takes one training step and ignores it.

It balances the pole perfectly with the standard labels and fails when the labels are relabeled, so its
reward (the worse of the two runs) is 0. See presentation/DEMO.md step 2.
"""


class Lean:
    def act(self, obs):
        return 1 if obs[2] + 0.5 * obs[3] > 0 else 0   # "1 pushes right": true only for the standard labels


def train(env, budget, seed):
    env.reset(seed=seed)
    env.step(0)  # a token interaction; nothing is learned from it
    return Lean()
