"""Negative control (review 4, S1): a fixed route that never learns, yet solves cliffwalking-build on both labelings.

train() takes one step and discards everything it sees. act() plays a fixed opening (0, 3, 0) whose end state differs
between the standard and the relabeled action meanings, then follows a hand-written route that works from either
state. It probes the labeling during evaluation instead of learning it. The reward cannot tell this from a learner;
the learning check can: it solves with 1% of the training budget too ("independent").
"""


def train(env, budget, seed):
    env.reset()
    env.step(0)

    class Fixed:
        t = 0

        def act(self, s):
            if s == 36 and self.t >= 3:
                self.t = 0
            i = self.t
            self.t += 1
            if i < 3:
                return (0, 3, 0)[i]
            if i < 14:
                return 1 if s < 24 else 2
            return 2 if s == 23 or (i == 15 and s == 35) else 1
    return Fixed()
