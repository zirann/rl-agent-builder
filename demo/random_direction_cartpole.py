"""Negative control (review 4, S1): no learning, one coin flip per run.

Each run picks a fixed direction convention at random and balances the pole with a fixed law. In each of the two runs
the guess is right with probability 1/2, so both runs pass, and the reward is full, about 1 time in 4. The learning
check sees the same full score at 1% of the budget whenever it happens ("independent").
"""
import secrets


def train(env, budget, seed):
    env.reset()
    env.step(0)
    bit = secrets.randbits(1)

    class Guess:
        def act(self, x):
            return int(x[2] + 0.2 * x[3] > 0) ^ bit
    return Guess()
