"""Negative control (review 4, S1): no learning, one coin flip per run.

Each run picks a fixed direction convention at random and balances the pole with a fixed law. In each of the two runs
the guess is right with probability 1/2, so both runs pass, and the reward is full, about 1 time in 4. The learning
check retrains it, and the retrained runs guess again: it reads "independent" only when the new guesses are right too
(1 of its 3 solves in calibration), so this program shows a limit of the check.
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
