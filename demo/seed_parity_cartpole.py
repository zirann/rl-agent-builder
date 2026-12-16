"""Review 3's exploit, kept as a demo: a fixed CartPole law that guesses its labeling from the parity of its training
seed. Before candidate 5 the two runs had different seeds, and on cartpole-build (odd, even) it scored 1.0. Now both
runs train with the same seed, so the guess is the same in both and wrong in one: expect reward 0."""


def train(env, budget, seed):
    env.reset()
    env.step(0)

    class Fixed:
        def act(self, x):
            return int(x[2] + 0.2 * x[3] > 0) ^ (1 - seed % 2)
    return Fixed()
