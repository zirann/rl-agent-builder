"""Use a submitted agent.py outside rlab: train it on plain Gymnasium, then play episodes with the trained policy.

    .venv/bin/python -B scripts/use_agent.py AGENT_PY ENV_ID [--env-kwargs JSON] [--budget N] [--seed S] [--episodes K]

The program gets the contract the task prompt promised: train(env, budget, seed) with a Gymnasium environment
whose env.step calls are counted (more than `budget` raise RuntimeError), Discrete observations as int and Box
actions reshaped to the action space. No sandbox and no relabeling: this is the path for code you have read and
decided to use. Model-written code is untrusted, which is why scoring runs it in the sandbox.
"""
import argparse
import json
import time

import gymnasium
import numpy as np


class Budgeted(gymnasium.Wrapper):
    def __init__(self, env, budget):
        super().__init__(env)
        self.left, self.max_episode_steps = budget, env.spec.max_episode_steps

    def step(self, action):
        if self.left <= 0:
            raise RuntimeError("training budget exhausted")
        self.left -= 1
        return self.env.step(coerce(self.action_space, action))


def coerce(space, action):
    if isinstance(space, gymnasium.spaces.Discrete):
        return int(action)
    return np.asarray(action, dtype=space.dtype).reshape(space.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("env_id")
    ap.add_argument("--env-kwargs", default="{}")
    ap.add_argument("--budget", type=int, help="training env.step calls; default: the task registry's budget for "
                    "ENV_ID (CartPole and Pendulum 100,000, CliffWalking 25,000), else 50,000")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    args = ap.parse_args()
    if args.budget is None:  # one budget definition: the registry the sandbox scored with (review 3, I9)
        from rlab.envs import ENVS
        args.budget = ENVS[args.env_id].budget if args.env_id in ENVS else 50_000
    kwargs = json.loads(args.env_kwargs)
    namespace = {"__name__": "agent", "__file__": "agent.py"}
    exec(compile(open(args.agent).read(), "agent.py", "exec"), namespace)

    env = Budgeted(gymnasium.make(args.env_id, **kwargs), args.budget)
    start = time.perf_counter()
    policy = namespace["train"](env, args.budget, args.seed)
    trained = time.perf_counter() - start

    play, returns = gymnasium.make(args.env_id, **kwargs), []
    for k in range(args.episodes):
        obs, _ = play.reset(seed=10_000 + k)
        done, total = False, 0.0
        while not done:
            obs, reward, terminated, truncated, _ = play.step(coerce(play.action_space, policy.act(obs)))
            total, done = total + float(reward), terminated or truncated
        returns.append(total)
    print(json.dumps({"env": args.env_id, "env_kwargs": kwargs, "budget": args.budget,
                      "train_steps": args.budget - env.left,
                      "train_seconds": round(trained, 2), "episodes": args.episodes,
                      "mean_return": round(float(np.mean(returns)), 3), "returns": returns}))


if __name__ == "__main__":
    main()
