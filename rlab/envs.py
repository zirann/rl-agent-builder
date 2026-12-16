"""Supported Gymnasium environments: limits, score anchors and the description shown to the model.

Adding an environment is one entry here plus its two anchors:
- floor: mean return of the best state-ignoring policy (uniform random or a constant action),
  measured by scripts/anchors.py over 200 episodes and re-checked by tests/test_envs.py.
- solved: Gymnasium's reward_threshold where it is attainable, otherwise our calibrated value
  (generate calibration/SUMMARY.md with calibration/run.py); `solved_source` records which.
A run's normalized score is clip((mean_return - floor) / (solved - floor), 0, 1).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

ACTION_NOTE = ("Which action index produces which effect is NOT guaranteed: the evaluation also runs your "
               "training code with the action labels permuted, so learn the mapping from interaction.")
BOX_NOTE = ("The sign convention of the action is NOT guaranteed: the evaluation also runs your training "
            "code with the action mirrored, so learn the mapping from interaction.")


@dataclass(frozen=True)
class EnvSpec:
    id: str
    max_episode_steps: int
    budget: int              # training env.step calls per run
    train_seconds: int       # wall clock per training run, one CPU core
    eval_episodes: int
    eval_seconds: int
    floor: float
    solved: float
    solved_source: str
    description: str
    kwargs: dict = field(default_factory=dict)

    def sandbox_config(self) -> dict:
        return {"id": self.id, "max_episode_steps": self.max_episode_steps, "kwargs": self.kwargs}

    def normalize(self, mean_return: float) -> float:
        return min(1.0, max(0.0, (mean_return - self.floor) / (self.solved - self.floor)))


ENVS = {spec.id: spec for spec in [
    EnvSpec(
        "CartPole-v1", 500, 100_000, 60, 20, 30, floor=22.69, solved=475.0, solved_source="gymnasium",
        description=(
            "A pole is hinged to a cart on a frictionless track; keep it upright.\n"
            "Observation: float32 array [cart position, cart velocity, pole angle (rad), pole angular velocity].\n"
            f"Actions: Discrete(2), push the cart left or right. {ACTION_NOTE}\n"
            "Reward: +1 per step. The episode terminates when the pole leans more than 12 degrees or the cart "
            "leaves [-2.4, 2.4]; it is truncated at 500 steps.")),
    EnvSpec(
        "MountainCar-v0", 200, 50_000, 60, 20, 30, floor=-200.0, solved=-110.0, solved_source="gymnasium",
        description=(
            "An underpowered car in a valley must build momentum to reach the flag on the right hill.\n"
            "Observation: float32 array [position in [-1.2, 0.6], velocity in [-0.07, 0.07]].\n"
            f"Actions: Discrete(3), accelerate left, do not accelerate, accelerate right. {ACTION_NOTE}\n"
            "Reward: -1 per step. The episode terminates when position >= 0.5; it is truncated at 200 steps.")),
    EnvSpec(
        "Acrobot-v1", 500, 50_000, 90, 20, 60, floor=-497.37, solved=-100.0, solved_source="gymnasium",
        description=(
            "A two-link pendulum hangs down; only the joint between the links is actuated. Swing the free end "
            "above the target height.\n"
            "Observation: float32 array [cos t1, sin t1, cos t2, sin t2, angular velocity 1, angular velocity 2].\n"
            f"Actions: Discrete(3), torque -1, 0 or +1 on the joint. {ACTION_NOTE}\n"
            "Reward: -1 per step until the goal is reached (then 0, terminating); truncated at 500 steps.")),
    EnvSpec(
        "FrozenLake-v1", 100, 50_000, 30, 200, 30, floor=0.035, solved=0.6,
        solved_source="calibration: gymnasium's 0.7 is at the optimum (optimal policy clears it in 68% of 20-episode blocks)",
        description=(
            "Cross a slippery 4x4 frozen lake from the top-left start to the goal without falling into holes:\n"
            "SFFF / FHFH / FFFH / HFFG (S start, F frozen, H hole, G goal).\n"
            "Observation: int state in [0, 15] equal to row * 4 + column.\n"
            f"Actions: Discrete(4), move left, down, right or up. {ACTION_NOTE} The ice is slippery: the agent "
            "moves in the intended direction with probability 1/3 and in each perpendicular direction with 1/3.\n"
            "Reward: 1 on reaching the goal, else 0. The episode ends in a hole or at the goal; truncated at 100 steps.")),
    EnvSpec(
        "Taxi-v3", 200, 50_000, 30, 100, 30, floor=-200.0, solved=7.0,
        solved_source="calibration: gymnasium's 8 exceeds the optimal mean (7.98 over 1,000 starts)",
        description=(
            "A taxi on a 5x5 grid must pick up a passenger at one of four marked locations and drop them at "
            "another.\n"
            "Observation: int state in [0, 499] encoding taxi row, taxi column, passenger location (4 = in taxi) "
            "and destination as ((row * 5 + col) * 5 + passenger) * 4 + destination.\n"
            f"Actions: Discrete(6), move south, north, east, west, pick up, drop off. {ACTION_NOTE}\n"
            "Reward: -1 per step, +20 for a correct drop-off (ends the episode), -10 for an illegal pick-up or "
            "drop-off. Truncated at 200 steps.")),
    EnvSpec(
        "CliffWalking-v1", 200, 25_000, 30, 10, 30, floor=-200.0, solved=-17.0,
        solved_source="calibration: the safe path's return; gymnasium sets no threshold (optimal is -13)",
        description=(
            "Walk across a 4x12 grid from the bottom-left start to the bottom-right goal. The cells between them "
            "on the bottom row are a cliff.\n"
            "Observation: int state in [0, 47] equal to row * 12 + column.\n"
            f"Actions: Discrete(4), move up, right, down or left. {ACTION_NOTE}\n"
            "Reward: -1 per step; stepping into the cliff costs -100 and returns the agent to the start. The "
            "episode ends at the goal; it is truncated at 200 steps.")),
    EnvSpec(
        "Pendulum-v1", 200, 100_000, 90, 20, 60, floor=-1229.337, solved=-200.0,
        solved_source="calibration: Sarsa(lambda) with tile coding reaches about -185 at 100k steps; gymnasium sets no threshold",
        description=(
            "Swing a pendulum up from a random angle and keep it upright with limited torque.\n"
            "Observation: float32 array [cos theta, sin theta, angular velocity in [-8, 8]].\n"
            f"Actions: Box(-2, 2, shape (1,)), the torque. {BOX_NOTE}\n"
            "Reward: -(theta^2 + 0.1 * velocity^2 + 0.001 * torque^2) per step, theta normalized to [-pi, pi]. "
            "No termination; truncated at 200 steps.")),
    EnvSpec(
        "MountainCarContinuous-v0", 999, 50_000, 60, 20, 60, floor=0.0, solved=90.0, solved_source="gymnasium",
        description=(
            "An underpowered car in a valley must build momentum to reach the flag on the right hill.\n"
            "Observation: float32 array [position in [-1.2, 0.6], velocity in [-0.07, 0.07]].\n"
            f"Actions: Box(-1, 1, shape (1,)), the engine force. {BOX_NOTE}\n"
            "Reward: +100 on reaching position >= 0.45 (terminates) minus 0.1 * force^2 per step. Truncated at "
            "999 steps.")),
]}


# --- Floors and ad hoc environments -------------------------------------------------------------------------------

def _candidates(space):
    import gymnasium as gym
    import numpy as np
    yield "random", None
    if isinstance(space, gym.spaces.Discrete):
        for a in range(space.start, space.start + space.n):
            yield f"constant {a}", a
    else:
        for name, value in [("low", space.low), ("zero", np.zeros_like(space.low)), ("high", space.high)]:
            yield f"constant {name}", value


def measure_floor(gym_id: str, kwargs: dict, max_episode_steps: int, episodes: int = 200) -> dict:
    """Mean return of the best state-ignoring policy (uniform random or a constant action), seeds 0..episodes-1."""
    import gymnasium as gym
    env = gym.make(gym_id, max_episode_steps=max_episode_steps, **kwargs)
    scores = {}
    for name, action in _candidates(env.action_space):
        env.action_space.seed(0)
        total = 0.0
        for seed in range(episodes):
            env.reset(seed=seed)
            done = False
            while not done:
                _, r, term, trunc, _ = env.step(env.action_space.sample() if action is None else action)
                total += float(r)
                done = term or trunc
        scores[name] = round(total / episodes, 3)
    best = max(scores, key=scores.get)
    return {"best": best, "anchor": scores[best], "candidates": scores}


def auto_description(gym_id: str, kwargs: dict, max_episode_steps: int) -> str:
    """A model-facing description built from the spaces only, for environments without a hand-written one."""
    import gymnasium as gym
    env = gym.make(gym_id, max_episode_steps=max_episode_steps, **kwargs)
    obs, act = env.observation_space, env.action_space
    if isinstance(obs, gym.spaces.Discrete):
        observation = f"int state in [{obs.start}, {obs.start + obs.n - 1}]"
    elif isinstance(obs, gym.spaces.Box):
        observation = f"float32 array of shape {obs.shape} with bounds low={obs.low.tolist()} high={obs.high.tolist()}"
    else:
        raise ValueError(f"{gym_id}: only Discrete and Box observations are supported, got {obs}")
    if isinstance(act, gym.spaces.Discrete):
        action = f"Discrete({act.n}). {ACTION_NOTE}"
    elif isinstance(act, gym.spaces.Box) and act.shape == (1,):
        action = f"Box({act.low[0]}, {act.high[0]}, shape (1,)). {BOX_NOTE}"
    else:
        raise ValueError(f"{gym_id}: only Discrete and one-dimensional Box actions are supported, got {act}")
    options = f" with options {kwargs}" if kwargs else ""
    return (f"Gymnasium environment {gym_id}{options} (description generated from its spaces).\n"
            f"Observation: {observation}.\nActions: {action}\n"
            f"Episodes are truncated at {max_episode_steps} steps; reward is the environment's own.")


def adhoc_spec(gym_id: str, kwargs: dict | None = None, solved: float | None = None, budget: int = 50_000,
               max_episode_steps: int | None = None, train_seconds: int = 60, eval_episodes: int = 20,
               eval_seconds: int = 60) -> EnvSpec:
    """An EnvSpec for any installed Gymnasium environment with supported spaces: measured floor, given threshold."""
    limits = (budget, train_seconds, eval_episodes, eval_seconds)
    if max_episode_steps is not None:
        limits += (max_episode_steps,)
    if any(type(limit) is not int or limit < 1 for limit in limits):
        raise ValueError("training and evaluation limits must be positive integers")
    import gymnasium as gym
    kwargs = dict(kwargs or {})
    registered = gym.spec(gym_id)
    steps = max_episode_steps or registered.max_episode_steps or 200
    if solved is None:
        if registered.reward_threshold is None:
            raise ValueError(f"{gym_id} has no reward_threshold; pass the return that counts as solved")
        solved, source = float(registered.reward_threshold), "gymnasium"
    else:
        source = "user"
    if not math.isfinite(solved):
        raise ValueError("the success threshold must be finite")
    floor = measure_floor(gym_id, kwargs, steps)["anchor"]
    if not math.isfinite(floor) or solved <= floor:
        raise ValueError(f"solved ({solved}) must exceed the measured floor ({floor})")
    return EnvSpec(gym_id, steps, budget, train_seconds, eval_episodes, eval_seconds, floor=floor, solved=solved,
                   solved_source=source, description=auto_description(gym_id, kwargs, steps), kwargs=kwargs)


def register(key: str, spec: EnvSpec) -> None:
    if key in ENVS and ENVS[key] != spec:
        raise ValueError(f"environment key {key} is already registered differently")
    ENVS[key] = spec
