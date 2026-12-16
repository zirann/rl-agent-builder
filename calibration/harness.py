"""Calibration harness: budget-enforcing env, action relabeling, evaluation, one run.

Submission contract (learners/*.py, heuristics/*.py):
    def train(env, budget: int, seed: int) -> policy   # policy.act(obs) -> action
    env.step may be called at most `budget` times; only numpy + stdlib may be imported.
"""
import ast
import importlib.util
import signal
import sys
import time
import traceback

import gymnasium as gym
import numpy as np

EVAL_SEED_BASE = 10_000_000          # evaluation reset seeds are EVAL_SEED_BASE + i
N_EVAL_EPISODES = 20
TRAIN_TIMEOUT_S = 120.0              # wall-clock cap on one train() call
EVAL_TIMEOUT_S = 300.0               # guard against a policy that hangs in act()
EXTRA_TIME_LIMITS = {"CliffWalking-v1": 200}   # envs whose registered spec has no TimeLimit
ALLOWED_IMPORTS = {"numpy"} | set(sys.stdlib_module_names)


class BudgetExceeded(RuntimeError):
    """The (budget+1)-th env.step call. The step is not executed."""


class EnvStateError(RuntimeError):
    """step() before the first reset(), or after terminated/truncated without reset()."""


class TrainTimeout(BaseException):
    """BaseException so a learner's `except Exception` cannot swallow it."""


def make_env(env_id, relabeled=False):
    kwargs = {}
    if env_id in EXTRA_TIME_LIMITS:
        kwargs["max_episode_steps"] = EXTRA_TIME_LIMITS[env_id]
    env = gym.make(env_id, **kwargs)
    return RelabelAction(env) if relabeled else env


class RelabelAction(gym.ActionWrapper):
    """Discrete(n): agent action a is executed as n-1-a. Symmetric Box: a is executed as -a."""

    def __init__(self, env):
        super().__init__(env)
        space = env.action_space
        if isinstance(space, gym.spaces.Discrete):
            self._lo, self._n = int(space.start), int(space.n)
        elif isinstance(space, gym.spaces.Box):
            if not np.array_equal(space.low, -space.high):
                raise ValueError(f"Box relabeling needs symmetric bounds, got {space}")
            self._n = None
        else:
            raise TypeError(f"unsupported action space {space}")

    def action(self, action):
        if self._n is not None:
            return self._lo + (self._n - 1 - (int(action) - self._lo))
        return -np.asarray(action, dtype=self.env.action_space.dtype)


def to_env_action(space, action):
    """Normalise what policy.act returns: int for Discrete, float32 array of the space's shape for Box."""
    if isinstance(space, gym.spaces.Discrete):
        return int(action)
    return np.asarray(action, dtype=space.dtype).reshape(space.shape)


class BudgetEnv:
    """The only object a learner sees. Exposes reset/step/action_space/observation_space."""

    def __init__(self, env, budget, seed):
        self._env = env
        self.budget = int(budget)
        self.steps_used = 0
        self.resets = 0
        self.overrun_attempts = 0
        self._needs_reset = True
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        env.reset(seed=int(seed))          # seed the env RNG so unseeded learner resets are reproducible
        env.action_space.seed(int(seed))

    def reset(self, *, seed=None, options=None):
        if seed is not None and int(seed) >= EVAL_SEED_BASE:
            raise ValueError(f"reset seeds >= {EVAL_SEED_BASE} are reserved for evaluation")
        out = self._env.reset(seed=seed, options=options)
        self._needs_reset = False
        self.resets += 1
        return out

    def step(self, action):
        if self._needs_reset:
            raise EnvStateError("step() called before reset() or after the episode ended")
        if self.steps_used >= self.budget:
            self.overrun_attempts += 1
            raise BudgetExceeded(f"step budget of {self.budget} exhausted")
        self.steps_used += 1
        obs, reward, terminated, truncated, info = self._env.step(to_env_action(self.action_space, action))
        if terminated or truncated:
            self._needs_reset = True
        return obs, reward, terminated, truncated, info


def evaluate(policy, env_id, relabeled, n_episodes=N_EVAL_EPISODES, seed_base=EVAL_SEED_BASE):
    env = make_env(env_id, relabeled)
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed_base + i)
        total, done = 0.0, False
        while not done:
            obs, reward, terminated, truncated, _ = env.step(to_env_action(env.action_space, policy.act(obs)))
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    env.close()
    return returns


def imported_modules(path):
    """Top-level module names a source file imports (static check of the import rule)."""
    tree = ast.parse(open(path).read(), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def load_train(path):
    disallowed = imported_modules(path) - ALLOWED_IMPORTS
    if disallowed:
        raise ImportError(f"{path} imports disallowed modules: {sorted(disallowed)}")
    spec = importlib.util.spec_from_file_location(f"submission_{abs(hash(str(path)))}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.train


def random_train(env, budget, seed):
    """Random-policy baseline in the same contract. Takes no steps."""
    space, rng = env.action_space, np.random.default_rng(seed)

    class RandomPolicy:
        def act(self, obs):
            if isinstance(space, gym.spaces.Discrete):
                return int(space.start + rng.integers(space.n))
            return rng.uniform(space.low, space.high).astype(space.dtype)

    return RandomPolicy()


def _raise_timeout(signum, frame):
    raise TrainTimeout()


def run_one(job):
    """job: dict(env, agent, kind, path, budget, train_seed, condition). Returns one results row."""
    row = {k: job[k] for k in ("env", "agent", "kind", "budget", "train_seed", "condition")}
    row.update(mean_return=None, std_return=None, returns=None, train_seconds=None, train_cpu_seconds=None,
               eval_seconds=None, steps_used=None, train_resets=None, status=None, error=None)
    relabeled = job["condition"] == "relabeled"
    try:
        train = random_train if job["kind"] == "random" else load_train(job["path"])
    except Exception:
        row.update(status="error", error=traceback.format_exc(limit=3)[-2000:])
        return row
    benv = BudgetEnv(make_env(job["env"], relabeled), job["budget"], job["train_seed"])
    signal.signal(signal.SIGALRM, _raise_timeout)
    t0, c0 = time.perf_counter(), time.process_time()
    policy, status, error = None, "ok", None
    try:
        signal.setitimer(signal.ITIMER_REAL, TRAIN_TIMEOUT_S)
        policy = train(benv, job["budget"], job["train_seed"])
    except TrainTimeout:
        status = "timeout"
    except Exception:
        status, error = "error", traceback.format_exc(limit=5)[-2000:]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row.update(train_seconds=round(time.perf_counter() - t0, 3), train_cpu_seconds=round(time.process_time() - c0, 3),
               steps_used=benv.steps_used, train_resets=benv.resets, status=status, error=error)
    if benv.overrun_attempts:
        row["budget_overrun_attempts"] = benv.overrun_attempts
    if status != "ok":
        return row
    t1 = time.perf_counter()
    try:
        signal.setitimer(signal.ITIMER_REAL, EVAL_TIMEOUT_S)
        returns = evaluate(policy, job["env"], relabeled)
    except TrainTimeout:
        row.update(status="eval_timeout")
        return row
    except Exception:
        row.update(status="eval_error", error=traceback.format_exc(limit=5)[-2000:])
        return row
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    row.update(eval_seconds=round(time.perf_counter() - t1, 3), returns=returns,
               mean_return=float(np.mean(returns)), std_return=float(np.std(returns)))
    return row
