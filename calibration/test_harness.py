"""Sanity checks for the calibration harness. Plain asserts; run with:  python -B test_harness.py

Each guard is also run against a deliberately broken variant to show the check can fail.
"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402
from harness import BudgetEnv, BudgetExceeded, EnvStateError, RelabelAction  # noqa: E402


class StepCounter(gym.Wrapper):
    """Counts steps that actually reach the env and records the executed action."""

    def __init__(self, env):
        super().__init__(env)
        self.count, self.last_action = 0, None

    def step(self, action):
        self.count += 1
        self.last_action = action
        return self.env.step(action)


def budget_guard_holds(env_cls, budget=5):
    """True iff the (budget+1)-th step raises BudgetExceeded and never reaches the inner env."""
    inner = StepCounter(gym.make("CartPole-v1"))
    env = env_cls(inner, budget, seed=0)
    env.reset()
    for _ in range(budget):
        _, _, terminated, truncated, _ = env.step(0)
        if terminated or truncated:
            env.reset()
    try:
        env.step(0)
    except BudgetExceeded:
        return inner.count == budget and env.steps_used == budget
    return False


class BrokenBudgetEnv(BudgetEnv):
    """BudgetEnv with the budget check removed: the guard above must reject it."""

    def step(self, action):
        self.budget = 10**9
        return super().step(action)


def test_budget_raises_at_budget_plus_one():
    assert budget_guard_holds(BudgetEnv)
    assert not budget_guard_holds(BrokenBudgetEnv), "guard failed to notice a missing budget check"


def test_step_before_reset_and_after_episode_end_raise():
    env = BudgetEnv(gym.make("CartPole-v1"), 1000, seed=0)
    try:
        env.step(0)
        raise AssertionError("step before reset did not raise")
    except EnvStateError:
        pass
    env.reset()
    done = False
    while not done:                       # always pushing left ends the episode in about 10 steps
        _, _, terminated, truncated, _ = env.step(0)
        done = terminated or truncated
    used = env.steps_used
    try:
        env.step(0)
        raise AssertionError("step after termination did not raise")
    except EnvStateError:
        pass
    assert env.steps_used == used, "a rejected step was counted"
    env.reset()
    env.step(0)                           # fine again after reset


def test_eval_seeds_rejected_in_training():
    env = BudgetEnv(gym.make("CartPole-v1"), 10, seed=0)
    try:
        env.reset(seed=harness.EVAL_SEED_BASE)
        raise AssertionError("evaluation seed accepted in training")
    except ValueError:
        pass


def executed(env_id, action, wrapper):
    rec = StepCounter(gym.make(env_id))
    env = wrapper(rec)
    env.reset(seed=0)
    env.step(harness.to_env_action(env.action_space, action))
    return rec.last_action


def test_relabel_changes_executed_actions():
    cases = {"CartPole-v1": {0: 1, 1: 0}, "MountainCar-v0": {0: 2, 1: 1, 2: 0}, "Acrobot-v1": {0: 2, 1: 1, 2: 0},
             "FrozenLake-v1": {0: 3, 1: 2, 2: 1, 3: 0}, "Taxi-v3": {0: 5, 1: 4, 2: 3, 3: 2, 4: 1, 5: 0},
             "CliffWalking-v1": {0: 3, 1: 2, 2: 1, 3: 0}}
    for env_id, mapping in cases.items():
        for a, b in mapping.items():
            assert executed(env_id, a, RelabelAction) == b, (env_id, a)
            assert executed(env_id, a, lambda e: e) == a, (env_id, a)
    for env_id in ("Pendulum-v1", "MountainCarContinuous-v0"):
        got = executed(env_id, 0.7, RelabelAction)
        assert np.allclose(got, [-0.7]), (env_id, got)
        assert np.allclose(executed(env_id, 0.7, lambda e: e), [0.7])


def test_relabel_changes_cartpole_heuristic_return():
    policy = harness.load_train(HERE / "heuristics" / "cartpole.py")(
        BudgetEnv(harness.make_env("CartPole-v1"), 0, seed=0), 0, 0)
    canonical = np.mean(harness.evaluate(policy, "CartPole-v1", relabeled=False))
    relabeled = np.mean(harness.evaluate(policy, "CartPole-v1", relabeled=True))
    print(f"    CartPole heuristic: canonical {canonical:.1f}, relabeled {relabeled:.1f}")
    assert canonical > 400 and relabeled < 50


class IdentityRelabel(RelabelAction):
    """A relabel wrapper that forgot to relabel: the executed-action check must reject it."""

    def action(self, action):
        return action


def test_relabel_check_catches_identity_wrapper():
    assert executed("CartPole-v1", 0, IdentityRelabel) != 1


def test_import_rule():
    files = sorted((HERE / "learners").glob("*.py")) + sorted((HERE / "heuristics").glob("*.py"))
    assert len(files) >= 16
    for f in files:
        bad = harness.imported_modules(f) - harness.ALLOWED_IMPORTS
        assert not bad, (f.name, bad)
    with tempfile.TemporaryDirectory(dir=HERE) as d:
        cheat = Path(d) / "cheat.py"
        cheat.write_text("import numpy as np\nfrom gymnasium import spaces\ndef train(env, budget, seed):\n    pass\n")
        try:
            harness.load_train(cheat)
            raise AssertionError("a learner importing gymnasium was accepted")
        except ImportError:
            pass


def test_train_timeout_is_recorded():
    old = harness.TRAIN_TIMEOUT_S
    harness.TRAIN_TIMEOUT_S = 1.0
    try:
        with tempfile.TemporaryDirectory(dir=HERE) as d:
            slow = Path(d) / "slow.py"
            slow.write_text("def train(env, budget, seed):\n    while True:\n        try:\n            pass\n"
                            "        except Exception:\n            pass\n")
            row = harness.run_one(dict(env="CartPole-v1", agent="slow", kind="learner", path=str(slow),
                                       budget=10, train_seed=0, condition="canonical"))
        assert row["status"] == "timeout" and 0.9 < row["train_seconds"] < 3, row
    finally:
        harness.TRAIN_TIMEOUT_S = old


def test_every_agent_respects_the_contract_at_a_tiny_budget():
    import run
    for env_id in run.ENVS:
        for agent, kind, path in run.agents_for(env_id):
            if kind == "random":
                continue
            for cond in run.CONDITIONS:
                row = harness.run_one(dict(env=env_id, agent=agent, kind=kind, path=str(path), budget=300,
                                           train_seed=0, condition=cond))
                assert row["status"] == "ok", (env_id, agent, cond, row["error"])
                assert row["steps_used"] <= 300 and "budget_overrun_attempts" not in row, (env_id, agent, row)
                if kind == "learner":
                    assert row["steps_used"] == 300, (env_id, agent, row["steps_used"])


def optimal_values(env_id, n_actions):
    """Undiscounted value iteration on the env's true transition table (toy-text envs only)."""
    P = gym.make(env_id).unwrapped.P
    V = np.zeros(len(P))
    while True:
        Q = np.array([[sum(p * (r + (0.0 if done else V[s2])) for p, s2, r, done in P[s][a])
                       for a in range(n_actions)] for s in range(len(P))])
        if np.max(np.abs(Q.max(axis=1) - V)) < 1e-10:
            return Q
        V = Q.max(axis=1)


def test_taxi_heuristic_is_optimal_on_the_eval_seeds():
    """Backs the claim that no policy can reach Taxi's threshold of 8 on these 20 eval episodes."""
    Q = optimal_values("Taxi-v3", 6)
    env = gym.make("Taxi-v3")
    starts = [env.reset(seed=harness.EVAL_SEED_BASE + i)[0] for i in range(harness.N_EVAL_EPISODES)]
    policy = harness.load_train(HERE / "heuristics" / "taxi.py")(BudgetEnv(harness.make_env("Taxi-v3"), 0, 0), 0, 0)
    returns = harness.evaluate(policy, "Taxi-v3", relabeled=False)
    assert np.allclose(returns, Q.max(axis=1)[starts]), (returns, Q.max(axis=1)[starts])
    print(f"    Taxi optimum on the eval seeds: {np.mean(returns):.2f} (threshold 8)")


def test_frozenlake_map_is_the_value_iteration_policy():
    Q = optimal_values("FrozenLake-v1", 4)
    sys.path.insert(0, str(HERE / "heuristics"))
    from frozenlake import ACTION_MAP
    best = Q.max(axis=1)
    for s, a in enumerate(ACTION_MAP):
        assert np.isclose(Q[s, a], best[s]), (s, a, Q[s])


def test_results_file_respects_budgets():
    path = HERE / "results.jsonl"
    if path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    else:
        job = dict(env="CartPole-v1", agent="cartpole_qlearning", kind="learner",
                   path=str(HERE / "learners" / "cartpole_qlearning.py"), budget=100,
                   train_seed=0, condition="canonical")
        rows = [harness.run_one(job)]
        assert rows[0]["status"] == "ok", rows[0]
    assert rows
    for r in rows:
        if r["status"] == "ok":
            assert r["steps_used"] <= r["budget"] and "budget_overrun_attempts" not in r, r
            assert len(r["returns"]) == harness.N_EVAL_EPISODES, r
    print(f"    {len(rows)} rows checked")


if __name__ == "__main__":
    failed = 0
    for name, fn in [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed += 1
            print(f"FAIL {name}\n{traceback.format_exc()}")
    print(f"{failed} failed")
    sys.exit(1 if failed else 0)
