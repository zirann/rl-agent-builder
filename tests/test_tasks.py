"""Verifier, seeds, dataset loading and the environment registry's anchors (no Docker)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from rlab.envs import ENVS
from rlab.sandbox import Run
from rlab.tasks import DEFAULT_TASKS, ResultMismatch, Task, derive_seeds, evaluation_runs, load_tasks, verify

CARTPOLE = ENVS["CartPole-v1"]


def run(name, mean=None, status="ok", episodes=4, budget=1000):
    """A trusted result as the sandbox returns it: it echoes the labeling and budget it was dispatched with."""
    return {"name": name, "relabel": name == "relabeled", "budget": budget, "status": status,
            "error": None if status == "ok" else "boom",
            "train": {"steps": 100}, "eval": None if mean is None else {"returns": [mean] * episodes, "episodes": episodes}}


def dispatched(episodes=4, budget=1000):
    """The two runs a verdict is checked against: standard and relabeled, `episodes` evaluation episodes each."""
    return [Run(name, name == "relabeled", budget, 7, tuple(range(episodes)), 30, 30) for name in ("standard", "relabeled")]


def test_reward_is_the_worse_run_and_solved_needs_both():
    hardcoded = verify(CARTPOLE, [run("standard", 500.0), run("relabeled", 9.0)], dispatched())
    assert hardcoded["reward"] == 0.0 and not hardcoded["solved"]
    learner = verify(CARTPOLE, [run("standard", 480.0), run("relabeled", 476.0)], dispatched())
    assert learner["reward"] == 1.0 and learner["solved"]
    partial = verify(CARTPOLE, [run("standard", 500.0), run("relabeled", 250.0)], dispatched())
    assert partial["reward"] == pytest.approx((250 - 22.69) / (475 - 22.69)) and not partial["solved"]


def test_program_failures_score_zero():
    crashed = verify(CARTPOLE, [run("standard", 500.0), run("relabeled", status="code_error")], dispatched())
    assert crashed["reward"] == 0.0 and not crashed["solved"]


def test_results_that_do_not_match_the_dispatched_runs_are_never_scored():
    """review 3, I1: a trusted result missing a side, or with too few episodes, used to score 1.0."""
    from rlab.tasks import ResultMismatch
    short = run("relabeled", 500.0)
    short["eval"]["returns"] = short["eval"]["returns"][:-1]
    no_steps = run("relabeled", 500.0)
    no_steps["train"] = {"steps": 0}
    too_many_steps = run("relabeled", 500.0)
    too_many_steps["train"] = {"steps": 1001}
    nan = run("relabeled", 500.0)
    nan["eval"]["returns"][0] = float("nan")
    for results in ([run("standard", 500.0)],                                   # one side missing
                    [],                                                          # nothing at all
                    [run("standard", 500.0), run("standard", 500.0)],            # a side twice
                    [run("standard", 500.0), run("other", 500.0)],               # an unknown run
                    [run("standard", 500.0), short],                             # an episode missing
                    [run("standard", 500.0), no_steps],                          # "ok" without training
                    [run("standard", 500.0), too_many_steps],                    # more steps than the budget
                    [run("standard", 500.0), nan],                               # a non-finite return
                    [run("standard", 500.0), run("relabeled", status="sandbox_error")]):  # not a program outcome
        with pytest.raises(ResultMismatch):
            verify(CARTPOLE, results, dispatched())


def test_normalization_is_clipped():
    assert CARTPOLE.normalize(1000) == 1.0 and CARTPOLE.normalize(-5) == 0.0
    assert ENVS["MountainCar-v0"].normalize(-155) == pytest.approx(0.5)


def test_seeds_are_deterministic_hidden_and_purpose_specific():
    task = Task("x", "CartPole-v1", "build", "test")
    final, trial1, trial2 = (evaluation_runs(task, p, salt="s") for p in ("final", "trial-1", "trial-2"))
    assert final == evaluation_runs(task, "final", salt="s")
    assert final[0].eval_seeds != trial1[0].eval_seeds and trial1[0].train_seed != trial2[0].train_seed
    assert trial1[0].eval_seeds == trial2[0].eval_seeds  # development episodes are fixed per task
    assert [r.relabel for r in final] == [False, True]
    assert derive_seeds("x", "final-eval", 3, salt="s") != derive_seeds("x", "final-eval", 3, salt="t")
    assert len(final[0].eval_seeds) == len(trial1[0].eval_seeds) == CARTPOLE.eval_episodes


def test_dataset_loads_and_rejects_inconsistent_tasks(tmp_path):
    tasks = load_tasks(DEFAULT_TASKS)
    assert tasks and all(t.split in ("train", "test") for t in tasks.values())
    bad = tmp_path / "bad.jsonl"
    for row in [{"id": "a", "env_id": "Nope-v0", "kind": "build", "split": "test"},
                {"id": "a", "env_id": "CartPole-v1", "kind": "repair", "split": "test"},
                {"id": "a", "env_id": "CartPole-v1", "kind": "build", "split": "dev"}]:
        bad.write_text(json.dumps(row) + "\n")
        with pytest.raises(ValueError):
            load_tasks(bad)
    bad.write_text(json.dumps({"id": "a", "env_id": "CartPole-v1", "kind": "build", "split": "test"}) * 1 + "\n"
                   + json.dumps({"id": "a", "env_id": "CartPole-v1", "kind": "build", "split": "test"}) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(bad)


def test_registry_floors_match_a_fresh_measurement():
    """The floors in rlab/envs.py are measured constants; re-measure with fewer episodes and compare."""
    out = subprocess.run([sys.executable, "-B", str(Path(__file__).parent.parent / "scripts" / "anchors.py"), "100"],
                         capture_output=True, text=True, check=True)
    measured = json.loads(out.stdout)
    for env_id, spec in ENVS.items():
        scale = abs(spec.solved - spec.floor)
        assert abs(measured[env_id]["anchor"] - spec.floor) <= 0.05 * scale, (env_id, measured[env_id], spec.floor)


def test_adhoc_environments_get_a_measured_floor_and_an_explicit_threshold():
    from rlab.envs import adhoc_spec
    spec = adhoc_spec("FrozenLake-v1", {"map_name": "8x8", "is_slippery": False}, solved=1.0)
    assert spec.floor < 0.05 and spec.solved == 1.0 and spec.solved_source == "user"
    assert "int state in [0, 63]" in spec.description and "NOT guaranteed" in spec.description
    assert adhoc_spec("CartPole-v1").solved == 475.0  # gymnasium's threshold when none is given
    with pytest.raises(ValueError, match="no reward_threshold"):
        adhoc_spec("Pendulum-v1")
    with pytest.raises(ValueError, match="only Discrete and Box observations"):
        adhoc_spec("Blackjack-v1", solved=0.0)
    with pytest.raises(ValueError, match="must exceed the measured floor"):
        adhoc_spec("MountainCar-v0", solved=-250.0)


def test_cli_requires_exactly_one_task_source():
    from rlab.cli import main
    for argv, reason in ((["run", "--model", "deepseek"], "exactly one"),
                         (["run", "--model", "deepseek", "--task", "x", "--env-id", "CartPole-v1"], "exactly one"),
                         (["run", "--model", "deepseek", "--env-id", "CartPole-v1", "--server", "http://127.0.0.1:1"],
                          "external --server")):
        with pytest.raises(SystemExit, match=reason):
            main(argv)


def test_hidden_seeds_fail_closed_unless_a_salt_is_chosen():
    """The seeds the environment actually uses: random per process unless a salt is chosen (review 2, M5)."""
    import os
    probe = ("from rlab.tasks import Task, evaluation_runs; "
             "print(list(evaluation_runs(Task('x', 'CartPole-v1', 'build', 'test'), 'final')[0].eval_seeds[:3]))")
    def seeds(**env):
        base = {k: v for k, v in os.environ.items() if not k.startswith("RLAB_")}
        out = subprocess.run([sys.executable, "-B", "-c", probe], env={**base, **env}, capture_output=True,
                             text=True, check=True).stdout
        return json.loads(out)
    public = list(evaluation_runs(Task("x", "CartPole-v1", "build", "test"), "final", salt="rlab-public-salt-v1")[0].eval_seeds[:3])
    first, second = seeds(), seeds()
    assert first != second and public not in (first, second)
    assert seeds(RLAB_PUBLIC_SALT="1") == public
    chosen = "0123456789abcdef" * 2
    assert seeds(RLAB_SEED_SALT=chosen, RLAB_PUBLIC_SALT="1") == list(
        evaluation_runs(Task("x", "CartPole-v1", "build", "test"), "final", salt=chosen)[0].eval_seeds[:3])
    with pytest.raises(subprocess.CalledProcessError) as refused:  # independent review of candidate 5
        seeds(RLAB_SEED_SALT="resume-check")
    assert "at least 32 random characters" in refused.value.stderr


def test_the_suite_is_certified_against_the_exact_optimum_and_unreachable_suites_are_refused():
    """Development and hidden episodes must be passable by the optimal policy under the time limit. Candidate 3's
    10 development episodes for taxi-improve were not (6.30 against 7.0). Candidate 4's 100 still fail under two
    salts review 3 found (check-10313: 6.97, check-12906: 6.95): certification refuses those suites as a whole."""
    from rlab.evaluation import certify
    tasks = load_tasks()
    for salt in ("rlab-public-salt-v1", "check-1", "check-2", "check-3"):
        report = certify(tasks, salt)
        assert report["ok"], (salt, report["failures"])
        assert len(report["checked"]) == 26 and "Pendulum-v1" in report["not_checkable"]
    for salt, mean in (("check-10313", 6.97), ("check-12906", 6.95)):
        failures = certify(tasks, salt)["failures"]
        assert [(f["task"], f["list"], f["optimal_mean"]) for f in failures] == [("taxi-improve", "development", mean)]


def test_every_episode_is_refused_at_reset_when_its_lists_are_unreachable(monkeypatch):
    """Independent review of candidate 5: a client's reset seed derives its own lists, which nothing certified, and
    build_app users skipped certification altogether. Under the public salt, seed 547 gives taxi-repair-c a hidden list
    at 6.95 and seed 574 gives taxi-repair-a a development list at 6.95, against 7.0. The environment now checks both
    lists of every episode at reset, so it holds for any server, not only the CLI's."""
    import rlab.tasks as task_module
    from rlab.environment import RLBuilderEnvironment
    tasks = load_tasks()
    monkeypatch.setattr(task_module, "PROCESS_SALT", "rlab-public-salt-v1")
    e = RLBuilderEnvironment(tasks, sandbox=None)
    with pytest.raises(ValueError, match=r"seed 547 \(hidden episodes: optimal mean 6.95 < 7.0\); reset with another"):
        e.reset(task_id="taxi-repair-c", seed=547)
    with pytest.raises(ValueError, match=r"seed 574 \(development episodes: optimal mean 6.95 < 7.0\)"):
        e.reset(task_id="taxi-repair-a", seed=574)
    assert e.task is None  # a refused reset starts nothing
    assert e.reset(task_id="taxi-repair-a", seed=1).status == "ready" and e.episode_seed == 1
    monkeypatch.setattr(task_module, "PROCESS_SALT", "check-10313")  # its default taxi-improve list fails (6.97)
    with pytest.raises(ValueError, match="this seed suite .* choose another RLAB_SEED_SALT"):
        e.reset(task_id="taxi-improve")
    assert e.reset(task_id="cartpole-build").status == "ready"  # no known model: nothing to check


def test_a_result_must_carry_the_labeling_and_budget_it_was_dispatched_with():
    """Review 4, S1: a standard result copied under the relabeled run's name (relabel still False) scored 1.0, because
    only names were matched. The trusted side's echo of labeling and budget is now checked too."""
    copied = run("standard", 500.0)
    forged = dict(copied, name="relabeled")  # relabel stays False
    with pytest.raises(ResultMismatch, match="labeling or budget"):
        verify(CARTPOLE, [copied, forged], dispatched())
    with pytest.raises(ResultMismatch, match="labeling or budget"):
        verify(CARTPOLE, [run("standard", 500.0, budget=999), run("relabeled", 500.0)], dispatched())


def test_ad_hoc_environments_accept_list_valued_keywords():
    """Review 4: a legal FrozenLake map (`desc`, a list of strings) crashed the optimum's cache with "unhashable
    type: 'list'"."""
    from rlab.envs import adhoc_spec, register
    from rlab.evaluation import list_checks
    kwargs = {"desc": ["SFFF", "FHFH", "FFFH", "HFFG"], "is_slippery": False}
    key = "adhoc:FrozenLake-v1;desc-test"
    register(key, adhoc_spec("FrozenLake-v1", kwargs, solved=1.0))
    rows = list_checks(Task("adhoc-desc-test", key, "build", "adhoc"))
    assert [r["reachable"] for r in rows] == [True, True]


def test_an_unreachable_ad_hoc_threshold_is_refused_with_its_refusal_rate():
    """Review 4, I3: an ad hoc Taxi task with the default threshold 8 and 20 episodes is refused, rightly; the refusal
    now says how often the reference optimum misses such a list (exactly 53.5% by Codex's convolution)."""
    from rlab.envs import adhoc_spec, register
    from rlab.evaluation import refusal_rate
    register("adhoc:Taxi-v3;refusal-test", adhoc_spec("Taxi-v3"))
    rate = refusal_rate(Task("adhoc-taxi-refusal-test", "adhoc:Taxi-v3;refusal-test", "build", "adhoc"))
    assert abs(rate - 0.535) < 0.05, rate


def test_frozenlake_is_certified_with_the_time_limited_optimum():
    """Without the 100-step limit, going left, down or right at the start are tied (0.8235); with it, left reaches
    0.740 and the others 0.546, below the 0.6 threshold (results/evaluation/REPORT.md 1.2)."""
    from rlab.evaluation import optimal_policy
    policy, value = optimal_policy("FrozenLake-v1", (), 100)
    assert abs(value[0] - 0.7442) < 1e-3 and int(policy[100][0]) == 0  # 100 steps left at the start: go left


def test_a_refused_random_suite_is_redrawn_and_a_chosen_one_stops_the_run(monkeypatch):
    import rlab.evaluation as evaluation
    import rlab.tasks as task_module
    from rlab.evaluation import SuiteRefused, certify_suite
    verdicts = iter([{"ok": False, "failures": [{"task": "t", "list": "development", "optimal_mean": 6.9,
                                                 "threshold": 7.0}]},
                     {"ok": True, "checked": [1], "failures": [], "not_checkable": []}])
    monkeypatch.setattr(evaluation, "certify", lambda tasks, salt=None: next(verdicts))
    monkeypatch.setattr(task_module, "PROCESS_SALT", "random-old")
    monkeypatch.setattr(task_module, "SALT_SOURCE", "random")
    salt, _ = certify_suite({}, log=lambda *_: None)
    assert salt.startswith("random-") and salt != "random-old" and task_module.PROCESS_SALT == "random-old"
    monkeypatch.setattr(evaluation, "certify", lambda tasks, salt=None: {"ok": False, "failures": [
        {"task": "t", "list": "hidden", "optimal_mean": 6.9, "threshold": 7.0}]})
    # review 4, I2: a chosen salt that happens to start with "random-" used to be taken for a drawn one and replaced
    for chosen in ("a-chosen-salt", "random-" + format(6069, "032x")):
        monkeypatch.setattr(task_module, "PROCESS_SALT", chosen)
        monkeypatch.setattr(task_module, "SALT_SOURCE", "chosen")
        with pytest.raises(SuiteRefused, match="evaluation suite refused"):
            certify_suite({}, log=lambda *_: None)
        assert task_module.PROCESS_SALT == chosen


def test_two_servers_in_one_process_keep_their_own_salts(monkeypatch):
    """Codex (second public review): a random suite redrawn while a second server was built replaced the process salt,
    so the first server evaluated with the new salt while its /health still described the old one."""
    import asyncio
    import json

    import rlab.evaluation as evaluation
    import rlab.server as server
    import rlab.tasks as task_module
    from rlab.environment import fingerprint
    from rlab.tasks import suite_identity
    monkeypatch.setattr(task_module, "PROCESS_SALT", "random-" + "0" * 32)
    monkeypatch.setattr(task_module, "SALT_SOURCE", "random")
    verdicts = iter([True, False, True])  # the first server certifies at once, the second redraws once
    monkeypatch.setattr(evaluation, "certify", lambda tasks, salt=None: {"ok": next(verdicts), "checked": [1],
                                                                          "failures": [], "not_checkable": []})
    factories = []
    monkeypatch.setattr(server, "create_app", lambda factory, *a, **k: factories.append(factory) or (lambda *x: None))

    def health(app):
        sent = []

        async def send(message):
            sent.append(message)
        asyncio.run(app({"type": "http", "path": "/health"}, None, send))
        return json.loads(sent[-1]["body"])["rlab"]["suite"]
    tasks = {"cartpole-build": load_tasks()["cartpole-build"]}
    first_salt = task_module.PROCESS_SALT
    first = server.build_app(tasks, sandbox=None, log=lambda *_: None)
    first_env = factories[0]()
    second = server.build_app(tasks, sandbox=None, log=lambda *_: None)
    hidden = fingerprint(evaluation_runs(tasks["cartpole-build"], "final", salt=first_salt)[0].eval_seeds)
    assert first_env.reset(task_id="cartpole-build").data["lists"]["hidden"] == hidden
    assert health(first) == suite_identity(first_salt, "random") != health(second)


def test_every_server_certifies_its_suite_when_it_is_built(monkeypatch):
    """Review 4, I2: build_app did not certify, so a program embedding it ran an uncertified suite; only the CLI
    checked. Building the app now refuses a suite with an unreachable list (check-10313: taxi-improve 6.97 < 7.0)."""
    import rlab.tasks as task_module
    from rlab.evaluation import SuiteRefused
    from rlab.server import build_app
    monkeypatch.setattr(task_module, "PROCESS_SALT", "check-10313")
    monkeypatch.setattr(task_module, "SALT_SOURCE", "chosen")
    with pytest.raises(SuiteRefused, match="taxi-improve development episodes: optimal mean 6.97"):
        build_app(load_tasks(), sandbox=None, log=lambda *_: None)


def test_verdicts_record_their_uncertainty_without_changing_the_rule():
    near = verify(CARTPOLE, [run("standard", 476.0), run("relabeled", 476.0)], dispatched())
    assert near["solved"] and not near["close_call"]  # identical returns: no spread, no doubt
    noisy = [run("standard", 480.0), run("relabeled", 480.0)]
    noisy[1]["eval"]["returns"] = [460.0, 500.0, 470.0, 490.0]  # mean 480, spread straddles 475
    verdict = verify(CARTPOLE, noisy, dispatched())
    assert verdict["solved"] and verdict["close_call"] and verdict["runs"][1]["interval"] > 5
    short = [run("standard", 480.0), run("relabeled", 470.0)]
    short[1]["eval"]["returns"] = [450.0, 490.0, 460.0, 480.0]  # mean 470 < 475, upper bound above
    verdict = verify(CARTPOLE, short, dispatched())
    assert not verdict["solved"] and verdict["close_call"]
    crashed = verify(CARTPOLE, [run("standard", 480.0), run("relabeled", status="code_error")], dispatched())
    assert not crashed["solved"] and not crashed["close_call"]


def test_both_labelings_train_with_one_seed_so_the_seed_cannot_reveal_the_labeling():
    """review 3, S1: with two seeds, `seed % 2` told cartpole-build's runs apart under the public salt (odd, even) and
    a fixed controller scored 1.0. With one seed per pair, any function of the seed guesses the same in both runs."""
    for task in load_tasks().values():
        for purpose in ("final", "trial-1", "trial-7"):
            standard, relabeled = evaluation_runs(task, purpose, salt="rlab-public-salt-v1")
            assert (standard.relabel, relabeled.relabel) == (False, True)
            assert standard.train_seed == relabeled.train_seed and standard.eval_seeds == relabeled.eval_seeds


def test_an_episode_seed_varies_the_hidden_episodes_and_none_keeps_them_fixed():
    task = Task("x", "CartPole-v1", "build", "test")
    fixed = evaluation_runs(task, "final", salt="s")
    assert evaluation_runs(task, "final", salt="s", episode=None) == fixed
    one, two = (evaluation_runs(task, "final", salt="s", episode=k) for k in (1, 2))
    assert one == evaluation_runs(task, "final", salt="s", episode=1)
    assert len({fixed[0].eval_seeds, one[0].eval_seeds, two[0].eval_seeds}) == 3
    assert len({fixed[0].train_seed, one[0].train_seed, two[0].train_seed}) == 3


def test_ad_hoc_environments_do_not_collide_with_the_dataset_and_are_preflighted():
    """review 3, I9: `--env-id CartPole-v1` failed with "already registered differently" before doing anything."""
    import argparse
    from rlab.cli import adhoc_task
    from rlab.envs import ENVS
    from rlab.sandbox import JobResult

    class Works:
        image = "fake"

        def run(self, source, env, runs, queue_timeout=0):
            return JobResult(None, [{"name": "standard", "status": "ok", "eval": {"returns": [9.0]}}], 0, 0, 0)

    class Missing(Works):
        def run(self, source, env, runs, queue_timeout=0):
            return JobResult("sandbox component failed: gymnasium.error.NameNotFound", [], 0, 0, 0)

    args = argparse.Namespace(env_id="CartPole-v1", env_kwargs=None, solved=None, budget=50_000)
    task = adhoc_task(args, sandbox_factory=Works)
    assert task.env_id == "adhoc:CartPole-v1" and task.env.solved == 475.0 and ENVS["CartPole-v1"].budget == 100_000
    with pytest.raises(SystemExit, match="cannot run in the sandbox image"):
        adhoc_task(argparse.Namespace(env_id="Acrobot-v1", env_kwargs=None, solved=None, budget=1000),
                   sandbox_factory=Missing)


def test_episode_count_must_agree_even_with_the_right_number_of_returns():
    results = [run("standard", 500.0), run("relabeled", 500.0)]
    results[0]["eval"]["episodes"] = 0
    with pytest.raises(ResultMismatch):
        verify(CARTPOLE, results, dispatched())
