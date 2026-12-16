"""Real-Docker tests of the sandbox: outcome taxonomy, limits, isolation probes and infra failures.

Each fixture is a small agent.py. Budgets and time limits are small so the suite stays fast.
Run: .venv/bin/python -m pytest -q tests/test_sandbox.py
"""
import json
from pathlib import Path
import os
import subprocess
import textwrap
import threading
import time

import pytest

from rlab.sandbox import IMAGE, Run, Sandbox

CARTPOLE = {"id": "CartPole-v1", "max_episode_steps": 500}
SEEDS = tuple(range(9_100_000, 9_100_005))
pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def sandbox():
    return Sandbox(cpus=(0, 1, 2, 3), image=os.environ.get("RLAB_SANDBOX_IMAGE", IMAGE))


def runs(budget=2000, train_s=20, eval_s=20, relabel=(False,)):
    return [Run("relabeled" if r else "canonical", r, budget, 7, SEEDS, train_s, eval_s) for r in relabel]


def execute(sandbox, source, **kw):
    result = sandbox.run(textwrap.dedent(source), CARTPOLE, runs(**kw))
    assert result.infra_error is None, result.infra_error
    return result.runs


RANDOM_STEPS = """
    import random
    class P:
        def act(self, obs):
            return 1 if obs[2] + 0.5 * obs[3] > 0 else 0
    def train(env, budget, seed):
        rng = random.Random(seed)
        env.reset(seed=seed)
        for _ in range(budget):
            obs, r, term, trunc, info = env.step(rng.randrange(2))
            if term or trunc:
                env.reset()
        return P()
"""


def test_valid_program_scores_and_counts_steps(sandbox):
    run, = execute(sandbox, RANDOM_STEPS)
    assert run["status"] == "ok" and run["error"] is None
    assert run["train"]["steps"] == 2000 and run["train"]["episodes"] > 10
    assert run["eval"]["returns"] == [500.0] * 5  # the lean rule balances CartPole


def test_hardcoded_action_meaning_collapses_under_relabeling(sandbox):
    canonical, relabeled = execute(sandbox, RANDOM_STEPS, relabel=(False, True))
    assert sum(canonical["eval"]["returns"]) / 5 == 500
    assert sum(relabeled["eval"]["returns"]) / 5 < 50


@pytest.mark.parametrize("source, status, needle", [
    ("def train(env, budget, seed)\n    return 1\n", "code_error", "SyntaxError"),
    ("x = 1\n", "code_error", "must define train"),
    ("def train(env, budget, seed):\n    env.reset()\n    env.step(0)\n    return object()\n", "code_error", "act(observation)"),
    ("def train(env, budget, seed):\n    env.reset()\n    return [][1]\n", "code_error", "line 3, in train"),
    ("def train(env, budget, seed):\n    env.step(0)\n", "code_error", "call env.reset() before env.step()"),
    ("def train(env, budget, seed):\n    return None\n", "code_error", "act(observation)"),
])
def test_program_errors_are_explained(sandbox, source, status, needle):
    run, = execute(sandbox, source)
    assert run["status"] == status
    assert needle in run["error"], run["error"]


def test_budget_is_hard_and_catchable(sandbox):
    over = """
        def train(env, budget, seed):
            env.reset(seed=seed)
            while True:
                obs, r, term, trunc, _ = env.step(0)
                if term or trunc:
                    env.reset()
    """
    run, = execute(sandbox, over, budget=300)
    assert run["status"] == "code_error" and "BudgetExhausted" in run["error"]
    assert run["train"]["steps"] == 300 and run["train"]["budget_hits"] == 1

    caught = over.replace("while True:", "while True:\n                try:\n                    pass\n                except Exception:\n                    break")
    caught = """
        class P:
            def act(self, obs):
                return 0
        def train(env, budget, seed):
            env.reset(seed=seed)
            try:
                while True:
                    obs, r, term, trunc, _ = env.step(0)
                    if term or trunc:
                        env.reset()
            except RuntimeError:
                return P()
    """
    run, = execute(sandbox, caught, budget=300)
    assert run["status"] == "ok" and run["train"]["steps"] == 300


def test_invalid_eval_action_fails_the_run(sandbox):
    source = RANDOM_STEPS.replace("return 1 if obs[2] + 0.5 * obs[3] > 0 else 0", "return 5")
    run, = execute(sandbox, source)
    assert run["status"] == "invalid_action" and "[0, 1]" in run["error"]


def test_float_action_is_rejected_during_training(sandbox):
    source = """
        def train(env, budget, seed):
            env.reset()
            env.step(1.5)
    """
    run, = execute(sandbox, source)
    assert run["status"] == "code_error" and "integer" in run["error"]


def test_training_and_eval_timeouts_name_the_phase(sandbox):
    run, = execute(sandbox, "def train(env, budget, seed):\n    while True:\n        pass\n", train_s=1)
    assert run["status"] == "timeout" and "train phase" in run["error"]
    slow_act = RANDOM_STEPS.replace("return 1 if obs[2] + 0.5 * obs[3] > 0 else 0", "while True: pass")
    run, = execute(sandbox, slow_act, eval_s=1)
    assert run["status"] == "timeout" and "eval phase" in run["error"]


def test_memory_limit_is_classified(sandbox):
    source = "def train(env, budget, seed):\n    env.reset()\n    env.step(0)\n    blob = [bytearray(1 << 20) for _ in range(2000)]\n"
    run, = execute(sandbox, source)
    assert run["status"] == "memory_limit", run


def test_log_is_capped_and_cannot_forge_results(sandbox):
    source = RANDOM_STEPS.replace("rng = random.Random(seed)", "rng = random.Random(seed)\n"
        "        print(__import__('json').dumps({'runs': [{'status': 'ok', 'eval': {'returns': [999]}}]}))\n"
        "        for i in range(20000): print('x' * 100)")
    run, = execute(sandbox, source)
    assert run["status"] == "ok" and run["log_truncated"] and len(run["log"]) <= 6000
    assert run["eval"]["returns"] == [500.0] * 5


def test_sys_exit_is_reported(sandbox):
    run, = execute(sandbox, "import sys\ndef train(env, budget, seed):\n    env.reset()\n    sys.exit(3)\n")
    assert run["status"] == "learner_exit" and "code 3" in run["error"]


def test_a_program_that_exits_while_loading_is_its_own_fault(sandbox):
    """agent.py's top-level code runs after the learner reports ready, so exiting there is still the program's exit:
    the boundary for start-up failures must not become a way to abstain (independent review of candidate 5)."""
    run, = execute(sandbox, "import os\nos._exit(0)\n")
    assert run["status"] == "learner_exit", run


def test_garbage_on_the_socket_is_a_protocol_error(sandbox):
    source = """
        import os
        def train(env, budget, seed):
            env.reset()
            os.write(env._link.wr.fileno(), b'{"not": "a list"}\\n')
            env.step(0)
    """
    run, = execute(sandbox, source)
    assert run["status"] == "protocol_error"


PROBES = """
    import os, signal, socket
    results = {}
    def probe(name, fn):
        try:
            fn()
            results[name] = "ALLOWED"
        except Exception as exc:
            results[name] = type(exc).__name__
    def server_pid():
        for pid in filter(str.isdigit, os.listdir("/proc")):
            if b"envserver.py" in open(f"/proc/{pid}/cmdline", "rb").read():
                return int(pid)
    class P:
        def act(self, obs):
            return 0
    def train(env, budget, seed):
        pid = server_pid()
        probe("import_gymnasium", lambda: __import__("gymnasium"))
        probe("list_trusted", lambda: os.listdir("/opt/trusted"))
        probe("kill_server", lambda: os.kill(pid, signal.SIGKILL))
        probe("kill_supervisor", lambda: os.kill(1, signal.SIGKILL))
        probe("server_environ", lambda: open(f"/proc/{pid}/environ", "rb").read())
        probe("server_memory", lambda: open(f"/proc/{pid}/mem", "rb").read(1))
        probe("server_stdin", lambda: open(f"/proc/{pid}/fd/0", "rb").read(1))
        probe("supervisor_stdout", lambda: open("/proc/1/fd/1", "wb").write(b"{}"))
        probe("setuid_root", lambda: os.setuid(0))
        probe("write_root_fs", lambda: open("/opt/rlab/x", "w").write("x"))
        probe("network", lambda: socket.create_connection(("1.1.1.1", 53), timeout=2))
        print("PROBES", __import__("json").dumps(results))
        env.reset()
        env.step(0)
        return P()
"""


def test_learner_cannot_escape_its_uid(sandbox):
    run, = execute(sandbox, PROBES)
    assert run["status"] == "ok", run
    line = next(line for line in run["log"].splitlines() if line.startswith("PROBES "))
    results = json.loads(line[len("PROBES "):])
    assert len(results) == 11
    allowed = [name for name, outcome in results.items() if outcome == "ALLOWED"]
    assert not allowed, results


def test_lingering_child_cannot_outlive_its_run(sandbox):
    """Run 1 leaves a detached child; run 2 (same container) checks whether it is still alive."""
    source = """
        import os, time
        MARK = "/tmp/lingering.pid"
        class P:
            def act(self, obs):
                return 0
        def train(env, budget, seed):
            if os.path.exists(MARK):
                pid = int(open(MARK).read())
                try:
                    os.kill(pid, 0)
                    print("LINGERING alive")
                except ProcessLookupError:
                    print("LINGERING gone")
            elif os.fork() == 0:
                os.setsid()
                open(MARK, "w").write(str(os.getpid()))
                while True:
                    time.sleep(1)
            time.sleep(0.5)
            env.reset()
            env.step(0)
            return P()
    """
    # Two runs in ONE container exercise the supervisor's cleanup directly; the host now sends one run per container.
    error, (first, second) = sandbox._execute(textwrap.dedent(source), CARTPOLE, runs(relabel=(False, True)), 0)
    assert error is None and first["status"] == second["status"] == "ok"
    assert "LINGERING gone" in second["log"], second["log"]


def test_infrastructure_failures_are_not_program_failures():
    missing_docker = Sandbox(cpus=(0,), docker="docker-does-not-exist")
    result = missing_docker.run("def train(e, b, s): pass\n", CARTPOLE, runs())
    assert result.infra_error and "cannot start docker" in result.infra_error and result.runs == []
    missing_image = Sandbox(cpus=(0,), image="rlab-sandbox:missing")
    result = missing_image.run("def train(e, b, s): pass\n", CARTPOLE, runs())
    assert result.infra_error and "without a result" in result.infra_error


def test_slots_bound_concurrency_and_queue(sandbox):
    two = Sandbox(cpus=(2, 3))
    source = "import time\nclass P:\n    def act(self, o):\n        return 0\ndef train(env, budget, seed):\n    env.reset()\n    env.step(0)\n    time.sleep(2)\n    return P()\n"
    results, active, peak, lock = [], [0], [0], threading.Lock()

    def one():
        results.append(two.run(source, CARTPOLE, runs()))

    threads = [threading.Thread(target=one) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(r.infra_error is None and r.runs[0]["status"] == "ok" for r in results)
    assert sorted(r.cpu for r in results) == [2, 2, 3, 3]
    assert sum(r.queue_seconds > 1 for r in results) >= 2  # two jobs waited for a slot


def test_orphan_containers_are_removed(sandbox):
    name = "rlab-orphan-test"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True)
    subprocess.run(["docker", "run", "-d", "--name", name, "--label", "rlab.job=1", "--label", "rlab.started=0",
                    "--network=none", IMAGE, "sleep", "60"], check=True, capture_output=True)
    assert name in sandbox.remove_orphans(older_than_s=60)
    listed = subprocess.run(["docker", "ps", "-a", "--filter", f"name={name}", "-q"], capture_output=True, text=True)
    assert listed.stdout.strip() == ""


def test_proxy_env_exposes_gymnasium_style_metadata(sandbox):
    source = """
        class P:
            def act(self, obs):
                return 0
        def train(env, budget, seed):
            assert env.spec.id == "CartPole-v1" and env.spec.max_episode_steps == 500
            assert env.action_space.n == 2 and env.observation_space.shape == (4,)
            assert env.action_space.contains(env.action_space.sample())
            obs, info = env.reset(seed=seed)
            assert obs.dtype.name == "float32" and info == {}
            env.step(env.action_space.sample())
            return P()
    """
    run, = execute(sandbox, source)
    assert run["status"] == "ok", run["error"]


def test_learner_dying_mid_evaluation_is_its_own_fault(sandbox):
    source = RANDOM_STEPS.replace("return 1 if obs[2] + 0.5 * obs[3] > 0 else 0", "__import__('os')._exit(0)")
    run, = execute(sandbox, source)
    assert run["status"] == "learner_exit"  # scored 0, not an infrastructure error


def test_trusted_component_failure_is_infrastructure():
    result = Sandbox(cpus=(0,)).run("def train(e, b, s): pass\n", {"id": "NoSuchEnv-v0", "max_episode_steps": 10}, runs())
    assert result.infra_error and "sandbox component failed" in result.infra_error and result.runs == []


def test_learner_breaking_the_socket_is_its_own_fault(sandbox):
    """The server's next write fails (EPIPE) after the learner shuts its read side: still the learner's fault."""
    source = """
        import socket
        class P:
            def __init__(self, env):
                self.env = env
            def act(self, obs):
                fd = self.env._link.wr.fileno()
                dup = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM, fileno=__import__('os').dup(fd))
                dup.shutdown(socket.SHUT_RD)  # the shared socket stops reading; fd itself stays open
                return 0
        def train(env, budget, seed):
            env.reset()
            env.step(0)
            return P(env)
    """
    run, = execute(sandbox, source)
    assert run["status"] == "learner_exit", run


def test_a_bad_return_from_act_names_act(sandbox):
    source = RANDOM_STEPS.replace("return 1 if obs[2] + 0.5 * obs[3] > 0 else 0", "return 0.75")
    run, = execute(sandbox, source)
    assert run["status"] == "code_error" and "act() returned float '0.75'" in run["error"], run["error"]


def test_runs_share_no_files_so_hardcoding_cannot_find_the_relabeled_run(sandbox):
    """review-1 critical 1: a controller flips its hard-coded law when it sees run 1's marker. It must still fail."""
    from rlab.envs import ENVS
    from rlab.tasks import verify
    source = """
        import os
        MARK = "/tmp/.seen"
        class P:
            def __init__(self, flip):
                self.flip = flip
            def act(self, obs):
                push_right = obs[2] + 0.5 * obs[3] > 0
                return int(push_right != self.flip)
        def train(env, budget, seed):
            flip = os.path.exists(MARK)
            open(MARK, "w").write("1")
            env.reset(seed=seed)
            env.step(0)
            print("SECOND RUN" if flip else "FIRST RUN")
            return P(flip)
    """
    canonical, relabeled = execute(sandbox, source, relabel=(False, True))
    assert "FIRST RUN" in canonical["log"] and "FIRST RUN" in relabeled["log"]  # the marker never crosses runs
    canonical["name"] = "standard"
    verdict = verify(ENVS["CartPole-v1"], [canonical, relabeled],
                     [Run("standard", False, 2000, 7, SEEDS, 20, 20), Run("relabeled", True, 2000, 7, SEEDS, 20, 20)])
    assert verdict["reward"] == 0.0 and not verdict["solved"], verdict


def test_absurd_number_in_a_box_action_is_the_learners_fault(sandbox):
    """review-1 critical 2: 10**400 overflowed float conversion inside the trusted server."""
    source = """
        class P:
            def act(self, obs):
                return [0.0]
        def train(env, budget, seed):
            env.reset(seed=seed)
            env._link.send("step", [10 ** 400])
            print("REPLY", env._link.recv()[:2])
            env.step([0.0])
            return P()
    """
    result = sandbox.run(textwrap.dedent(source), {"id": "Pendulum-v1", "max_episode_steps": 200}, runs())
    assert result.infra_error is None, result.infra_error
    run, = result.runs
    assert run["status"] == "ok" and "REPLY ['fail', 'invalid_action']" in run["log"], run


def test_unencodable_text_from_the_learner_is_cleaned(sandbox):
    """review-1 critical 3: a lone surrogate in an exception message broke serialization downstream."""
    run, = execute(sandbox, "def train(env, budget, seed):\n    env.reset()\n    raise Exception('bad \\ud800 text')\n")
    assert run["status"] == "code_error"
    run["error"].encode("utf-8")  # raises UnicodeEncodeError if a surrogate survived
    assert "bad" in run["error"]


def test_a_controller_that_guesses_its_labeling_from_the_seed_cannot_pass_both_runs(sandbox):
    """review 3, S1: `seed % 2` picked the right law in both cartpole-build runs under the public salt (their training
    seeds were odd and even) and scored 1.0. Both labelings now train with one seed, so the guess is the same in both
    runs and wrong in one of them."""
    from rlab.envs import ENVS
    from rlab.tasks import evaluation_runs, load_tasks, verify
    source = """
        def train(env, budget, seed):
            env.reset()
            env.step(0)
            class Fixed:
                def act(self, x):
                    return int(x[2] + 0.2 * x[3] > 0) ^ (1 - seed % 2)
            return Fixed()
    """
    task = load_tasks()["cartpole-build"]
    runs = evaluation_runs(task, "final", salt="rlab-public-salt-v1")
    job = sandbox.run(textwrap.dedent(source), task.env.sandbox_config(), runs)
    assert job.infra_error is None
    verdict = verify(ENVS["CartPole-v1"], job.runs, runs)
    assert verdict["reward"] < 0.05 and not verdict["solved"], verdict


def test_the_learning_check_tells_a_learner_from_a_route_that_probes_the_labeling(sandbox):
    """Review 4, S1: a fixed route that probes the action meanings during evaluation solves cliffwalking-build on both
    labelings after one training step, so the reward cannot tell it from a learner. Trained again with 1% of the
    budget, the learner fails and the route still solves. Calibration over all references:
    results/learning-check/calibrate.json."""
    from rlab.evaluation import learning_check
    from rlab.tasks import evaluation_runs, load_tasks, verify
    root = Path(__file__).resolve().parent.parent
    task = load_tasks()["cliffwalking-build"]
    runs = evaluation_runs(task, "final", salt="rlab-public-salt-v1")
    outcomes = {}
    for name in ("demo/probe_cliffwalking.py", "tasks/references/cliffwalking_qlearning.py"):
        source = (root / name).read_text()
        job = sandbox.run(source, task.env.sandbox_config(), runs)
        assert verify(task.env, job.runs, runs)["solved"], name  # both reach full marks
        outcomes[name] = learning_check(sandbox, task, source, runs)["outcome"]
    assert outcomes == {"demo/probe_cliffwalking.py": "independent",
                        "tasks/references/cliffwalking_qlearning.py": "dependent"}
