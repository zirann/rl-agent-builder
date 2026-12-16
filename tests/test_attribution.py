"""Who is charged for a failure (review 3, S1, S3, I1). No Docker: the trusted env server runs as a local process,
and the environment and harness run against fake sandboxes and scripted models."""
import asyncio
import importlib.util
import json
import math
import socket
import subprocess
import sys
from pathlib import Path

import pytest

from rlab.environment import RLBuilderEnvironment, ToolCall
from rlab.harness import Limits, run_episode
from rlab.models import ContextLimit, Reply, Scripted
from rlab.sandbox import JobResult, Run, Sandbox
from rlab.server import build_app, running
from rlab.tasks import Task, load_tasks

ROOT = Path(__file__).resolve().parent.parent
TASKS = load_tasks()


def env_server(patch: str, learner: bytes | None = None) -> dict:
    """Run sandbox/envserver.py as a local process with `patch` applied; return its final result event. `learner` is
    what the fake learner sends before it stops writing; None keeps it connected and silent."""
    ours, theirs = socket.socketpair()
    if learner is not None:
        ours.sendall(learner)
        ours.shutdown(socket.SHUT_WR)
    code = f"import sys; sys.path.insert(0, 'sandbox'); import envserver\n{patch}\nenvserver.main()\n"
    cfg = {"env": {"id": "CartPole-v1", "max_episode_steps": 500}, "relabel": False, "budget": 10, "train_seed": 1,
           "eval_seeds": [1]}
    proc = subprocess.run([sys.executable, "-B", "-c", code, str(theirs.fileno())], input=json.dumps(cfg) + "\n",
                          capture_output=True, text=True, pass_fds=(theirs.fileno(),), timeout=120, cwd=ROOT)
    theirs.close()
    ours.close()
    events = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    return next(e for e in reversed(events) if e.get("event") == "result")


def test_a_trusted_os_error_is_a_sandbox_error_not_the_programs_exit():
    """The server's `except (EOFError, OSError)` used to cover creating the environment too, so a disk or library
    failure on the trusted side read as learner_exit and scored 0."""
    result = env_server("def broken(cfg, relabel):\n    raise OSError('trusted disk unavailable')\nenvserver.make = broken")
    assert result["status"] == "sandbox_error" and "trusted disk unavailable" in result["error"]


def test_a_learner_that_goes_away_after_ready_is_its_own_fault():
    result = env_server("", learner=b'["ready"]\n')
    assert result["status"] == "learner_exit", result


def test_a_learner_that_fails_before_agent_py_runs_is_the_sandboxs_fault():
    """Independent review of candidate 5: a learner that died before running agent.py (a failed import, a kill) was
    learner_exit and scored 0. Nothing of the program's has run before the learner reports ready."""
    result = env_server("", learner=b"")
    assert result["status"] == "sandbox_error" and "before agent.py ran" in result["error"], result


def supervisor_run(env_server_code: str, oom=(0, 0), startup_seconds=2.0, train_seconds=0.0) -> dict:
    """sandbox/supervisor.py's run_one with fake env server and learner processes: no Docker, no UID switch. The
    fake env server's stdout plays the event stream; `oom` is the container's OOM-kill counter before and after."""
    spec = importlib.util.spec_from_file_location("supervisor_under_test", ROOT / "sandbox" / "supervisor.py")
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    programs = {"envserver.py": "import json, sys, time\nsys.stdin.readline()\n" + env_server_code,
                "learner.py": "import sys\nsys.stdin.read()\n"}

    def spawn(script, uid, fd, cwd, stderr):
        return subprocess.Popen([sys.executable, "-B", "-c", programs[script], str(fd)], pass_fds=(fd,),
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr)
    counts = iter(oom)
    supervisor.spawn, supervisor.kill_uids, supervisor.oom_kills = spawn, lambda *uids: None, lambda: next(counts)
    run = {"name": "standard", "relabel": False, "budget": 10, "train_seed": 1, "eval_seeds": [1],
           "train_seconds": train_seconds, "eval_seconds": 1}
    return supervisor.run_one({"source": "", "env": {"id": "CartPole-v1"}, "startup_seconds": startup_seconds}, run)


def emitted(*events):
    return "".join(f"print(json.dumps({event!r}), flush=True)\n" for event in events)


def test_a_run_that_never_starts_is_not_the_programs_timeout():
    """Independent review of candidate 5: a slow start of the trusted side was reported as the program's timeout."""
    out = supervisor_run("time.sleep(30)\n")
    assert out["status"] == "sandbox_error" and "did not start" in out["error"], out


def test_a_slow_start_does_not_use_up_the_programs_training_time():
    """Review 4, S3: the training deadline counted from process start, so 5.5 s of start-up left a 1 s budget with
    0.5 s and an ordinary 0.7 s of training timed out. Training time now starts when agent.py is about to run."""
    ok = {"event": "result", "status": "ok"}
    out = supervisor_run("time.sleep(5.5)\n" + emitted({"event": "training_started"}) + "time.sleep(0.7)\n"
                         + emitted({"event": "training_finished"}, ok), startup_seconds=8, train_seconds=1)
    assert out["status"] == "ok", out
    assert out["timing"]["startup"] >= 5.5 and 0.7 <= out["timing"]["train"] < 1, out["timing"]


def test_the_training_limit_holds_from_the_moment_training_starts():
    """The reverse direction: with the old 5 s allowance a program could train 2 s on a 1 s budget."""
    ok = {"event": "result", "status": "ok"}
    out = supervisor_run(emitted({"event": "training_started"}) + "time.sleep(2)\n"
                         + emitted({"event": "training_finished"}, ok), train_seconds=1)
    assert out["status"] == "timeout" and "train phase exceeded 1" in out["error"], out


def test_an_oom_kill_before_agent_py_runs_is_not_the_programs_memory_limit():
    failed = {"event": "result", "status": "sandbox_error", "error": "the learner failed before agent.py ran"}
    assert supervisor_run(emitted(failed), oom=(0, 1))["status"] == "sandbox_error"
    exited = {"event": "result", "status": "learner_exit", "error": "gone"}
    out = supervisor_run(emitted({"event": "training_started"}, exited), oom=(0, 1), train_seconds=1)
    assert out["status"] == "memory_limit", out  # after agent.py started, the kill is the program's


class Raising:
    slots = 1

    def __init__(self, exc):
        self.exc = exc

    def run(self, source, env, runs, queue_timeout=0):
        raise self.exc


def test_a_crash_inside_the_environment_is_not_the_models_argument_error():
    """`except TypeError` around the whole tool handler used to turn a TypeError from trusted code into the model's
    invalid_arguments, with the episode closed inside but reported open."""
    e = RLBuilderEnvironment(TASKS, Raising(TypeError("bug in trusted code")), max_tool_calls=5)
    e.reset(task_id="cliffwalking-build")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    trial = e.step(ToolCall(tool="run_experiment"))
    assert trial.status == "infra_error" and not trial.done and trial.remaining_tool_calls == 4  # refunded
    final = e.step(ToolCall(tool="submit"))
    assert final.status == "infra_error" and final.done and final.reward is None
    assert final.data["end_reason"] == "infra_error" and e.done


def test_calls_that_do_not_fit_a_tool_are_still_the_models_error():
    e = RLBuilderEnvironment(TASKS, Raising(AssertionError("must not run")), max_tool_calls=5)
    e.reset(task_id="cliffwalking-build")
    for tool, arguments in (("submit", {"force": True}), ("write_file", {}), ("run_experiment", {"budget": 5, "x": 1})):
        out = e.step(ToolCall(tool=tool, arguments=arguments))
        assert out.status == "invalid_arguments" and not out.done, (tool, out.text)


class Fixed:
    """A sandbox that returns given per-run results, as the trusted side would."""
    slots = 1

    def __init__(self, make):
        self.make = make

    def run(self, source, env, runs, queue_timeout=0):
        return JobResult(None, self.make(runs), 0.0, 0.1, 0)


def ok(run, returns=None, steps=10):
    return {"name": run.name, "relabel": run.relabel, "budget": run.budget, "status": "ok", "error": None, "log": "",
            "train": {"steps": steps, "episodes": 1, "seconds": 0.1, "curve": []},
            "eval": {"returns": [-13.0] * len(run.eval_seeds) if returns is None else returns,
                     "episodes": len(run.eval_seeds)}}


@pytest.mark.parametrize("make", [
    lambda runs: [ok(runs[0], returns=[-13.0])],                                  # one side, one episode
    lambda runs: [],
    lambda runs: [ok(runs[0]), ok(runs[0])],
    lambda runs: [ok(runs[0]), ok(runs[1], returns=[-13.0] * (len(runs[1].eval_seeds) - 1))],
    lambda runs: [ok(runs[0]), ok(runs[1], steps=0)],
    lambda runs: [ok(runs[0]), ok(runs[1], returns=[math.inf] * len(runs[1].eval_seeds))],
], ids=["one-sided", "empty", "duplicate", "short", "no-steps", "infinite"])
def test_an_incomplete_trusted_result_is_never_scored(make):
    """review 3, I1: a one-sided, one-episode result used to score 1.0."""
    e = RLBuilderEnvironment(TASKS, Fixed(make), max_tool_calls=5)
    e.reset(task_id="cliffwalking-build")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    trial = e.step(ToolCall(tool="run_experiment"))
    assert trial.status == "infra_error" and trial.remaining_tool_calls == 4
    final = e.step(ToolCall(tool="submit"))
    assert final.status == "infra_error" and final.reward is None and final.done


def test_a_complete_result_is_still_scored():
    e = RLBuilderEnvironment(TASKS, Fixed(lambda runs: [ok(r) for r in runs]), max_tool_calls=5)
    e.reset(task_id="cliffwalking-build")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    final = e.step(ToolCall(tool="submit"))
    assert final.status == "ok" and final.reward == 1.0 and final.data["verdict"]["solved"]


class FlakyOnce(Fixed):
    """The first job fails as infrastructure, later ones succeed."""
    def __init__(self):
        super().__init__(lambda runs: [ok(r) for r in runs])
        self.calls = 0

    def run(self, source, env, runs, queue_timeout=0):
        self.calls += 1
        if self.calls == 1:
            return JobResult("injected Docker outage", [], 0.0, 0.0, None)
        return super().run(source, env, runs)


def episode(model, sandbox, limits):
    events = []

    async def go():
        async with running(build_app(TASKS, sandbox)) as url:
            from openenv.core.generic_client import GenericEnvClient
            async with GenericEnvClient(base_url=url, message_timeout_s=60, connect_timeout_s=10) as client:
                return await run_episode(client, model, "cliffwalking-build", events.append, limits)
    return asyncio.run(go()), events


def test_a_reply_hit_by_an_infrastructure_failure_is_refunded():
    """review 3, S3: an infrastructure failure in the last allowed reply used to end the episode as the model's
    max_turns no-submission. The reply is now refunded, like the tool call, so the model gets to act."""
    steps = [("w", "write_file", {"content": "# solve\n"}), ("e", "run_experiment", {}), ("s", "submit", {})]
    summary, _ = episode(Scripted(steps), FlakyOnce(), Limits(max_turns=2))
    assert summary["status"] == "submitted" and summary["reward"] == 1.0
    assert summary["turns"] == 3 and summary["refunded_replies"] == 1 and summary["infra_errors"] == 1


def test_the_first_prompt_not_fitting_is_a_deployment_problem():
    class Tiny(Scripted):
        def complete(self, messages, tools):
            raise ContextLimit("maximum context length is 2048 tokens")
    summary, _ = episode(Tiny([]), Fixed(lambda runs: [ok(r) for r in runs]), Limits())
    assert summary["status"] == "provider_error" and not summary["scored"]


def test_a_filtered_reply_costs_the_model_a_reply():
    class Filtered(Scripted):
        def complete(self, messages, tools):
            if not getattr(self, "filtered", False):
                self.filtered = True
                return Reply("", [], "content_filter", "local", 0.0, {})
            return super().complete(messages, tools)
    steps = [("w", "write_file", {"content": "# solve\n"}), ("s", "submit", {})]
    summary, _ = episode(Filtered(steps), Fixed(lambda runs: [ok(r) for r in runs]), Limits())
    assert summary["status"] == "submitted" and summary["filtered_replies"] == 1 and summary["turns"] == 3


def test_the_two_labelings_run_in_a_random_order_and_come_back_in_dispatch_order():
    """review 3, S1: the standard run always went first on the same CPU, so position could reveal the labeling."""
    sandbox, order = Sandbox(cpus=(0,)), []

    def fake_execute(source, env, runs, cpu):
        order.append(runs[0].name)
        return None, [{"name": runs[0].name, "status": "ok"}]
    sandbox._execute = fake_execute
    runs = [Run(name, name == "relabeled", 10, 1, (1,), 1, 1) for name in ("standard", "relabeled")]
    firsts = set()
    for _ in range(40):
        order.clear()
        job = sandbox.run("x = 1\n", {}, runs)
        assert [r["name"] for r in job.runs] == ["standard", "relabeled"]
        firsts.add(order[0])
    assert firsts == {"standard", "relabeled"}
