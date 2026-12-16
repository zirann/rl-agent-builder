"""Environment semantics without Docker: tools, budgets, refunds and episode end."""
from rlab.environment import RLBuilderEnvironment, ToolCall
from rlab.sandbox import JobResult
from rlab.tasks import Task

TASKS = {"b": Task("b", "CliffWalking-v1", "build", "test"),
         "r": Task("r", "CliffWalking-v1", "repair", "test", starter="def train(env, budget, seed):\n    pass\n")}


class Sandbox:
    def __init__(self, infra=False):
        self.infra, self.calls = infra, 0

    def run(self, source, env, runs, queue_timeout=0):
        self.calls += 1
        if self.infra:
            return JobResult("docker is down", [], 0.0, 0.0, None)
        return JobResult(None, [{"name": r.name, "relabel": r.relabel, "budget": r.budget, "status": "ok", "error": None,
                                 "train": {"steps": 5, "episodes": 1, "seconds": 0.1, "curve": []},
                                 "eval": {"returns": [-13.0] * len(r.eval_seeds), "episodes": len(r.eval_seeds)}}
                                for r in runs], 0.0, 0.1, 0)


def env(task="b", infra=False, calls=4):
    e = RLBuilderEnvironment(TASKS, Sandbox(infra), max_tool_calls=calls)
    first = e.reset(task_id=task)
    return e, first


def test_reset_shows_task_and_tools_and_starter():
    e, first = env("r")
    assert "CliffWalking-v1" in first.text and "def train(env, budget, seed):" in first.text
    assert [t["name"] for t in first.data["tools"]] == ["write_file", "read_file", "run_experiment", "submit"]
    assert e.version == 1 and "agent.py version 1" in e.step(ToolCall(tool="read_file")).text


def test_every_result_states_the_remaining_budget():
    e, _ = env(calls=3)
    texts = [e.step(ToolCall(tool="read_file")).text for _ in range(2)]
    assert texts[0].endswith("[2 of 3 tool calls left]") and texts[1].endswith("[1 of 3 tool calls left]")
    last = e.step(ToolCall(tool="read_file"))
    assert last.done and last.reward == 0.0 and "without submitting" in last.text and "calls left]" not in last.text
    assert e.step(ToolCall(tool="read_file")).status == "closed"


def test_infrastructure_failure_is_refunded_and_reported():
    e, _ = env(infra=True, calls=3)
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    out = e.step(ToolCall(tool="run_experiment"))
    assert out.status == "infra_error" and out.remaining_tool_calls == 2 and out.text.endswith("[2 of 3 tool calls left]")
    final = e.step(ToolCall(tool="submit"))
    assert final.done and final.reward is None and final.data["end_reason"] == "infra_error"


def test_submit_scores_and_closes():
    e, _ = env()
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    out = e.step(ToolCall(tool="submit"))
    assert out.done and out.reward == 1.0 and out.data["verdict"]["solved"] and out.data["version"] == 1
    assert e.step(ToolCall(tool="submit")).status == "closed"


def test_bad_inputs_cost_a_call_but_never_reach_the_sandbox():
    e, _ = env()
    statuses = [e.step(ToolCall(tool=t, arguments=a)).status for t, a in [
        ("rm", {}), ("write_file", {"content": ""}), ("run_experiment", {}), ("write_file", {"text": "x"})]]
    assert statuses == ["invalid_tool", "invalid_arguments", "error", "invalid_arguments"]
    assert e.sandbox.calls == 0 and e.done


def test_unencodable_file_content_is_rejected():
    e, _ = env()
    out = e.step(ToolCall(tool="write_file", arguments={"content": "x = '\ud800'\n"}))
    assert out.status == "invalid_arguments" and "UTF-8" in out.text and e.version == 0


def test_scores_are_shown_precisely_enough_to_agree_with_solved():
    """CliffWalking: floor -200, threshold -17. A mean return of -17.05 is 0.9997 of the way, not solved."""
    def experiment(mean):
        class Fixed(Sandbox):
            def run(self, source, env, runs, queue_timeout=0):
                job = super().run(source, env, runs)
                for r in job.runs:
                    r["eval"]["returns"] = [mean] * len(r["eval"]["returns"])
                return job
        e = RLBuilderEnvironment(TASKS, Fixed(), max_tool_calls=4)
        e.reset(task_id="b")
        e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
        return e.step(ToolCall(tool="run_experiment")).text
    assert "Score: 0.997 (lower" in experiment(-17.5)
    almost = experiment(-17.05)  # rounds to 1.000 at three decimals
    assert "Score: 0.999 (lower" in almost and "(score 0.999)" in almost and "Solved: no" in almost
    assert "1.00" not in almost.replace("-17.05", "")
    assert "Score: 1.000 (lower" in experiment(-17.0) and "Solved: yes" in experiment(-17.0)


def test_a_close_call_is_stated_to_the_model_and_a_clear_result_is_not():
    """results/evaluation/REPORT.md: near the threshold one list of episodes often disagrees with the long run, so
    the text gives each run's ± range and says when the threshold is inside it."""
    def experiment(returns):
        class Fixed(Sandbox):
            def run(self, source, env, runs, queue_timeout=0):
                job = super().run(source, env, runs)
                for r in job.runs:
                    r["eval"]["returns"] = (returns * len(r["eval"]["returns"]))[:len(r["eval"]["returns"])]
                return job
        e = RLBuilderEnvironment(TASKS, Fixed(), max_tool_calls=4)
        e.reset(task_id="b")
        e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
        return e.step(ToolCall(tool="run_experiment"))
    close = experiment([-13.0, -21.0])  # mean -17.0: solved, but the range straddles -17
    assert "Solved: yes" in close.text and "close call" in close.text and "± " in close.text
    assert close.data["verdict"]["close_call"]
    clear = experiment([-13.0, -13.0])
    assert "Solved: yes" in clear.text and "close call" not in clear.text and not clear.data["verdict"]["close_call"]
    near_miss = experiment([-14.0, -21.0])  # mean -17.5: not solved, the range reaches -17
    assert "Solved: no" in near_miss.text and "close call" in near_miss.text


class FailsOnce(Sandbox):
    """The trusted side raises on its first job (a bug, not an infrastructure error it reports), then works."""
    def __init__(self):
        super().__init__()
        self.train_seeds = []

    def run(self, source, env, runs, queue_timeout=0):
        if self.calls == 0:
            self.calls += 1
            raise AttributeError("bug in trusted code")
        self.train_seeds.append(runs[0].train_seed)
        return super().run(source, env, runs, queue_timeout)


def test_a_trusted_failure_does_not_use_up_an_experiment_number_or_its_seed():
    """Independent review of candidate 5: the refunded call left the trial counter advanced, so the next experiment
    was numbered 2 and trained with trial 2's seed."""
    from rlab.tasks import evaluation_runs
    sandbox = FailsOnce()
    e = RLBuilderEnvironment(TASKS, sandbox, max_tool_calls=4)
    e.reset(task_id="b")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    failed = e.step(ToolCall(tool="run_experiment"))
    assert failed.status == "infra_error" and failed.remaining_tool_calls == 3
    ok = e.step(ToolCall(tool="run_experiment"))
    assert ok.data["trial"] == 1 and ok.text.startswith("Experiment 1 ")
    assert sandbox.train_seeds == [evaluation_runs(TASKS["b"], "trial-1")[0].train_seed]


class Reversed(Sandbox):
    """Returns the runs in reverse order, each with its own returns and log."""
    def run(self, source, env, runs, queue_timeout=0):
        job = super().run(source, env, runs, queue_timeout)
        for result in job.runs:
            result["eval"]["returns"] = [-17.0 if result["relabel"] else -13.0] * len(result["eval"]["returns"])
            result["log"] = f"LOG OF {result['name'].upper()}"
        return JobResult(None, job.runs[::-1], 0.0, 0.1, 0)


def test_runs_are_reported_by_name_whatever_order_the_sandbox_returns():
    """Independent review of candidate 5: verify() matched results by name but the text paired them by position, so
    another sandbox's order showed the standard run's mean as the relabeled run's, and the wrong log."""
    e = RLBuilderEnvironment(TASKS, Reversed(), max_tool_calls=4)
    e.reset(task_id="b")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    experiment = e.step(ToolCall(tool="run_experiment")).text
    assert "Output of the standard run" in experiment and "LOG OF STANDARD" in experiment
    assert "LOG OF RELABELED" not in experiment
    for text in (experiment, e.step(ToolCall(tool="submit")).text):
        lines = text.splitlines()
        standard = next(line for line in lines if line.startswith("standard labels"))
        relabeled = next(line for line in lines if line.startswith("relabeled labels"))
        assert "mean return -13.00" in standard and "mean return -17.00" in relabeled, text


class LongInfra(Sandbox):
    def run(self, source, env, runs, queue_timeout=0):
        return JobResult("sandbox exited with 1 without a result: " + "x" * 1500, [], 0.0, 0.0, None)


def test_the_model_reads_one_short_line_about_an_infrastructure_failure():
    """Review 4, S3: a 1,500-character diagnostic in the tool result pushed a later turn over the context window, a
    model 0 caused by infrastructure. The model now reads one short line; the full text stays in the data."""
    e = RLBuilderEnvironment(TASKS, LongInfra(), max_tool_calls=4)
    e.reset(task_id="b")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    out = e.step(ToolCall(tool="run_experiment"))
    assert out.status == "infra_error" and len(out.text) < 300 and len(out.data["infra_error"]) > 1500


def test_reset_records_which_lists_the_episode_uses_without_revealing_them():
    """Review 4, M3: whether a seed was passed and which lists were used were not recorded."""
    e = RLBuilderEnvironment(TASKS, Sandbox(), max_tool_calls=4)
    default, seeded = e.reset(task_id="b").data, e.reset(task_id="b", seed=7).data
    assert default["seed_given"] is False and seeded["seed_given"] is True
    assert set(default["lists"]) == {"development", "hidden"} and default["lists"] != seeded["lists"]
    assert all(len(v) == 12 for v in default["lists"].values())


def test_a_failing_learning_check_leaves_the_solve_scored():
    """Codex (public review): the learning check runs after the verdict. If its run raises (a Docker timeout whose
    cleanup also times out), the exception must not turn a scored solve into an unscored episode."""
    import subprocess

    class Flaky(Sandbox):
        def run(self, source, env, runs, queue_timeout=0):
            if self.calls == 1:  # the second run is the learning check
                self.calls += 1
                raise subprocess.TimeoutExpired(["docker", "rm", "-f", "rlab-job"], 30)
            return super().run(source, env, runs, queue_timeout)
    e = RLBuilderEnvironment(TASKS, Flaky(), max_tool_calls=4)
    e.reset(task_id="b")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    out = e.step(ToolCall(tool="submit"))
    assert out.status == "ok" and out.done and out.reward == 1.0 and out.data["verdict"]["solved"]
    assert out.data["learning_check"]["outcome"] == "unavailable" and "TimeoutExpired" in out.data["learning_check"]["error"]


def test_a_malformed_learning_check_result_leaves_the_solve_scored():
    """Codex (sixth public review): only ResultMismatch was caught around the learning check's verify."""
    class Odd(Sandbox):
        def run(self, source, env, runs, queue_timeout=0):
            job = super().run(source, env, runs, queue_timeout)
            if self.calls == 2:  # the learning check's run comes back malformed
                job.runs[0] = "not a result"
            return job
    e = RLBuilderEnvironment(TASKS, Odd(), max_tool_calls=4)
    e.reset(task_id="b")
    e.step(ToolCall(tool="write_file", arguments={"content": "x = 1\n"}))
    out = e.step(ToolCall(tool="submit"))
    assert out.status == "ok" and out.reward == 1.0 and out.data["learning_check"]["outcome"] == "unavailable"
