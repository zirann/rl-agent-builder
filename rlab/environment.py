"""The OpenEnv environment: one editing session per episode, four tools, a verified final reward.

The environment owns the task, the file, the tool budget and scoring. It does not know which model
or harness drives it; the harness reads the task prompt and tool schemas from the reset observation.
"""
from __future__ import annotations

import hashlib
import inspect
import json
import threading
import traceback
import uuid
from typing import Any

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import Action, Observation, State

from .evaluation import learning_check, list_checks
from .sandbox import MAX_SOURCE_BYTES, QUEUE_SECONDS, Sandbox
from .tasks import ResultMismatch, Task, evaluation_runs, verify

MAX_TOOL_CALLS = 20
LOG_CHARS = 1500
CLOSE_CALL = (" This is a close call: the threshold is inside the ± range of a run, so other evaluation episodes "
              "could give the other verdict. The ± range (about 95%) covers which episodes were drawn, not the "
              "training seed, which changes with every experiment.")

TOOLS = [
    {"name": "write_file", "description": "Replace agent.py with the given complete Python source.",
     "parameters": {"type": "object", "properties": {"content": {"type": "string", "description": "Full contents of agent.py"}},
                    "required": ["content"]}},
    {"name": "read_file", "description": "Show the current agent.py with line numbers.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "run_experiment",
     "description": ("Train agent.py from scratch and evaluate it on development episodes, once with standard action "
                     "labels and once with permuted labels. Returns training curves, returns, errors and logs. "
                     "The training seed changes on every call."),
     "parameters": {"type": "object", "properties": {"budget": {
         "type": "integer", "description": "Optional smaller training budget (env.step calls) for a quick check"}}}},
    {"name": "submit", "description": "Final scoring of agent.py on hidden evaluation episodes. Ends the task.",
     "parameters": {"type": "object", "properties": {}}},
]


class ToolCall(Action):
    tool: str
    arguments: dict[str, Any] = {}


class ToolResult(Observation):
    text: str = ""
    tool: str = ""
    status: str = ""
    data: dict[str, Any] = {}
    remaining_tool_calls: int = 0


def num(x: float) -> str:
    return f"({x})" if x < 0 else f"{x}"


def score_formula(spec) -> str:
    return f"Run score = (mean return - {num(spec.floor)}) / ({spec.solved} - {num(spec.floor)})"


def prompt(task: Task, max_tool_calls: int) -> str:
    spec = task.env
    parts = [
        f"# Task: {task.kind} a reinforcement learning agent for {spec.id}", "", spec.description, "",
        "## What to deliver",
        "Write `agent.py` defining `train(env, budget, seed)`, which learns by interacting with `env` and returns a "
        "policy: any object with `act(observation) -> action`.",
        "- `env` follows the Gymnasium API: `obs, info = env.reset(seed=None)` and "
        "`obs, reward, terminated, truncated, info = env.step(action)`. Reset before the first step and after every "
        "episode end. `env.action_space` / `env.observation_space` behave like Gymnasium's Discrete or Box "
        "(`.n`, `.shape`, `.low`, `.high`, `.sample()`).",
        f"- At most `budget` = {spec.budget} calls to `env.step` per training run; more raise `BudgetExhausted`. "
        f"Training must finish within {spec.train_seconds} s on one CPU core.",
        "- Only numpy and the Python standard library are importable (no gymnasium, torch or sklearn).",
        "- Use classic reinforcement learning (Sutton & Barto): tabular Q-learning or SARSA, Monte Carlo control, "
        "linear function approximation such as tile coding, SARSA(lambda), REINFORCE or actor-critic with linear features.",
        "", "## How you are scored",
        "After you submit, agent.py is trained from scratch twice with one fresh training seed: once with the standard "
        "action labels and once with the actions relabeled in a hidden way (the same relabeling during that run's training and "
        f"evaluation). Each trained policy plays {spec.eval_episodes} unseen episodes. {score_formula(spec)}, clipped to [0, 1]. Your score is the lower of the "
        "two runs. "
        f"The task is solved when both runs reach a mean return of at least {spec.solved}.",
        "", "## Tools",
        "write_file(content), read_file(), run_experiment(budget?) and submit(). "
        f"You have {max_tool_calls} tool calls in total; submit before they run out. "
        "Run experiments to test and tune before submitting.",
    ]
    if task.kind == "build":
        parts += ["", "agent.py is empty. Write it from scratch."]
    else:
        parts += ["", ("agent.py contains a learner that should solve this task but has a defect. Find and fix it."
                       if task.kind == "repair" else
                       "agent.py contains a learner that runs but does not reach the threshold. Improve it until it does."),
                  "Current agent.py:", "```python", task.starter.rstrip("\n"), "```"]
    if task.hint:
        parts += ["", task.hint]
    return "\n".join(parts)


def brief(error: str) -> str:
    """What the model reads about an infrastructure failure: one short line. The full diagnostic stays in the tool
    result's data and the trace, so a long one cannot crowd the model's context (review 4, S3)."""
    line = (error or "unknown").strip().splitlines()[0] if (error or "").strip() else "unknown"
    return line if len(line) <= 120 else line[:117] + "..."


def fingerprint(seeds) -> str:
    """Identifies an evaluation list in records without revealing its seeds."""
    return hashlib.sha256(json.dumps(list(seeds)).encode()).hexdigest()[:12]


def numbered(source: str) -> str:
    return "\n".join(f"{i:4d} | {line}" for i, line in enumerate(source.splitlines(), 1))


def shown(score: float) -> str:
    """A score to 3 decimals that never reads as 1.000 unless it is 1.0, which only a solved run reaches.

    Rounding showed Taxi returns of 6.2 against a threshold of 7.0 as "Score: 1.00 ... Solved: no" (review 2).
    """
    text = f"{score:.3f}"
    return "0.999" if text == "1.000" and score < 1.0 else text


def summarize_run(run: dict, score: dict) -> list[str]:
    train, ev = run.get("train") or {}, run.get("eval") or {}
    head = f"{run['name']} labels: status {run['status']}"
    if train:
        head += f" | {train['steps']} training steps, {train['episodes']} episodes, {train['seconds']:.1f} s"
    if score["mean_return"] is not None:
        half = f" ± {score['interval']:.2f}" if score.get("interval") is not None else ""
        head += (f" | eval mean return {score['mean_return']:.2f}{half} over {len(ev.get('returns') or [])} episodes "
                 f"(score {shown(score['score'])})")
    lines = [head]
    if train.get("curve"):
        points = train["curve"][:: max(1, len(train["curve"]) // 10)]
        lines.append("  training curve (step: mean episode return): " + ", ".join(f"{s}: {r:g}" for s, r in points))
    if run.get("error"):
        lines.append("  error: " + run["error"].replace("\n", "\n  "))
    return lines


def paired(job, verdict) -> list[tuple[dict, dict]]:
    """(sandbox result, verdict entry) per run, in dispatch order (standard first). verify() matched results to runs
    by name, so they are paired the same way here, whatever order the sandbox returned them in (review of
    candidate 5)."""
    results = {r["name"]: r for r in job.runs}
    return [(results[score["name"]], score) for score in verdict["runs"]]


class RLBuilderEnvironment(Environment):
    SUPPORTS_CONCURRENT_SESSIONS = True

    def __init__(self, tasks: dict[str, Task], sandbox: Sandbox, max_tool_calls: int = MAX_TOOL_CALLS,
                 salt: str | None = None, server_id: str | None = None):
        super().__init__()
        if type(max_tool_calls) is not int or max_tool_calls < 1:
            raise ValueError("max_tool_calls must be positive")
        self.server_id = server_id
        self.tasks, self.sandbox, self.max_tool_calls = tasks, sandbox, max_tool_calls
        self.salt = salt  # the salt its server certified; None: the process salt (rlab.tasks.PROCESS_SALT)
        self._lock = threading.Lock()
        self.task: Task | None = None
        self.episode_id, self.source, self.version, self.used, self.trials, self.done = "", "", 0, 0, 0, True
        self.episode_seed: int | None = None

    # OpenEnv API ---------------------------------------------------------------------------
    def reset(self, seed: int | None = None, episode_id: str | None = None, task_id: str | None = None,
              **kwargs) -> ToolResult:
        if task_id not in self.tasks:
            raise ValueError(f"unknown task_id {task_id!r}")
        episode_seed = None if seed is None else int(seed)  # varies the hidden episodes per episode (RL)
        refused = [r for r in list_checks(self.tasks[task_id], self.salt, episode_seed) if not r["reachable"]]
        if refused:  # every episode's lists, not only the default suite the CLI certifies (review of candidate 5)
            lists = "; ".join(f"{r['list']} episodes: optimal mean {r['optimal_mean']} < {r['threshold']}"
                              for r in refused)
            raise ValueError(f"{task_id}: not even the optimal policy passes the evaluation episodes of "
                             + (f"seed {episode_seed} ({lists}); reset with another seed" if episode_seed is not None
                                else f"this seed suite ({lists}); choose another RLAB_SEED_SALT")
                             + ". Lists are refused whole, never filtered.")
        with self._lock:
            self.task = self.tasks[task_id]
            self.episode_id = episode_id or uuid.uuid4().hex
            self.episode_seed = episode_seed
            self.source, self.version, self.used, self.trials, self.done = self.task.starter or "", 0, 0, 0, False
            if self.source:
                self.version = 1
            lists = {name: fingerprint(evaluation_runs(self.task, purpose, salt=self.salt, episode=episode_seed)[0].eval_seeds)
                     for name, purpose in (("development", "trial-1"), ("hidden", "final"))}
            return ToolResult(text=prompt(self.task, self.max_tool_calls), tool="reset", status="ready",
                              remaining_tool_calls=self.max_tool_calls,
                              data={"task_id": self.task.id, "env_id": self.task.env_id, "kind": self.task.kind,
                                    "split": self.task.split, "tools": TOOLS, "episode_id": self.episode_id,
                                    "dispatch": self.task.dispatch(), "server_id": self.server_id,
                                    "seed_given": episode_seed is not None, "lists": lists})

    @property
    def state(self) -> State:
        return State(episode_id=self.episode_id, step_count=self.used, task_id=self.task.id if self.task else None,
                     version=self.version, remaining_tool_calls=self.max_tool_calls - self.used, done=self.done)

    def step(self, action: ToolCall, timeout_s: float | None = None, **kwargs) -> ToolResult:
        with self._lock:  # one tool at a time per session, even if a client misbehaves
            if self.task is None or self.done:
                return self._result(action.tool, "closed", "The task is over. Call reset to start a new episode.")
            handler = {"write_file": self._write, "read_file": self._read,
                       "run_experiment": self._experiment, "submit": self._submit}.get(action.tool)
            self.used += 1
            if handler is None:
                out = self._result(action.tool, "invalid_tool", f"Unknown tool {action.tool!r}. "
                                   "Use write_file, read_file, run_experiment or submit.")
            else:
                try:  # only a call that does not fit the tool's signature is the model's argument error
                    bound = inspect.signature(handler).bind(**action.arguments)
                except TypeError as exc:
                    out = self._result(action.tool, "invalid_arguments", f"Invalid arguments for {action.tool}: {exc}")
                else:
                    try:
                        out = handler(*bound.args, **bound.kwargs)
                    except Exception as exc:  # a bug on the trusted side (review 3, S3): never the model's failure
                        out = self._trusted_failure(action.tool, exc)
            if not self.done and self.used >= self.max_tool_calls:
                self.done = True
                out.done, out.reward = True, 0.0
                out.text += f"\n\nYou used all {self.max_tool_calls} tool calls without submitting. Score: 0."
                out.data["end_reason"] = "tool_budget_exhausted"
            return out

    def _trusted_failure(self, tool: str, exc: Exception) -> ToolResult:
        """The environment itself failed while running a tool: the call is refunded and reported as an
        infrastructure error. A failure during submit, or one that left the episode closed, ends it unscored."""
        error = f"{type(exc).__name__}: {exc}"[:300]
        detail = {"infra_error": error, "traceback": traceback.format_exc()[-1500:]}
        if tool == "submit" or self.done:
            self.done = True
            return self._result(tool, "infra_error", f"The environment failed while running {tool} ({brief(error)}). "
                                "This is not your fault. This episode is unscored.", done=True, reward=None,
                                data={"end_reason": "infra_error", **detail})
        self.used -= 1
        return self._result(tool, "infra_error", f"The environment failed while running {tool} ({brief(error)}). "
                            "This is not your fault and the call was not counted. Try again.", data=detail)

    # Tools ---------------------------------------------------------------------------------
    def _result(self, tool, status, text, **fields) -> ToolResult:
        remaining = self.max_tool_calls - self.used
        if not self.done and remaining > 0:  # the model reads text, not fields: state the budget every time
            text += f"\n[{remaining} of {self.max_tool_calls} tool calls left]"
        return ToolResult(tool=tool, status=status, text=text, remaining_tool_calls=remaining, **fields)

    def _write(self, content: str) -> ToolResult:
        if not isinstance(content, str) or not content.strip():
            return self._result("write_file", "invalid_arguments", "content must be a non-empty string")
        try:
            content.encode()
        except UnicodeEncodeError:
            return self._result("write_file", "invalid_arguments", "content must be valid UTF-8 text")
        if len(content.encode()) > MAX_SOURCE_BYTES:
            return self._result("write_file", "invalid_arguments", f"agent.py must be at most {MAX_SOURCE_BYTES} bytes")
        self.source, self.version = content, self.version + 1
        digest = hashlib.sha256(content.encode()).hexdigest()
        return self._result("write_file", "ok", f"Saved agent.py version {self.version} ({len(content.splitlines())} "
                            f"lines). It has not been tested yet.", data={"version": self.version, "sha256": digest})

    def _read(self) -> ToolResult:
        if not self.source:
            return self._result("read_file", "ok", "agent.py is empty.", data={"version": self.version})
        return self._result("read_file", "ok", f"agent.py version {self.version}:\n{numbered(self.source)}",
                            data={"version": self.version})

    def _evaluate(self, purpose: str, budget: int | None):
        """Returns (job, verdict, error). error is set, and verdict None, when the sandbox could not produce a
        complete trusted result for the dispatched runs: an infrastructure failure, never the program's."""
        runs = evaluation_runs(self.task, purpose, budget, salt=self.salt, episode=self.episode_seed)
        job = self.sandbox.run(self.source, self.task.env.sandbox_config(), runs)
        if job.infra_error:
            return job, None, job.infra_error
        try:
            return job, verify(self.task.env, job.runs, runs), None
        except ResultMismatch as exc:
            return job, None, f"incomplete sandbox result: {exc}"

    def _experiment(self, budget: int | None = None) -> ToolResult:
        if not self.source:
            return self._result("run_experiment", "error", "agent.py is empty. Write it first.")
        limit = self.task.env.budget
        if budget is not None and (type(budget) is not int or not 1 <= budget <= limit):
            return self._result("run_experiment", "invalid_arguments", f"budget must be an integer in [1, {limit}]")
        trial = self.trials + 1  # counted once the experiment has a verdict, so a failure never skips a number or seed
        job, verdict, error = self._evaluate(f"trial-{trial}", budget)
        if verdict is None:
            self.used -= 1  # our failure, not the agent's: refund the call before reporting the budget
            return self._result("run_experiment", "infra_error", f"The experiment could not run (infrastructure error: "
                                f"{brief(error)}). This call was not counted. Try again.", data={"infra_error": error})
        self.trials = trial
        lines = [f"Experiment {self.trials} on agent.py version {self.version} "
                 f"(training budget {budget or limit} steps; development episodes):"]
        pairs = paired(job, verdict)
        for run, score in pairs:
            lines += summarize_run(run, score)
        lines.append(f"Score: {shown(verdict['reward'])} (lower of the two runs). Solved: "
                     f"{'yes' if verdict['solved'] else 'no'} (needs mean return >= {self.task.env.solved} in both)."
                     + (CLOSE_CALL if verdict.get("close_call") else ""))
        log = pairs[0][0].get("log") or ""  # the standard run, dispatched first
        if log.strip():
            lines.append(f"Output of the standard run (first {LOG_CHARS} chars):\n{log[:LOG_CHARS]}")
        return self._result("run_experiment", "ok", "\n".join(lines),
                            data={"version": self.version, "trial": self.trials, "budget": budget or limit,
                                  "verdict": verdict, "runs": job.runs, "seconds": job.seconds,
                                  "queue_seconds": job.queue_seconds})

    def _submit(self) -> ToolResult:
        self.done = True
        if not self.source:
            return self._result("submit", "ok", "agent.py is empty. Score: 0.", done=True, reward=0.0,
                                data={"end_reason": "submitted", "verdict": None})
        job, verdict, error = self._evaluate("final", None)
        if verdict is None:
            return self._result("submit", "infra_error", f"Final evaluation failed (infrastructure error: "
                                f"{brief(error)}). This episode is unscored.", done=True, reward=None,
                                data={"end_reason": "infra_error", "infra_error": error})
        lines = [f"Submitted agent.py version {self.version}. Final evaluation on hidden episodes:"]
        for run, score in paired(job, verdict):
            lines += summarize_run(run, score)[:1] + ([f"  error: {run['error'][:300]}"] if run.get("error") else [])
        lines.append(f"Final score: {shown(verdict['reward'])}. Solved: {'yes' if verdict['solved'] else 'no'}."
                     + (" (a close call: within the ± range of the threshold)" if verdict.get("close_call") else ""))
        # Beside the verdict, never inside it: does the solve depend on training? (rlab.evaluation.learning_check)
        learning = (learning_check(self.sandbox, self.task, self.source,
                                   evaluation_runs(self.task, "final", salt=self.salt, episode=self.episode_seed),
                                   queue_timeout=max(0.0, QUEUE_SECONDS - job.queue_seconds))
                    if verdict["solved"] else None)
        return self._result("submit", "ok", "\n".join(lines), done=True, reward=verdict["reward"],
                            data={"end_reason": "submitted", "version": self.version, "verdict": verdict,
                                  "learning_check": learning,
                                  "runs": job.runs, "seconds": job.seconds, "queue_seconds": job.queue_seconds,
                                  "sha256": hashlib.sha256(self.source.encode()).hexdigest(), "source": self.source})
