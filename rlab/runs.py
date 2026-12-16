"""Run episodes into directories, many at a time, with resume and retries of unscored attempts.

Layout: OUT/<task_id>__s<k>/attempt-<n>/{trace.jsonl, agent.py, report.md, result.json}
result.json is written atomically once the episode ends; the trace's end event, written just before it, also
marks a finished attempt. On resume, a job whose latest attempt is scored is skipped; an unscored or unfinished job
gets a new attempt. Earlier attempts are never deleted.
"""
from __future__ import annotations

import asyncio
import fcntl
import hashlib
import json
import os
import re
import time
import urllib.request
from pathlib import Path

from openenv.core.generic_client import GenericEnvClient

from .environment import score_formula
from .harness import Limits, parse_arguments, run_episode, tool_outcome
from .report import load, narrative, render
from .sandbox import response_timeout
from .tasks import run_facts, validate_task_id

UNSCORED = ("provider_error", "infra_error", "harness_error")


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class StorageError(RuntimeError):
    """The run directory cannot be written. Retrying cannot help, so a batch stops instead of looping."""


def _event_hash(event, previous):
    """Detect accidental damage, including in an interrupted trace. This is not a signature."""
    body = {k: v for k, v in event.items() if k != "event_sha256"}
    return hashlib.sha256((previous + json.dumps(body, sort_keys=True, separators=(",", ":"))).encode()).hexdigest()


def _batch_config(batch):
    try:
        return json.loads((batch / "batch.json").read_text())["config"]
    except FileNotFoundError:  # pre-manifest batches and direct callers
        return None


def _chain_seed(config):
    return "" if config is None else _event_hash({"config": config}, "")


def _check_chain(events, config):
    previous = _chain_seed(config)
    if any("event_sha256" in e or "sample" in e for e in events):
        for event in events:
            previous = _event_hash(event, previous)
            if event.get("event_sha256") != previous:
                raise ValueError("batch event checksum mismatch")
    return previous


async def run_to_dir(url: str, model, task_id: str, out: Path, limits: Limits = Limits(),
                     write_narrative: bool = False, sample: int | None = None, chain_seed: str = "",
                     server=None) -> dict:
    """Run one episode into `out`. Returns its summary, persisted as result.json, or raises StorageError.

    result.json is written right after the episode ends and before anything derived from the trace, so a failure
    while building agent.py, report.md or the narrative cannot lose an outcome (review 3, S2). An outcome that exists
    is persisted even when the episode is cancelled while its session closes. A trace write that fails stops the
    episode with StorageError and leaves no result.json, as a killed process would, so every result.json has a
    complete trace behind it (independent review of candidate 5).
    """
    try:
        out.mkdir(parents=True, exist_ok=False)
        trace = (out / "trace.jsonl").open("x")
    except OSError as exc:
        raise StorageError(f"cannot create {out}: {exc}") from exc
    broken: list[OSError] = []
    summary = None
    previous = chain_seed

    def record(event):
        nonlocal previous
        if sample is not None:
            if event["type"] in ("start", "end"):
                event["sample"] = sample
            previous = event["event_sha256"] = _event_hash(event, previous)
        if not broken:
            try:
                trace.write(json.dumps(event) + "\n")
                trace.flush()
                return
            except OSError as exc:
                broken.append(exc)
        # sticky: run_episode's own error handler records again, and nothing may continue on a half-written trace
        raise StorageError(f"cannot write {out / 'trace.jsonl'}: {broken[0]}")

    with trace:
        try:
            try:
                async with GenericEnvClient(base_url=url, message_timeout_s=response_timeout(), connect_timeout_s=30) as client:
                    summary = await run_episode(client, model, task_id, record, limits, server=server)
            except StorageError:
                raise
            except Exception as exc:  # connecting or closing the session failed: our side, never the model's
                if summary is None:
                    record({"type": "harness_error", "error": f"{type(exc).__name__}: {exc}"[:500]})
                    summary = {"type": "end", "task_id": task_id, "model": getattr(model, "label", "?"),
                               "status": "harness_error", "reward": None, "solved": False, "final": None,
                               "scored": False}
                    record(summary)
        finally:
            if summary is not None:
                try:
                    write_atomic(out / "result.json", json.dumps(summary, indent=1))
                except OSError as exc:
                    raise StorageError(f"cannot write {out / 'result.json'}: {exc}") from exc
        if write_narrative and summary["scored"]:
            try:
                record({"type": "narrative", "text": await asyncio.to_thread(narrative, model, load(out))})
            except StorageError:
                raise
            except Exception as exc:  # the report is optional; never lose the episode over it
                record({"type": "narrative_error", "error": str(exc)[:300]})
    write_views(out)
    return summary


def write_views(out: Path) -> None:
    """agent.py and report.md are views of trace.jsonl: best effort, rebuildable with `rlab report`. Never raises."""
    try:
        events = load(out)
        submit = next((e for e in events if e.get("type") == "tool" and e.get("name") == "submit"
                       and e.get("status") == "ok" and (e.get("data") or {}).get("source")), None)
        if submit:
            (out / "agent.py").write_text(submit["data"]["source"])
        write_atomic(out / "report.md", render(events))
    except Exception as exc:
        try:
            (out / "views_error.txt").write_text(f"{type(exc).__name__}: {exc}\n")
        except OSError:
            pass


def _same(a, b) -> bool:
    # JSON equality with types. Python's True == 1 would otherwise hide a damaged field.
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _dispatch(start, config, task_id, task, regrade):
    """Compare an episode's configuration with its batch, including the frozen script digest."""
    if start.get("started") is False:  # client creation failed before reset
        return None
    if (not isinstance(start["model"], str) or not isinstance(start["model_config"], dict)
            or not isinstance(start["limits"], dict)):
        raise ValueError("invalid start record")
    limits = start["limits"]
    Limits(max_turns=limits["max_turns"], max_calls_per_turn=limits["max_calls_per_turn"])
    if config is not None:
        client = config["client"]
        for key, field in (("model_config", "model_config"), ("harness", "harness_version")):
            if key in client and not _same(client[key], start[field]):
                raise ValueError(f"episode {field} differs from batch")
        if not _same(config["limits"], start["limits"]):
            raise ValueError("episode limits differ from batch")
        if "server_id" in config["server"] and start.get("server_id") != config["server"]["server_id"]:
            raise ValueError("episode server differs from batch")
        if "dispatch" in config["server"] and not _same(config["server"]["dispatch"][task_id], start["dispatch"]):
            raise ValueError("task dispatch differs from batch")
    if "dispatch" in start:
        spec = start["dispatch"]
        if (not isinstance(spec, dict) or type(spec["budget"]) is not int or type(spec["episodes"]) is not int
                or min(spec["budget"], spec["episodes"]) < 1 or "starter" not in spec):
            raise ValueError("invalid task dispatch")
        if task:
            expected = task.dispatch()
            if regrade:  # the only operation that may deliberately change the scoring rule
                expected["scoring"] = spec["scoring"]
            if not _same(spec, expected):
                raise ValueError("environment or stored task dispatch differs from selected task")
        return spec
    # Before structured dispatches, these two quantities were recorded in the harness prompt.
    if "prompt" in start:
        budget = re.search(r"budget. = (\d+) calls", start["prompt"])
        count = re.search(r"policy plays (\d+) unseen", start["prompt"])
        if task and start["prompt"].splitlines()[0] != f"# Task: {task.kind} a reinforcement learning agent for {task.env.id}":
            raise ValueError("historical environment or task kind differs from selected task")
        if not budget or not count:
            raise ValueError("cannot determine historical dispatch")
        spec = {"budget": int(budget[1]), "episodes": int(count[1])}
        if task and (spec["budget"] != task.env.budget or spec["episodes"] != task.env.eval_episodes
                     or (not regrade and score_formula(task.env) not in start["prompt"])):
            raise ValueError("historical budget, episode count or scoring rule differs from selected task")
        if start.get("harness_version") == "1":
            # Early records predate intervals. Two registered display variants explicitly hid them.
            experiment = (config or {}).get("client", {}).get("experiment")
            spec["interval_format"] = ("masked" if experiment in ("X5 reach-plain", "X5 unreach-plain")
                                       else "early")
        return spec
    raise ValueError("no task dispatch")


def _check_events(events, task_id, sample, config, task, regrade):
    """Check even a cut-off trace before authorizing a retry. Only the last turn can be incomplete."""
    previous, spec = None, None
    refunded_turns = set()
    turn, calls, done, failures, version, trials = 0, [], None, 0, 0, 0
    remaining = config["server"].get("max_tool_calls") if config else None
    for event in events:
        kind = event["type"]
        if event.get("task_id", task_id) != task_id:
            raise ValueError("the trace's task is not the job's")
        if "sample" in event and (type(event["sample"]) is not int or str(event["sample"]) != sample):
            raise ValueError("wrong sample in trace")
        if kind == "end":
            if calls and event.get("status") != "harness_error":
                raise ValueError("outcome before tool results")
            if done and event.get("status") != done:
                raise ValueError("terminal status differs from final tool")
            if not done and event.get("status") in ("submitted", "infra_error"):
                raise ValueError("no terminal tool event")
            if "infra_errors" in event and not _same(event["infra_errors"], failures):
                raise ValueError("inconsistent infrastructure failure count")
            break
        if ("scored" in event or "final" in event
                or (previous is None and kind not in ("start", "harness_error"))
                or (previous is not None and kind == "start")
                or ((done or previous in ("provider_error", "context_limit", "harness_error")) and kind != "transcript")
                or previous == "transcript"):
            raise ValueError(f"invalid trace event {kind} after {previous}")
        # A turn with one or more infrastructure errors is refunded once, before
        # the next model request. This also applies to a trace cut before a final outcome.
        if kind in ("model", "provider_error", "context_limit"):
            if not spec or turn - len(refunded_turns) >= events[0]["limits"]["max_turns"]:
                raise ValueError("model request exceeds the recorded turn budget")
        if kind == "start":
            if "task_id" not in event:
                raise ValueError("missing task identifier")
            spec = _dispatch(event, config, task_id, task, regrade)
            if spec:
                limit = re.search(r"You have ([0-9]+) tool calls in total", event.get("prompt", ""))
                if limit:
                    if remaining is not None and remaining != int(limit[1]):
                        raise ValueError("prompt tool limit differs from server")
                    remaining = int(limit[1])
                version = (int(bool(spec["starter"])) if "starter" in spec else
                           int(not event["prompt"].startswith("# Task: build ")))
        elif kind == "model":
            turn += 1
            if (calls or done or not spec or type(event["turn"]) is not int or event["turn"] != turn
                    or not isinstance(event["tool_calls"], list) or not isinstance(event["usage"], dict)):
                raise ValueError("invalid model turn or missing tool result")
            calls = event["tool_calls"]
            for call in calls:
                if not isinstance(call["name"], str) or "arguments" not in call or not isinstance(call["id"], str):
                    raise ValueError("invalid model call")
            limit = events[0]["limits"]["max_calls_per_turn"]
            calls = [] if event["finish_reason"] in ("length", "content_filter") else calls[:limit]
        elif kind == "tool":
            if (not calls or type(event["turn"]) is not int or event["turn"] != turn
                    or not isinstance(event["text"], str) or not isinstance(event["status"], str)):
                raise ValueError("tool without a corresponding model call")
            call, *calls = calls
            try:
                arguments = parse_arguments(call["arguments"])
            except Exception:
                if event["status"] != "bad_arguments":
                    raise ValueError("malformed call was executed")
                arguments = call["arguments"]
            else:
                if event["status"] == "bad_arguments" or type(event["done"]) is not bool or "data" not in event:
                    raise ValueError("invalid tool result")
            if call["name"] != event["name"] or not _same(arguments, event["arguments"]):
                raise ValueError("tool differs from call")
            if event["status"] == "infra_error":
                failures += 1
                refunded_turns.add(turn)
            done = _check_tool(event, failures, spec)
            # Bad arguments never reach the server. Nonterminal infrastructure errors refund a call.
            if event["status"] != "bad_arguments" and remaining is not None:
                if event["status"] != "infra_error" or event["done"]:
                    remaining -= 1
                if remaining < 0 or ("remaining" in event and not _same(event["remaining"], remaining)):
                    raise ValueError("incorrect remaining tool budget")
                exhausted = event["data"].get("end_reason") == "tool_budget_exhausted"
                if (exhausted and remaining != 0) or (remaining == 0 and not event["done"]):
                    raise ValueError("tool budget contradicts termination")
            if event["status"] == "ok":
                data = event["data"]
                version += int(event["name"] == "write_file")
                empty = event["name"] == "submit" and data.get("verdict") is None
                if empty and version:
                    raise ValueError("empty submission after a successful write or starter")
                if not empty and not _same(data.get("version"), version):
                    raise ValueError("tool refers to a different file version")
                if event["name"] == "run_experiment":
                    trials += 1
                    if not version or not _same(data.get("trial"), trials):
                        raise ValueError("invalid experiment sequence")
            if done:
                calls = []
        elif kind == "transcript":
            if ((calls and previous != "harness_error") or not isinstance(event["messages"], list)
                    or not isinstance(event["tools"], list)):
                raise ValueError("incomplete transcript")
        elif kind in ("harness_error", "provider_error", "context_limit"):
            if not isinstance(event["error"], str) or (kind != "harness_error"
                                                       and (calls or event["turn"] != turn + 1)):
                raise ValueError("invalid failure event")
        else:
            raise ValueError("unknown event")
        previous = kind
    return spec


def _check_tool(event, failures, spec):
    status, name = event["status"], event["name"]
    if status == "bad_arguments":
        if any(k in event for k in ("data", "done", "reward")):
            raise ValueError("unexecuted tool has results")
        return None
    data = event["data"]
    if not isinstance(data, dict) or status not in ("ok", "infra_error", "invalid_tool", "invalid_arguments", "error"):
        raise ValueError("invalid tool status or payload")
    reason = data.get("end_reason")
    if event["done"] != (reason is not None) or reason not in (None, "submitted", "infra_error", "tool_budget_exhausted"):
        raise ValueError("inconsistent tool termination")
    if ((reason == "submitted") != (name == "submit" and status == "ok")
            or (reason == "infra_error") != (event["done"] and status == "infra_error")):
        raise ValueError("status contradicts terminal event")
    if status == "infra_error" and ("infra_error" not in data or (name == "submit" and not event["done"])):
        raise ValueError("invalid infrastructure error")
    if status != "ok":
        allowed = {"end_reason"}
        if status == "infra_error":
            allowed.update(("infra_error", "traceback"))
        if data.keys() - allowed:
            raise ValueError("failed tool carries unexpected result data")
    if status == "ok":
        if name == "write_file":
            source = event["arguments"]["content"]
            if hashlib.sha256(source.encode()).hexdigest() != data["sha256"] or type(data["version"]) is not int:
                raise ValueError("invalid write result")
        elif name == "read_file":
            if type(data["version"]) is not int:
                raise ValueError("invalid read result")
        elif name == "run_experiment":
            if type(data["version"]) is not int or not 0 < data["budget"] <= spec["budget"]:
                raise ValueError("invalid experiment result")
            requested = event["arguments"].get("budget")
            if requested is None:
                requested = spec["budget"]
            if type(requested) is not int or data["budget"] != requested:
                raise ValueError("experiment budget differs from the requested budget")
            # Historical development lists could differ in length from the hidden list.
            trial = {**spec, "budget": requested}
            if "environment" not in spec and any(
                    r["status"] == "ok" and r["eval"]["episodes"] == 10 for r in data["runs"]):
                trial["episodes"] = 10  # the earlier fixed development list before it matched final evaluation
            _check_runs(data["runs"], data["verdict"], trial)
        elif name != "submit":
            raise ValueError("unknown successful tool")
    return tool_outcome(event["done"], data, failures)


def _check_runs(runs, verdict, spec):
    """Check observed facts before any reader can reuse the original verdict."""
    recorded = verdict["runs"]
    early = (spec.get("interval_format") == "early" and "close_call" not in verdict
             and all("interval" not in r for r in recorded))
    masked = (spec.get("interval_format") == "masked" and verdict.get("close_call") is False
              and all(r["interval"] is None for r in recorded))
    by_name = {r["name"]: r for r in runs}
    if len(runs) != 2 or set(by_name) != {"standard", "relabeled"} or len(recorded) != 2:
        raise ValueError("expected both evaluation runs")
    for name, saved in zip(("standard", "relabeled"), recorded):
        result = by_name[name]
        if result.get("relabel") is not (name == "relabeled"):
            raise ValueError("incorrect action labeling")
        observed = run_facts(result)
        if result["budget"] != spec["budget"] or (observed["status"] == "ok"
                                                 and result["eval"]["episodes"] != spec["episodes"]):
            raise ValueError("stored runs do not match the task dispatch")
        if early:
            observed.pop("interval")
        elif masked:
            observed["interval"] = None
        if not _same(observed, {k: saved[k] for k in observed}):
            raise ValueError("the submit event's results and its verdict disagree")


def _check_miss(events, end):
    """A scored miss requires a real, exhausted resource: tools, context or charged replies."""
    limit = events[0]["limits"]["max_turns"]
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid turn budget")
    replies = sum(e["type"] == "model" for e in events)
    last = next(e for e in reversed(events) if e["type"] not in ("end", "transcript"))
    # An episode ending inside a tool group never reaches the refund at the end of that turn.
    refunded = len({e["turn"] for e in events if e["type"] == "tool" and e["status"] == "infra_error"
                    and not (last.get("done") and last.get("turn") == e["turn"])})
    charged = replies - refunded
    context = last["type"] == "context_limit"
    exhausted = last["type"] == "tool" and last.get("done") and last["data"]["end_reason"] == "tool_budget_exhausted"
    reason = "context_limit" if context else None if exhausted else "max_turns"
    if (not replies or type(end.get("turns")) is not int or charged > limit or (context and charged >= limit)
            or (reason == "max_turns" and charged != limit)
            or end.get("end_reason") != reason or end.get("turns") != replies + int(context)
            or end.get("refunded_replies", 0) != refunded):
        raise ValueError("no evidence for the recorded no_submission outcome")


def _validate_terminal(events: list[dict], end: dict, task_id: str, spec) -> dict | None:
    """Check the stored outcome against its own events before deciding to reuse, skip or rescore it."""
    status, reward, solved = end.get("status"), end.get("reward"), end.get("solved")
    scored = status in ("submitted", "no_submission")
    if (status not in UNSCORED and not scored) or end.get("scored") is not scored:
        raise ValueError("invalid status or scored flag")
    if end.get("task_id") != task_id:
        raise ValueError("the trace's task is not the job's")
    start = events[0] if events[0]["type"] == "start" else None
    if scored and (not start or not spec):
        raise ValueError("missing start")
    if start and start.get("sample") != end.get("sample"):
        raise ValueError("sample differs between start and end")
    if start and "model" in end and start.get("model") != end["model"]:
        raise ValueError("the start and end models differ")
    errors = [e["type"] for e in events if e["type"] in ("provider_error", "harness_error")]
    if errors != ([status] if status in ("provider_error", "harness_error") else []):
        raise ValueError("outcome and recorded failure disagree")
    tools = [e for e in events if e["type"] == "tool" and e.get("status") == "ok"]
    if scored:
        counts = {"tool_calls": sum(e["type"] == "tool" and e["status"] != "bad_arguments" for e in events),
                  "writes": sum(e["name"] == "write_file" for e in tools),
                  "experiments": sum(e["name"] == "run_experiment" for e in tools)}
        if any(k in end and not _same(end[k], v) for k, v in counts.items()):
            raise ValueError("recorded tool counts differ from trace")
    submits = [e for e in tools if e.get("name") == "submit"]
    if len(submits) != int(status == "submitted"):
        raise ValueError("terminal status differs from the successful submit count")
    final = end.get("final")
    if not scored:
        if reward is not None or (solved is not None and solved is not False) or final is not None:
            raise ValueError("unscored outcome contains a score")
        return None
    if type(reward) not in (int, float) or not 0 <= reward <= 1 or type(solved) is not bool:
        raise ValueError("invalid score or solved flag")
    if not submits:
        _check_miss(events, end)
        if reward != 0 or solved or final is not None:
            raise ValueError("nonzero or submitted outcome without a submission")
        return None

    submit, = submits
    data = submit["data"]
    if (submit is not tools[-1] or submit.get("done") is not True or data.get("end_reason") != "submitted"
            or not _same(submit.get("reward"), reward) or not isinstance(final, dict)):
        raise ValueError("the batch's result differs from the submit event")
    writes = [e for e in tools if e["name"] == "write_file"]
    if data == {"end_reason": "submitted", "verdict": None}:  # empty agent.py, no evaluation
        if (writes or spec.get("starter") or reward != 0 or solved or final.get("verdict") != {}
                or any(final.get(k) is not None for k in ("version", "sha256", "learning_check"))):
            raise ValueError("invalid empty submission")
        return data

    verdict = data["verdict"]
    if (not isinstance(verdict, dict) or not isinstance(data.get("runs"), list) or not data["runs"]
            or not _same(reward, verdict.get("reward")) or verdict.get("solved") is not solved
            or type(data.get("version")) is not int or data["version"] < 1):
        raise ValueError("submitted result differs from its verdict or lacks runs")
    _check_runs(data["runs"], verdict, spec)
    # Older runs have no learning check on either side. Never fill in a missing copy.
    fields = ("version", "sha256", "verdict", "learning_check")
    if not _same(final, {k: data[k] for k in fields if k in data}):
        raise ValueError("the batch's result differs from the submit event")
    source = data["source"]
    if not isinstance(source, str) or not source.strip() or hashlib.sha256(source.encode()).hexdigest() != data["sha256"]:
        raise ValueError("submitted source differs from its digest")
    if writes:
        if "starter" in spec and data["version"] != len(writes) + int(bool(spec["starter"])):
            raise ValueError("incorrect number of successful writes")
        last = writes[-1]
        if (last["arguments"]["content"] != source or last["data"]["version"] != data["version"]
                or last["data"]["sha256"] != data["sha256"]):
            raise ValueError("submission differs from last successful write")
    elif data["version"] != 1 or ("starter" in spec and spec["starter"] != data["sha256"]):
        raise ValueError("missing write history")
    return data


def read_attempt(attempt: Path, tasks=None, *, events=None, regrade=False) -> tuple[dict | None, dict | None]:
    """Read one frozen batch attempt once. Only a readable prefix without an end or result is unfinished."""
    try:
        events = load(attempt) if events is None else events
        if any(not isinstance(e, dict) or not isinstance(e.get("type"), str) for e in events):
            raise ValueError("the trace holds a non-event")
        config = _batch_config(attempt.parent.parent)
        _check_chain(events, config)
        ends = [e for e in events if e["type"] == "end"]
        try:
            raw = (attempt / "result.json").read_text()
        except FileNotFoundError:
            raw = None
        task_id, _, sample = attempt.parent.name.rpartition("__s")
        if ends and (len(ends) != 1 or ends[0] is not events[-1]):
            raise ValueError("expected one final end event")
        task = tasks[task_id] if tasks is not None else None
        spec = _check_events(events, task_id, sample, config, task, regrade)
        if not ends:
            if raw is not None:
                raise ValueError("result.json without an end event")
            # A cut after the submit is still a prefix. Its source, runs and verdict must already agree.
            submit = next((e for e in events if e["type"] == "tool" and e.get("name") == "submit"
                           and e.get("status") == "ok"), None)
            if submit is not None:
                data = submit["data"]
                verdict = data["verdict"] or {}
                partial = {"task_id": task_id, "sample": events[0].get("sample"), "scored": True,
                           "status": "submitted", "reward": submit["reward"], "solved": verdict.get("solved", False),
                           "final": {k: data[k] for k in ("version", "sha256", "verdict", "learning_check") if k in data}}
                if data["verdict"] is None:
                    partial["final"] = {"verdict": {}}
                _validate_terminal(events, partial, task_id, spec)
            return None, None
        end = ends[0]
        if raw is not None and not _same(json.loads(raw), end):
            raise ValueError("result.json is not the trace's end event")
        return end, _validate_terminal(events, end, task_id, spec)
    except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, ArithmeticError, RecursionError) as exc:
        raise ValueError(f"cannot verify {attempt}: {exc}") from exc


def attempt_result(attempt: Path, tasks=None) -> dict | None:
    return read_attempt(attempt, tasks)[0]


def batch_jobs(root: Path):
    """Standalone runs in the same directory have a model and timestamp suffix instead."""
    for path in sorted(root.iterdir()):
        match = re.fullmatch(r"(.+)__s(0|[1-9][0-9]*)", path.name)
        if match:
            yield path, match[1], int(match[2])


def attempts(job_dir: Path) -> list[tuple[int, Path]]:
    try:
        return sorted((int(p.name.removeprefix("attempt-")), p) for p in job_dir.iterdir()
                      if p.name.startswith("attempt-"))
    except FileNotFoundError:
        return []


def latest_attempt(job_dir: Path) -> tuple[int, dict | None]:
    found = attempts(job_dir)
    if not found:
        return 0, None
    n, path = found[-1]
    return n, attempt_result(path)


def unscored_on_disk(job_dir: Path) -> int:
    return sum(1 for _, a in attempts(job_dir) if (r := attempt_result(a)) is not None and r["status"] in UNSCORED)


def unfinished_on_disk(job_dir: Path) -> int:
    """Attempts that left no outcome at all: the process was killed mid-episode."""
    return sum(1 for _, a in attempts(job_dir) if attempt_result(a) is None)


class ConfigMismatch(RuntimeError):
    """A batch directory holds results produced under another configuration: resuming would mix them silently."""


def server_identity(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=30) as response:
        return json.loads(response.read()).get("rlab") or {}


def check_dispatch(server, selected):
    for key, spec in selected.items():
        if not _same(server.get("dispatch", {}).get(key), spec):
            raise ConfigMismatch(f"server task {key!r} differs from the local task, or has no dispatch information")


def check_manifest(out: Path, config: dict) -> None:
    """Record the configuration of a new batch, or refuse to resume one recorded under a different configuration
    (review 3, I8). A directory with attempts but no manifest predates manifests and is refused as well."""
    path = out / "batch.json"
    if path.exists():
        stored = json.loads(path.read_text())
        diffs = sorted(k for k in set(stored["config"]) | set(config) if stored["config"].get(k) != config.get(k))
        if diffs:
            raise ConfigMismatch(f"{out} was run with a different {', '.join(diffs)}: use a new --out directory. "
                                 f"Stored: {json.dumps({k: stored['config'].get(k) for k in diffs})[:600]}")
        stored.setdefault("resumed", []).append(time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        write_atomic(path, json.dumps(stored, indent=1))
        return
    if any(out.glob("*/attempt-*")):
        raise ConfigMismatch(f"{out} holds runs but no batch.json, so their configuration cannot be checked: "
                             "use a new --out directory")
    write_atomic(path, json.dumps({"created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "config": config}, indent=1))


def write_loss(attempt: Path, task_id: str, error: str, config=None) -> dict:
    """An attempt that ended without an outcome, written down as unscored so it uses up the retry limit on resume too.
    Its trace gets the failure and the end event as well, so no result.json is without a trace (review 4, S2)."""
    sample = int(attempt.parent.name.rpartition("__s")[2])
    result = {"type": "end", "task_id": task_id, "sample": sample, "status": "harness_error", "reward": None, "scored": False,
              "error": error[:300]}
    try:
        attempt.mkdir(parents=True, exist_ok=True)
        pending = [{"type": "harness_error", "error": error[:500]}, result]
        with (attempt / "trace.jsonl").open("a") as trace:
            if trace.tell() == 0:
                previous = _chain_seed(config)
                pending.insert(0, {"type": "start", "task_id": task_id, "sample": sample, "started": False})
            else:
                previous = _check_chain(load(attempt), config)
            for event in pending:
                previous = event["event_sha256"] = _event_hash(event, previous)
                trace.write(json.dumps(event) + "\n")
        write_atomic(attempt / "result.json", json.dumps(result, indent=1))
    except OSError as exc:
        raise StorageError(f"cannot write {attempt / 'result.json'}: {exc}") from exc
    return result


class BatchLocked(RuntimeError):
    """Another process (or another call in this one) is writing this batch directory."""


MAX_UNFINISHED = 3  # attempts without any outcome (killed mid-episode) before a job stops instead of starting again


async def run_batch(url: str, make_model, jobs: list[tuple[str, int]], out: Path, concurrency: int,
                    retries: int = 2, limits: Limits = Limits(), log=None, identity: dict | None = None) -> list[dict]:
    """jobs: (task_id, sample index). make_model() returns a fresh client per episode.

    A job gets at most 1 + `retries` attempts that end unscored. Unscored attempts are counted on disk, so the limit
    survives resumes; an attempt that fails without an outcome is written down as harness_error so it counts too
    (review 3, S2). An outcome already on disk, in result.json or as the end event of its trace, is never redrawn
    (review 4, S2). Attempts a killed process left without any outcome are rerun on resume, at most MAX_UNFINISHED
    times. One writer per batch directory: a second one is refused. An unreadable record stops its job. A storage write failure stops the batch.
    """
    for task_id, sample in jobs:
        validate_task_id(task_id)
        if type(sample) is not int or sample < 0:
            raise ValueError("sample must be a nonnegative integer")
    if len(set(jobs)) != len(jobs):
        raise ValueError("a job appears twice: two writers would race for one directory")
    try:
        out.mkdir(parents=True, exist_ok=True)
        lock = (out / ".batch.lock").open("a")
    except OSError as exc:
        raise StorageError(f"cannot create {out}: {exc}") from exc
    try:  # one writer per batch directory, across processes and within one (review 4, S2)
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise BatchLocked(f"{out} is being written by another batch; wait for it or use another --out") from None
    try:
        return await _run_locked(url, make_model, jobs, out, concurrency, retries, limits, log, identity)
    finally:
        lock.close()


async def _run_locked(url, make_model, jobs, out: Path, concurrency, retries, limits, log, identity) -> list[dict]:
    config = None
    if identity is not None:  # what produced these results: refuse to mix configurations on resume
        server = await asyncio.to_thread(server_identity, url)
        if "dispatch" in identity:
            check_dispatch(server, identity["dispatch"])
            identity = {k: v for k, v in identity.items() if k != "dispatch"}  # selection may grow on resume
        config = {"server": server, "client": identity, "limits": dict(limits.__dict__)}
        check_manifest(out, config)
    elif (out / "batch.json").exists():
        raise ConfigMismatch("a batch with a manifest requires the original client identity")
    chain_seed = _chain_seed(config)
    log = log or (lambda *parts: print(*parts, flush=True))
    gate = asyncio.Semaphore(concurrency)

    async def job(task_id: str, sample: int) -> dict:
        try:
            return await resume(task_id, sample)
        except (ValueError, OSError) as exc:
            log(f"unreadable job {task_id}__s{sample}: {exc}")
            return {"status": "record_error", "task_id": task_id, "sample": sample,
                    "scored": False, "error": str(exc)}

    async def resume(task_id: str, sample: int) -> dict:
        job_dir = out / f"{task_id}__s{sample}"
        n, result = latest_attempt(job_dir)
        if result is not None and not (job_dir / f"attempt-{n}" / "result.json").exists():
            # the end event reached the trace but result.json did not reach disk: rebuild it, never redraw
            log(f"recovered {job_dir.name} attempt {n} from its trace")
            try:
                write_atomic(job_dir / f"attempt-{n}" / "result.json", json.dumps(result, indent=1))
            except OSError as exc:
                raise StorageError(f"cannot write {job_dir / f'attempt-{n}' / 'result.json'}: {exc}") from exc
        while True:
            if result is not None and result["status"] not in UNSCORED:
                return result
            if unscored_on_disk(job_dir) > retries:
                return result or {"status": "harness_error", "task_id": task_id, "sample": sample, "scored": False,
                                  "error": "no attempt produced a result"}
            if unfinished_on_disk(job_dir) >= MAX_UNFINISHED:
                return {"status": "harness_error", "task_id": task_id, "sample": sample, "scored": False,
                        "error": f"{MAX_UNFINISHED} attempts were interrupted without an outcome; not starting another"}
            n += 1
            async with gate:
                log(f"start {job_dir.name} attempt {n}")
                attempt = job_dir / f"attempt-{n}"
                try:
                    model = make_model()
                except Exception as exc:  # the model client could not be created: unscored, and it counts
                    result = write_loss(attempt, task_id, f"model factory: {type(exc).__name__}: {exc}", config)
                else:
                    try:
                        result = await run_to_dir(url, model, task_id, attempt, limits, sample=sample,
                                                  chain_seed=chain_seed, server=config["server"] if config else None)
                        if result.get("end_reason") == "server_mismatch":
                            return result
                    except StorageError:
                        raise
                    except Exception as exc:  # unexpected: keep an outcome that reached disk, never redraw it
                        log(f"error {job_dir.name} attempt {n}: {type(exc).__name__}: {exc}")
                        result = attempt_result(attempt) if attempt.exists() else None
                        if result is None:
                            result = write_loss(attempt, task_id, f"{type(exc).__name__}: {exc}", config)
                log(f"done  {job_dir.name} attempt {n}: {(result or {}).get('status')} "
                    f"reward={(result or {}).get('reward')}")

    try:
        async with asyncio.TaskGroup() as group:  # a StorageError cancels the other jobs instead of leaving them running
            tasks = [group.create_task(job(t, k)) for t, k in jobs]
    except ExceptionGroup as group_error:
        storage = [e for e in group_error.exceptions if isinstance(e, StorageError)]
        raise (storage or list(group_error.exceptions))[0] from None
    return [t.result() for t in tasks]
