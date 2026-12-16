"""Run episodes into directories, many at a time, with resume and retries of unscored attempts.

Layout: OUT/<task_id>__s<k>/attempt-<n>/{trace.jsonl, agent.py, report.md, result.json}
result.json is written atomically once the episode ends; the trace's end event, written just before it, also
marks a finished attempt. On resume, a job whose latest attempt is scored is skipped; an unscored or unfinished job
gets a new attempt. Earlier attempts are never deleted.
"""
from __future__ import annotations

import asyncio
import fcntl
import json
import os
import time
import urllib.request
from pathlib import Path

from openenv.core.generic_client import GenericEnvClient

from .harness import Limits, run_episode
from .report import load, narrative, render

UNSCORED = ("provider_error", "infra_error", "harness_error")


def write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


class StorageError(RuntimeError):
    """The run directory cannot be written. Retrying cannot help, so a batch stops instead of looping."""


async def run_to_dir(url: str, model, task_id: str, out: Path, limits: Limits = Limits(),
                     write_narrative: bool = False) -> dict:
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

    def record(event):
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
                async with GenericEnvClient(base_url=url, message_timeout_s=900, connect_timeout_s=30) as client:
                    summary = await run_episode(client, model, task_id, record, limits)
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


def attempt_result(attempt: Path) -> dict | None:
    """The outcome of one attempt: its result.json, or else the end event its trace closes with.

    The end event is written to the trace before result.json is renamed into place, so an interruption between the
    two leaves a complete outcome behind (review 4, S2: the old resume skipped it and drew the episode again). The
    trace counts only if it parses completely, ends with its end event (Codex: an end followed by later events is not
    the attempt's outcome), and that event belongs to this job's task.
    """
    result = attempt / "result.json"
    if result.exists():
        return json.loads(result.read_text())
    try:
        events = [json.loads(line) for line in (attempt / "trace.jsonl").read_text().splitlines() if line.strip()]
    except (OSError, ValueError):
        return None
    if not all(isinstance(e, dict) for e in events):  # e.g. a last line holding null (Codex, sixth public review)
        return None
    end = events[-1] if events and events[-1].get("type") == "end" else None  # the attempt's last word, nothing after
    task_id = attempt.parent.name.rpartition("__s")[0]
    if end is None or "scored" not in end or end.get("task_id") != task_id:
        return None
    return end


def attempts(job_dir: Path) -> list[tuple[int, Path]]:
    return sorted((int(p.name.split("-")[1]), p) for p in job_dir.glob("attempt-*"))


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


def write_loss(attempt: Path, task_id: str, error: str) -> dict:
    """An attempt that ended without an outcome, written down as unscored so it uses up the retry limit on resume too.
    Its trace gets the failure and the end event as well, so no result.json is without a trace (review 4, S2)."""
    result = {"type": "end", "task_id": task_id, "status": "harness_error", "reward": None, "scored": False,
              "error": error[:300]}
    try:
        attempt.mkdir(parents=True, exist_ok=True)
        with (attempt / "trace.jsonl").open("a") as trace:
            if trace.tell() == 0:
                trace.write(json.dumps({"type": "start", "task_id": task_id, "started": False}) + "\n")
            trace.write(json.dumps({"type": "harness_error", "error": error[:500]}) + "\n")
            trace.write(json.dumps(result) + "\n")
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
    times. One writer per batch directory: a second one is refused. A storage failure stops the whole batch.
    """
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
    if identity is not None:  # what produced these results: refuse to mix configurations on resume
        server = await asyncio.to_thread(server_identity, url)
        check_manifest(out, {"server": server, "client": identity, "limits": dict(limits.__dict__)})
    log = log or (lambda *parts: print(*parts, flush=True))
    gate = asyncio.Semaphore(concurrency)

    async def job(task_id: str, sample: int) -> dict:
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
                    result = write_loss(attempt, task_id, f"model factory: {type(exc).__name__}: {exc}")
                else:
                    try:
                        result = await run_to_dir(url, model, task_id, attempt, limits)
                    except StorageError:
                        raise
                    except Exception as exc:  # unexpected: keep an outcome that reached disk, never redraw it
                        log(f"error {job_dir.name} attempt {n}: {type(exc).__name__}: {exc}")
                        saved = attempt / "result.json"
                        result = (json.loads(saved.read_text()) if saved.exists()
                                  else write_loss(attempt, task_id, f"{type(exc).__name__}: {exc}"))
                log(f"done  {job_dir.name} attempt {n}: {(result or {}).get('status')} "
                    f"reward={(result or {}).get('reward')}")

    try:
        async with asyncio.TaskGroup() as group:  # a StorageError cancels the other jobs instead of leaving them running
            tasks = [group.create_task(job(t, k)) for t, k in jobs]
    except ExceptionGroup as group_error:
        storage = [e for e in group_error.exceptions if isinstance(e, StorageError)]
        raise (storage or list(group_error.exceptions))[0] from None
    return [t.result() for t in tasks]
