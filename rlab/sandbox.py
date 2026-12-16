"""Host side of the sandbox: one fresh container per job, pinned to one CPU from a fixed pool.

A job runs the submission once per entry in `runs` (for example canonical and relabeled). The
container's supervisor returns one JSON line. Anything that prevents that line from arriving is an
infrastructure failure, reported separately so it is never scored as the model's fault.
"""
from __future__ import annotations

import json
import os
import queue
import random
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass

_ENTROPY = random.SystemRandom()
# candidate 7: start-up has its own limit and the training clock starts at ready; candidate 6 added ready.
# rlab-sandbox:3 ran candidate 6, :2 candidate 5, :1 candidates 2-4. RLAB_SANDBOX_IMAGE runs every component on
# another image, e.g. one just built from a clean clone.
DEFAULT_IMAGE = "rlab-sandbox:4"
IMAGE = os.environ.get("RLAB_SANDBOX_IMAGE", DEFAULT_IMAGE)
MAX_SOURCE_BYTES = 64_000
QUEUE_SECONDS = 900       # cumulative queue allowance for the submit and its optional diagnostic
CLEANUP_SECONDS = 30
STARTUP_SECONDS = 30      # container start
RUN_STARTUP_SECONDS = 30  # inside a run: interpreters, Gymnasium, environments, until agent.py is about to compile


def response_timeout():
    """Allow for both mappings of both passes, cleanup, and a 30-second message margin."""
    from .envs import ENVS
    compute = max(env.train_seconds + env.eval_seconds for env in ENVS.values())
    per_run = STARTUP_SECONDS + RUN_STARTUP_SECONDS + compute + CLEANUP_SECONDS
    return QUEUE_SECONDS + 4 * per_run + 30


def clean(value):
    """Replace lone surrogates and other unencodable characters in untrusted text (review-1, critical 3)."""
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, dict):
        return {clean(k): clean(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class Run:
    name: str
    relabel: bool
    budget: int
    train_seed: int
    eval_seeds: tuple[int, ...]
    train_seconds: float
    eval_seconds: float


@dataclass
class JobResult:
    infra_error: str | None      # set when the sandbox could not produce a result; runs is then empty
    runs: list[dict]
    queue_seconds: float
    seconds: float
    cpu: int | None


class Sandbox:
    def __init__(self, cpus=(0, 1, 2, 3), image=IMAGE, memory_mb=384, pids=64, docker="docker"):
        if not cpus:
            raise ValueError("the sandbox needs at least one CPU slot")
        self.image, self.memory_mb, self.pids, self.docker = image, memory_mb, pids, docker
        self._free: queue.Queue[int] = queue.Queue()
        for cpu in cpus:
            self._free.put(cpu)
        self.slots = len(cpus)

    def command(self, name: str, cpu: int) -> list[str]:
        return [
            # --init: tini is PID 1 and reaps orphaned grandchildren, so a killed process really disappears.
            self.docker, "run", "--rm", "-i", "--init", "--pull=never", "--name", name,
            "--label", "rlab.job=1", "--label", f"rlab.started={int(time.time())}",
            "--network=none", "--read-only", "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m",
            "--cap-drop=ALL", "--cap-add=SETUID", "--cap-add=SETGID", "--cap-add=KILL",
            "--security-opt=no-new-privileges", f"--pids-limit={self.pids}",
            f"--memory={self.memory_mb}m", f"--memory-swap={self.memory_mb}m", f"--cpuset-cpus={cpu}",
            "--ulimit", "core=0", "--ulimit", "nofile=256:256", "--log-driver=none", "--user=0:0",
            self.image,
        ]

    def run(self, source: str, env: dict, runs: list[Run], queue_timeout: float = QUEUE_SECONDS) -> JobResult:
        """Blocking. Safe to call from many threads; waits for a free CPU slot first."""
        if len(source.encode()) > MAX_SOURCE_BYTES:
            raise ValueError(f"source exceeds {MAX_SOURCE_BYTES} bytes")
        if not runs:
            raise ValueError("need at least one run")
        start = time.monotonic()
        try:
            cpu = self._free.get(timeout=queue_timeout)
        except queue.Empty:
            return JobResult("no sandbox slot became free", [], time.monotonic() - start, 0.0, None)
        waited = time.monotonic() - start
        results, error = [], None
        try:
            # One fresh container per run: the standard and relabeled runs share no files, processes or PIDs, so
            # code cannot learn in the second run which labeling it faces (review-1, critical 1). The order is drawn
            # from host entropy per job, so being first or second says nothing about the labeling either (review 3,
            # S1). Results come back in the dispatched order.
            order = list(range(len(runs)))
            _ENTROPY.shuffle(order)
            outputs: list = [None] * len(runs)
            for index in order:
                error, out = self._execute(source, env, [runs[index]], cpu)
                if error:
                    break
                outputs[index] = out
            if not error:
                results = [item for out in outputs for item in out]
        finally:
            self._free.put(cpu)
        return JobResult(error, results, round(waited, 3), round(time.monotonic() - start - waited, 3), cpu)

    def _execute(self, source, env, runs, cpu):
        name = f"rlab-{uuid.uuid4().hex[:12]}"
        job = {"source": source, "env": env, "runs": [asdict(r) for r in runs], "startup_seconds": RUN_STARTUP_SECONDS}
        limit = sum(RUN_STARTUP_SECONDS + r.train_seconds + r.eval_seconds for r in runs) + STARTUP_SECONDS
        try:
            proc = subprocess.run(self.command(name, cpu), input=json.dumps(job).encode(),
                                  capture_output=True, timeout=limit)
        except subprocess.TimeoutExpired:
            self.remove(name)
            return f"sandbox did not answer within {limit:.0f} s", []
        except OSError as exc:
            return f"cannot start docker: {exc}", []
        lines = proc.stdout.strip().splitlines()
        try:
            results = clean(json.loads(lines[-1])["runs"])
        except (IndexError, ValueError, KeyError, TypeError):
            results = None
        if results is not None:
            broken = [r for r in results if r.get("status") == "sandbox_error"]
            if broken:  # a trusted component failed: never charge the submission for it
                return f"sandbox component failed: {str(broken[0].get('error'))[-300:]}", []
            return None, results
        else:
            self.remove(name)
            stderr = proc.stderr.decode(errors="replace").strip()[-600:]
            return f"sandbox exited with {proc.returncode} without a result: {stderr}", []

    def remove(self, name: str) -> None:
        subprocess.run([self.docker, "rm", "-f", name], capture_output=True, timeout=CLEANUP_SECONDS)

    def remove_orphans(self, older_than_s: float = 0) -> list[str]:
        """Remove sandbox containers left behind by a crashed process (label-scoped, age-gated)."""
        out = subprocess.run([self.docker, "ps", "-a", "--filter", "label=rlab.job=1", "--format",
                              '{{.Names}} {{.Label "rlab.started"}}'], capture_output=True, text=True, timeout=30)
        removed = []
        for line in out.stdout.splitlines():
            name, _, started = line.partition(" ")
            if time.time() - int(started or 0) >= older_than_s:
                self.remove(name)
                removed.append(name)
        return removed
