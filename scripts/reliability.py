"""E7: throughput vs sandbox slots, concurrent sessions, fault injection, kill-and-resume. Writes results/reliability/.

    .venv/bin/python -B scripts/reliability.py throughput
    .venv/bin/python -B scripts/reliability.py sessions
    .venv/bin/python -B scripts/reliability.py chaos
    .venv/bin/python -B scripts/reliability.py resume

All three use real Docker. The chaos test wraps the real sandbox and a scripted model with seeded fault
injection, so every disrupted episode has a known correct outcome: solved (reward 1.0) or unscored with a cause.
"""
import asyncio
import json
import os
import random
import secrets
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from rlab.cli import make_model
from rlab.models import ProviderError, Scripted
from rlab.runs import run_batch, run_to_dir
from rlab.sandbox import IMAGE, JobResult, Sandbox
from rlab.server import build_app, running
from rlab.tasks import evaluation_runs, load_tasks

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "reliability"
DEMO = ROOT / "demo" / "cliffwalking_scripted.json"
TASK = "cliffwalking-build"


def throughput(jobs=16, repeats=2):
    """Same program, fresh container per job; wall time to finish `jobs` jobs with 1, 2 and 4 slots."""
    tasks = load_tasks()
    task = tasks["cartpole-build"]
    source = (ROOT / "calibration" / "learners" / "cartpole_reinforce.py").read_text()
    runs = evaluation_runs(task, "trial-1", budget=50_000)
    rows = []
    for rep in range(repeats):
        for slots in ([1, 2, 4] if rep % 2 == 0 else [4, 2, 1]):
            sandbox = Sandbox(cpus=tuple(range(slots)))
            results, threads = [], []
            start = time.monotonic()
            for _ in range(jobs):
                t = threading.Thread(target=lambda: results.append(sandbox.run(source, task.env.sandbox_config(), runs)))
                t.start()
                threads.append(t)
            for t in threads:
                t.join()
            wall = time.monotonic() - start
            ok = sum(r.infra_error is None and all(x["status"] == "ok" for x in r.runs) for r in results)
            per_job = sorted(r.seconds for r in results)
            rows.append({"repeat": rep, "slots": slots, "jobs": jobs, "ok": ok, "wall_s": round(wall, 2),
                         "jobs_per_min": round(60 * jobs / wall, 2), "median_job_s": per_job[len(per_job) // 2],
                         "max_queue_s": max(r.queue_seconds for r in results)})
            print(rows[-1], flush=True)
    return rows


SESSION_PROGRAM = """
import sys
TAG, EXTRA = "tag-{k}", {k}


def train(env, budget, seed):
    # Learn what each action does by probing (so it works under both labelings), then spend EXTRA more steps, so
    # that every session trains a unique number of steps: 6 + EXTRA.
    effects = {{}}
    for a in range(4):
        env.reset(seed=seed)
        effects[a] = env.step(a)[:2]
    up = next(a for a, (s, r) in effects.items() if s == 24)
    right = next(a for a, (s, r) in effects.items() if r == -100)
    rest = [a for a in range(4) if a not in (up, right)]
    env.reset(seed=seed)
    env.step(up)
    down, left = (rest[0], rest[1]) if env.step(rest[0])[0] == 36 else (rest[1], rest[0])
    for _ in range(EXTRA):
        env.reset(seed=seed)
        env.step(left)
    print(TAG, file=sys.stderr, flush=True)
    plan = [left] * (5 + EXTRA) + [up] + [right] * 11 + [down]  # bump the wall 5 + EXTRA times, then the safe path

    class Policy:
        def __init__(self):
            self.i = len(plan)

        def act(self, obs):
            if self.i >= len(plan):  # the previous plan reached the goal: a new episode starts
                self.i = 0
            self.i += 1
            return plan[self.i - 1]
    return Policy()
"""


def session_expectation(k: int) -> dict:
    """What session k must see if it got its own file and its own results: return -(18 + k) in every evaluation
    episode, 6 + k training steps, its tag in both runs' logs, its own source hash."""
    import hashlib
    from rlab.envs import ENVS
    source = SESSION_PROGRAM.format(k=k)
    return {"sha256": hashlib.sha256(source.encode()).hexdigest(), "tag": f"tag-{k}", "steps": 6 + k,
            "return": -18.0 - k, "reward": ENVS["CliffWalking-v1"].normalize(-18.0 - k)}


def session_observation(attempt: Path) -> dict:
    """What one session's trace says it got, from the experiment and the submission."""
    from rlab.report import load
    events = [e for e in load(attempt) if e.get("type") == "tool"]
    runs = [r for e in events if e["name"] in ("run_experiment", "submit") for r in (e.get("data") or {}).get("runs", [])]
    submit = next((e for e in events if e["name"] == "submit"), {})
    return {"sha256": (submit.get("data") or {}).get("sha256"), "reward": submit.get("reward"),
            "logs": [r.get("log") or "" for r in runs], "steps": [(r.get("train") or {}).get("steps") for r in runs],
            "returns": [x for r in runs for x in (r.get("eval") or {}).get("returns", [])], "runs": len(runs)}


def session_mismatches(observed: dict, expected: dict) -> list[str]:
    bad = []
    if observed["sha256"] != expected["sha256"]:
        bad.append("source")
    if observed["runs"] != 4 or not all(expected["tag"] in log for log in observed["logs"]):
        bad.append("logs")
    if observed["steps"] != [expected["steps"]] * 4:
        bad.append("training steps")
    if not observed["returns"] or any(x != expected["return"] for x in observed["returns"]):
        bad.append("returns")
    if observed["reward"] is None or abs(observed["reward"] - expected["reward"]) > 1e-9:
        bad.append("reward")
    return bad


def sessions(n=32, slots=4):
    """n concurrent OpenEnv sessions through one server process that owns `slots` sandbox CPUs (review 3, I10).

    Session k writes its own program, runs one experiment and submits. Every observable is unique to k: the source
    hash, the tag in the logs, the training steps and the evaluation return. A session that received another
    session's file, log, steps or returns fails the comparison. The comparison is checked against itself: matching
    each session's observation to its neighbour's expectation (shift 1 and 2) must fail for every session.
    """
    tasks = load_tasks()
    out = OUT / f"sessions-{time.strftime('%Y%m%d-%H%M%S')}"
    scripts = [[("w", "write_file", {"content": SESSION_PROGRAM.format(k=k)}), ("e", "run_experiment", {}),
                ("s", "submit", {})] for k in range(n)]

    async def go():
        async with running(build_app(tasks, Sandbox(cpus=tuple(range(slots))), max_sessions=n)) as url:
            return await asyncio.gather(*(run_to_dir(url, Scripted(scripts[k]), TASK, out / f"{TASK}__s{k}" / "attempt-1")
                                          for k in range(n)))
    started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    start = time.monotonic()
    results = asyncio.run(go())
    wall = time.monotonic() - start
    observed = [session_observation(out / f"{TASK}__s{k}" / "attempt-1") for k in range(n)]
    expected = [session_expectation(k) for k in range(n)]
    mismatches = {k: session_mismatches(observed[k], expected[k]) for k in range(n)}
    shifted = {shift: sum(not session_mismatches(observed[k], expected[(k + shift) % n]) for k in range(n))
               for shift in (1, 2)}
    walls = sorted(r["wall_seconds"] for r in results)
    summary = {"started": started, "sessions": n, "slots": slots, "scored": sum(bool(r.get("scored")) for r in results),
               "matching_their_own_expectation": sum(not m for m in mismatches.values()),
               "mismatches": {k: m for k, m in mismatches.items() if m},
               "matching_a_shifted_expectation": shifted, "distinct_rewards": len({r.get("reward") for r in results}),
               "sandbox_jobs": sum(r["experiments"] + 1 for r in results), "wall_s": round(wall, 1),
               "episode_wall_s": {"min": walls[0], "median": walls[n // 2], "max": walls[-1]}, "dir": str(out)}
    print(summary, flush=True)
    return summary


class ChaosSandbox:
    """Delegates to the real sandbox; a seeded fraction of jobs fails as if Docker were down."""

    def __init__(self, inner, rate, seed):
        self.inner, self.rate, self.rng, self.lock, self.injected = inner, rate, random.Random(seed), threading.Lock(), 0

    def run(self, source, env, runs, queue_timeout=900):
        with self.lock:
            fail = self.rng.random() < self.rate
            self.injected += fail
        if fail:
            return JobResult("injected: docker unavailable", [], 0.0, 0.0, None)
        return self.inner.run(source, env, runs, queue_timeout)


class ChaosModel(Scripted):
    def __init__(self, steps, rate, rng, counter):
        super().__init__(steps, label="scripted-chaos")
        self.rate, self.rng, self.counter = rate, rng, counter

    def complete(self, messages, tools):
        if self.rng.random() < self.rate:
            self.counter["provider"] += 1
            raise ProviderError("injected: HTTP 503")
        return super().complete(messages, tools)


def chaos(episodes=24, infra_rate=0.15, provider_rate=0.1, retries=3, seed=7):
    tasks = load_tasks()
    steps = [tuple(s) for s in json.loads(DEMO.read_text())]
    sandbox = ChaosSandbox(Sandbox(cpus=(0, 1, 2, 3)), infra_rate, seed)
    rng, counter = random.Random(seed + 1), {"provider": 0}
    out = OUT / f"chaos-{time.strftime('%H%M%S')}"

    async def go():
        async with running(build_app(tasks, sandbox)) as url:
            return await run_batch(url, lambda: ChaosModel(list(steps), provider_rate, rng, counter),
                                   [(TASK, k) for k in range(episodes)], out, concurrency=8, retries=retries)
    start = time.monotonic()
    results = asyncio.run(go())
    attempts = sum(len(list((out / f"{TASK}__s{k}").glob("attempt-*"))) for k in range(episodes))
    wrong = [r for r in results if r.get("scored") and not (r.get("solved") and r.get("reward") == 1.0)]
    summary = {"episodes": episodes, "attempts": attempts, "injected_infra_jobs": sandbox.injected,
               "injected_provider_errors": counter["provider"], "final_scored": sum(bool(r.get("scored")) for r in results),
               "final_unscored": [r["status"] for r in results if not r.get("scored")],
               "scored_but_wrong": len(wrong), "wall_s": round(time.monotonic() - start, 1), "dir": str(out)}
    print(summary, flush=True)
    return summary


def resume(episodes=12, kill_after=25):
    """Kill a real `rlab batch` process mid-run with SIGKILL, rerun it, and check the accounting.

    Docker's event stream is recorded from before the kill until after the rerun, so each container that outlived
    the killed process can be followed to its end: `kill` then `die` means something removed it (`docker rm -f`), a
    `die` without `kill` means it finished on its own and `--rm` deleted it (review 3, I10: the old script only
    counted containers before and after). A resumable batch needs a fixed salt, so the run sets one.
    """
    out = OUT / f"resume-{time.strftime('%Y%m%d-%H%M%S')}"
    env = dict(os.environ, RLAB_SEED_SALT=secrets.token_hex(16))  # one salt for both processes: a process's own
    # random salt would differ in the rerun, which is then refused (I8); a short chosen one is refused outright
    env.pop("RLAB_PUBLIC_SALT", None)
    cmd = [sys.executable, "-B", "-m", "rlab.cli", "batch", "--task", TASK, "--samples", str(episodes),
           "--model", f"scripted:{DEMO}", "--concurrency", "4", "--slots", "2", "--out", str(out)]
    out.mkdir(parents=True, exist_ok=True)
    events_path = out / "docker-events.jsonl"  # a file, not a pipe: an unread pipe fills up and stalls the stream
    events_file = events_path.open("w")
    watch = subprocess.Popen(["docker", "events", "--filter", "label=rlab.job=1", "--format", "{{json .}}"],
                             stdout=events_file, text=True)
    first = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(kill_after)
    first.send_signal(signal.SIGKILL)
    first.wait()
    killed_at = time.time()
    survivors = subprocess.run(["docker", "ps", "-a", "--filter", "label=rlab.job=1", "--format", "{{.ID}}"],
                               capture_output=True, text=True).stdout.split()
    before = {p.name: sorted(a.name for a in p.glob("attempt-*")) for p in out.iterdir() if p.is_dir()}
    finished_before = {name for name in before if any((out / name / a / "result.json").exists() for a in before[name])}
    partial_before = {name for name in before if name not in finished_before}
    rerun_started = time.time()
    subprocess.run(cmd, cwd=ROOT, env=env, check=True, stdout=subprocess.DEVNULL)
    rerun_finished = time.time()
    time.sleep(3)
    watch.terminate()
    watch.wait(timeout=30)
    events_file.close()
    events = [json.loads(line) for line in events_path.read_text().splitlines() if line.startswith("{")]
    fates = {}
    for short in survivors:
        mine = [e for e in events if e.get("id", "").startswith(short) and e.get("time", 0) >= int(killed_at) - 1]
        actions = [e.get("Action") or e.get("status") for e in mine]
        died = next((e for e in mine if (e.get("Action") or e.get("status")) == "die"), None)
        # timeNano and time.time() share the wall clock; the old integer `time` gave 0.1 s to two deaths 0.68 s
        # apart (review 4, M2)
        died_at = died["timeNano"] / 1e9 if died and "timeNano" in died else (died or {}).get("time")
        fates[short] = {"actions": actions,
                        "removed_by": "docker rm -f (killed)" if "kill" in actions else
                                      ("exited on its own, then --rm" if died else "unknown"),
                        "exit_code": (died or {}).get("Actor", {}).get("Attributes", {}).get("exitCode"),
                        "seconds_after_kill": round(died_at - killed_at, 3) if died else None,
                        "before_rerun_started": died_at <= rerun_started if died else None}
    after = {p.name: sorted(a.name for a in p.glob("attempt-*")) for p in out.iterdir() if p.is_dir()}
    results = [json.loads((out / name / attempts[-1] / "result.json").read_text()) for name, attempts in after.items()]
    summary = {"commit": subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                        cwd=ROOT).stdout.strip(),
               "image_id": subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", IMAGE],
                                          capture_output=True, text=True).stdout.strip(),
               "killed_at": killed_at, "episodes": episodes, "killed_after_s": kill_after,
               "finished_before_kill": len(finished_before),
               "partial_before_kill": len(partial_before), "containers_alive_after_kill": len(survivors),
               "their_fate": fates, "rerun_seconds": round(rerun_finished - rerun_started, 1),
               "finished_rerun": sum(after[n] != before[n] for n in finished_before),
               "partial_attempts_kept": all((out / n / before[n][-1]).exists() for n in partial_before),
               "all_solved_after_resume": all(r.get("solved") for r in results) and len(results) == episodes,
               "leftover_containers": subprocess.run(["docker", "ps", "-aq", "--filter", "label=rlab.job=1"],
                                                     capture_output=True, text=True).stdout.split(), "dir": str(out)}
    print(summary, flush=True)
    return summary


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1]
    result = {"throughput": throughput, "sessions": sessions, "chaos": chaos, "resume": resume}[which]()
    (OUT / f"{which}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(result, indent=1))
