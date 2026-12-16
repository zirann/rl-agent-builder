"""Sandbox entrypoint. Runs as root holding only CAP_SETUID, CAP_SETGID and CAP_KILL.

Reads one job from stdin, runs each requested training run as two freshly exec'd processes
(trusted env server as UID 1000, untrusted learner as UID 65534) joined by a socketpair, and
prints exactly one JSON line to stdout. The learner never inherits this process's memory, so it
cannot see the evaluation seeds; it cannot signal or inspect the other processes either.
"""
import json
import os
import selectors
import signal
import socket
import subprocess
import sys
import time

ENV_UID, LEARNER_UID = 1000, 65534
CHILD_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp", "LANG": "C.UTF-8",
             "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
OOM_FILES = ("/sys/fs/cgroup/memory/memory.oom_control", "/sys/fs/cgroup/memory.events")  # cgroup v1, v2


def oom_kills():
    for path in OOM_FILES:
        try:
            with open(path) as f:
                return int(dict(line.split() for line in f).get("oom_kill", 0))
        except (OSError, ValueError):
            continue
    return None


def kill_uids(*uids):
    """SIGKILL every process owned by these UIDs, including detached grandchildren of a run."""
    for _ in range(5):
        found = False
        for pid in filter(str.isdigit, os.listdir("/proc")):
            try:
                with open(f"/proc/{pid}/status") as f:
                    fields = dict(line.split(":", 1) for line in f if ":" in line)
                uid, state = int(fields["Uid"].split()[0]), fields["State"].strip()
                if uid in uids and not state.startswith("Z"):  # zombies are already dead
                    os.kill(int(pid), signal.SIGKILL)
                    found = True
            except (OSError, KeyError, ValueError):
                pass
        if not found:
            return
        time.sleep(0.05)


def spawn(script, uid, fd, cwd, stderr):
    return subprocess.Popen(
        [sys.executable, "-IBu", f"/opt/rlab/{script}", str(fd)],
        user=uid, group=uid, extra_groups=[], pass_fds=(fd,), close_fds=True, cwd=cwd, env=CHILD_ENV,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr,
    )


def run_one(job, run):
    log_limit = job.get("log_limit", 6000)
    oom_before = oom_kills()
    server_end, learner_end = socket.socketpair()
    server = spawn("envserver.py", ENV_UID, server_end.fileno(), "/", subprocess.PIPE)
    learner = spawn("learner.py", LEARNER_UID, learner_end.fileno(), "/tmp", subprocess.STDOUT)
    server_end.close()
    learner_end.close()
    server.stdin.write(json.dumps({"env": job["env"], "relabel": run["relabel"], "budget": run["budget"],
                                   "train_seed": run["train_seed"], "eval_seeds": run["eval_seeds"]}).encode() + b"\n")
    server.stdin.close()
    learner.stdin.write(json.dumps({"source": job["source"], "budget": run["budget"],
                                    "seed": run["train_seed"]}).encode() + b"\n")
    learner.stdin.close()

    log, log_bytes, server_err = bytearray(), 0, bytearray()
    events, pending = [], b""
    phase, start = "startup", time.monotonic()
    # Start-up (interpreters, Gymnasium, environments, the learner's ready) has its own limit. The program's training
    # time starts only when the learner is about to compile agent.py, so a slow start never uses it up (review 4, S3).
    startup_limit = job.get("startup_seconds", 30)
    deadline = start + startup_limit
    timing = {}
    sel = selectors.DefaultSelector()
    sel.register(server.stdout, selectors.EVENT_READ, "events")
    sel.register(server.stderr, selectors.EVENT_READ, "server_err")
    sel.register(learner.stdout, selectors.EVENT_READ, "log")
    timed_out = False
    while sel.get_map():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timed_out = True
            break
        for key, _ in sel.select(timeout=min(remaining, 1.0)):
            data = os.read(key.fileobj.fileno(), 65536)
            if not data:
                sel.unregister(key.fileobj)
                continue
            if key.data == "log":
                log_bytes += len(data)
                log.extend(data[:max(0, log_limit - len(log))])
            elif key.data == "server_err":
                server_err.extend(data[:max(0, 4000 - len(server_err))])
            else:
                pending += data
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    event = json.loads(line)
                    events.append(event)
                    now = time.monotonic()
                    if event["event"] == "training_started":
                        phase, timing["startup"] = "train", round(now - start, 3)
                        deadline = now + run["train_seconds"]
                    elif event["event"] == "training_finished":
                        phase, timing["train"] = "eval", round(now - start - timing.get("startup", 0), 3)
                        deadline = now + run["eval_seconds"]
        if not any(k.data == "events" for k in sel.get_map().values()) and server.poll() is not None:
            break

    for proc in (learner, server):  # CAP_KILL lets root signal the unprivileged children
        if proc.poll() is None:
            proc.kill()
    learner_code, server_code = learner.wait(), server.wait()
    kill_uids(LEARNER_UID, ENV_UID)
    result = next((e for e in reversed(events) if e["event"] == "result"), None)
    out = {"name": run["name"], "relabel": run["relabel"], "budget": run["budget"],
           "seconds": round(time.monotonic() - start, 3), "timing": timing, "log": log.decode(errors="replace"),
           "log_truncated": log_bytes > len(log)}
    if timed_out and phase == "startup":  # agent.py never started: not the program's time (review of candidate 5)
        out.update(status="sandbox_error", error=f"the run did not start within {startup_limit} s")
    elif timed_out:
        limit = run["eval_seconds"] if phase == "eval" else run["train_seconds"]
        out.update(status="timeout", error=f"{phase} phase exceeded {limit} s")
    elif result is not None:
        out.update({k: v for k, v in result.items() if k != "event"})
    else:
        out.update(status="sandbox_error", error=f"env server exited with {server_code} without a result: "
                   + server_err.decode(errors="replace")[-1500:])
    oom = oom_kills()
    oom_killed = oom is not None and oom_before is not None and oom > oom_before
    if out.get("status") in ("learner_exit", "sandbox_error") and oom_killed and phase != "startup":
        # The kernel's OOM killer fired inside this container after agent.py started; only the submission allocates
        # freely. Before that, nothing of the submission's was in memory, so a kill then stays a sandbox_error.
        out.update(status="memory_limit", error="the run was killed for exceeding the memory limit")
    elif out.get("status") == "learner_exit":
        out["error"] = f"the learner process exited with code {learner_code} before finishing"
    return out


def main():
    job = json.loads(sys.stdin.readline())
    runs = [run_one(job, run) for run in job["runs"]]
    print(json.dumps({"runs": runs, "python": sys.version.split()[0]}), flush=True)


if __name__ == "__main__":
    main()
