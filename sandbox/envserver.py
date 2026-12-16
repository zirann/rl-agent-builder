"""Trusted half of one sandbox run. Runs as UID 1000, the only user that can import Gymnasium.

It owns the training environment, the step budget, the hidden evaluation episodes and every
return that is reported. The learner process is untrusted: each message from it is parsed
strictly and validated before anything touches the environment.

Learner -> server (one JSON array per line on the socket):
    ["ready"] (after hello, just before agent.py is compiled; nothing untrusted has run before it)
    ["reset", seed|null] ["step", action] ["trained"] ["action", action] ["error", phase, text]
Server -> learner:
    ["hello", spaces] ["obs", obs] ["transition", obs, reward, terminated, truncated]
    ["fail", kind, message] ["act", obs] ["done"]
Server -> supervisor (stdout, one JSON object per line): progress events and the final result.
"""
import json
import socket
import sys
import time
import traceback

sys.path.insert(0, "/opt/trusted")
import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402

MAX_MESSAGE = 1 << 16
CURVE_POINTS = 40


def emit(**event):
    print(json.dumps(event), flush=True)


def reject_constant(name):
    raise ValueError(f"non-finite number {name}")


class Learner:
    """Line-delimited JSON over the socketpair. Oversized or malformed input ends the run."""

    def __init__(self, fd):
        sock = socket.socket(fileno=fd)
        self.rd, self.wr = sock.makefile("rb"), sock.makefile("wb", buffering=0)

    def send(self, *msg):
        data = json.dumps(msg).encode() + b"\n"
        try:
            self.wr.write(data)
        except OSError as exc:  # broken pipe or reset: the learner went away
            raise LearnerGone(str(exc)) from None

    def recv(self):
        try:
            line = self.rd.readline(MAX_MESSAGE + 1)
        except OSError as exc:
            raise LearnerGone(str(exc)) from None
        if not line:
            raise LearnerGone("the learner closed the connection")
        if len(line) > MAX_MESSAGE or not line.endswith(b"\n"):
            raise ProtocolError("message too long")
        try:
            msg = json.loads(line, parse_constant=reject_constant)
        except (ValueError, RecursionError):
            raise ProtocolError("malformed message") from None
        if not isinstance(msg, list) or not msg or not isinstance(msg[0], str):
            raise ProtocolError("expected a JSON array starting with a string")
        return msg


class ProtocolError(Exception):
    pass


class LearnerGone(Exception):
    """The learner side of the socket failed. Only link I/O raises this, so an OSError anywhere else in this trusted
    process (creating environments, reading files) stays a sandbox_error, never the program's 0 (review 3, S3)."""


def describe(space):
    if isinstance(space, gym.spaces.Discrete):
        return {"type": "Discrete", "n": int(space.n), "start": int(space.start)}
    if isinstance(space, gym.spaces.Box):
        return {"type": "Box", "shape": list(space.shape), "dtype": str(space.dtype),
                "low": space.low.tolist(), "high": space.high.tolist()}
    raise TypeError(f"unsupported space {space}")


def encode(space, obs):
    return int(obs) if isinstance(space, gym.spaces.Discrete) else np.asarray(obs).tolist()


def decode_action(space, value):
    """Return an action the environment can execute, or raise ValueError with a reason."""
    if isinstance(space, gym.spaces.Discrete):
        if type(value) is not int or not space.start <= value < space.start + space.n:
            raise ValueError(f"action must be an int in [{space.start}, {space.start + space.n - 1}], got {value!r}"[:200])
        return value
    try:
        array = np.asarray(value, dtype=np.float64).reshape(space.shape)
    except Exception:  # any malformed input is the learner's fault, e.g. OverflowError on 10**400 (review-1, critical 2)
        raise ValueError(f"action must be {space.shape} finite numbers, got {str(value)[:80]}") from None
    if not np.all(np.isfinite(array)):
        raise ValueError("action contains NaN or infinity")
    return np.clip(array, space.low, space.high).astype(space.dtype)


class Relabel(gym.ActionWrapper):
    """Hidden relabeling: reverse Discrete action order, mirror Box actions inside their bounds."""

    def action(self, action):
        space = self.env.action_space
        if isinstance(space, gym.spaces.Discrete):
            return space.start + space.n - 1 - (action - space.start)
        return (space.low + space.high - action).astype(space.dtype)


def make(cfg, relabel):
    env = gym.make(cfg["id"], max_episode_steps=cfg.get("max_episode_steps"), **cfg.get("kwargs", {}))
    return Relabel(env) if relabel else env


def curve(returns, ends):
    """Downsample per-episode training returns to at most CURVE_POINTS (end step, mean return) pairs."""
    if not returns:
        return []
    size = max(1, -(-len(returns) // CURVE_POINTS))
    return [[ends[min(i + size, len(ends)) - 1], round(float(np.mean(returns[i:i + size])), 3)]
            for i in range(0, len(returns), size)]


def train_phase(link, env, budget, train_seed, stats):
    needs_reset, first_reset, episode_return = True, True, 0.0
    while True:
        msg = link.recv()
        op = msg[0]
        if op == "trained":
            return "trained", stats, None
        if op == "error" and len(msg) == 3 and isinstance(msg[2], str):
            return "learner_error", stats, msg[2][:4000]
        if op == "reset" and len(msg) == 2:
            seed = msg[1]
            if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
                link.send("fail", "invalid_seed", "seed must be None or an int in [0, 2**63)")
                continue
            if seed is None and first_reset:
                seed = train_seed
            obs, _ = env.reset(seed=seed)
            first_reset, needs_reset, episode_return = False, False, 0.0
            stats["resets"] += 1
            link.send("obs", encode(env.observation_space, obs))
        elif op == "step" and len(msg) == 2:
            if needs_reset:
                link.send("fail", "reset_required", "call env.reset() before env.step() and after an episode ends")
                continue
            if stats["steps"] >= budget:
                stats["budget_hits"] += 1
                link.send("fail", "budget", f"training budget exhausted: env.step was already called {budget} times")
                continue
            try:
                action = decode_action(env.action_space, msg[1])
            except ValueError as exc:
                stats["invalid_actions"] += 1
                link.send("fail", "invalid_action", str(exc))
                continue
            obs, reward, terminated, truncated, _ = env.step(action)
            stats["steps"] += 1
            episode_return += float(reward)
            if terminated or truncated:
                stats["returns"].append(episode_return)
                stats["ends"].append(stats["steps"])
                needs_reset = True
            link.send("transition", encode(env.observation_space, obs), float(reward), bool(terminated), bool(truncated))
        else:
            raise ProtocolError(f"unexpected message {str(msg)[:80]}")


def eval_phase(link, env, seeds):
    returns = []
    for seed in seeds:
        obs, _ = env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            link.send("act", encode(env.observation_space, obs))
            msg = link.recv()
            if msg[0] == "error" and len(msg) == 3 and isinstance(msg[2], str):
                return "learner_error", returns, msg[2][:4000]
            if msg[0] != "action" or len(msg) != 2:
                raise ProtocolError("expected an action during evaluation")
            try:
                action = decode_action(env.action_space, msg[1])
            except ValueError as exc:
                return "invalid_action", returns, str(exc)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
            done = terminated or truncated
        returns.append(total)
    link.send("done")
    return "ok", returns, None


def train_summary(stats, seconds):
    return {"steps": stats["steps"], "resets": stats["resets"], "episodes": len(stats["returns"]),
            "seconds": round(seconds, 3), "curve": curve(stats["returns"], stats["ends"]),
            "last_returns": [round(r, 3) for r in stats["returns"][-10:]],
            "invalid_actions": stats["invalid_actions"], "budget_hits": stats["budget_hits"]}


def main():
    cfg = json.loads(sys.stdin.readline())
    sys.stdin.close()
    link = Learner(int(sys.argv[1]))
    result = {"status": "ok", "error": None}
    stats = dict(steps=0, resets=0, returns=[], ends=[], invalid_actions=0, budget_hits=0)
    t0 = t1 = time.monotonic()
    ready = False  # until the learner says it is about to compile agent.py, every failure is the sandbox's
    try:
        train_env = make(cfg["env"], cfg["relabel"])
        eval_env = make(cfg["env"], cfg["relabel"])
        link.send("hello", {"observation": describe(train_env.observation_space),
                            "action": describe(train_env.action_space),
                            "max_episode_steps": cfg["env"].get("max_episode_steps"), "id": cfg["env"]["id"]})
        if link.recv() != ["ready"]:
            raise ProtocolError("the learner did not report ready")
        ready = True
        emit(event="training_started")
        outcome, _, error = train_phase(link, train_env, cfg["budget"], cfg["train_seed"], stats)
        t1 = time.monotonic()
        if outcome == "learner_error":
            result.update(status="code_error", error=error)
        elif stats["steps"] == 0:
            result.update(status="no_training", error="train() returned without calling env.step()")
        else:
            emit(event="training_finished")
            status, returns, error = eval_phase(link, eval_env, cfg["eval_seeds"])
            result["eval"] = {"returns": [round(r, 4) for r in returns], "seconds": round(time.monotonic() - t1, 3),
                              "episodes": len(cfg["eval_seeds"])}
            result.update(status="code_error" if status == "learner_error" else status, error=error)
    except (LearnerGone, ProtocolError) as exc:
        if not ready:  # agent.py has not run: the learner's own start-up failed (independent review of candidate 5)
            result.update(status="sandbox_error", error=f"the learner failed before agent.py ran: {exc}")
        elif isinstance(exc, LearnerGone):  # the learner closed the socket or died: its fault, not ours
            result.update(status="learner_exit", error="the learner process exited unexpectedly")
        else:
            result.update(status="protocol_error", error=str(exc))
    except Exception:  # a bug on the trusted side: reported as sandbox_error, never scored
        result.update(status="sandbox_error", error=traceback.format_exc()[-1500:])
    result["train"] = train_summary(stats, (t1 if t1 > t0 else time.monotonic()) - t0)
    emit(event="result", **result)


if __name__ == "__main__":
    main()
