"""Untrusted half of one sandbox run. Runs as UID 65534 with numpy and the standard library only.

Loads agent.py, calls train(env, budget, seed) with a proxy that forwards every reset and step
to the trusted env server, then answers act() requests during the hidden evaluation. Nothing in
this process is trusted: the submission can tamper with all of it, so the server validates
everything it receives.
"""
import json
import operator
import socket
import sys
import traceback
import types

import numpy as np


class BudgetExhausted(RuntimeError):
    """Raised by env.step() once the training budget has been used."""


class EnvError(RuntimeError):
    """Raised by env.reset() or env.step() when a call breaks the environment's rules."""


class Discrete:
    def __init__(self, n, start=0):
        self.n, self.start, self.shape, self.dtype = n, start, (), np.int64
        self._rng = np.random.default_rng()

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return [seed]

    def sample(self):
        return int(self.start + self._rng.integers(self.n))

    def contains(self, x):
        try:
            x = operator.index(x)
        except TypeError:
            return False
        return self.start <= x < self.start + self.n

    def __repr__(self):
        return f"Discrete({self.n})" if self.start == 0 else f"Discrete({self.n}, start={self.start})"


class Box:
    def __init__(self, low, high, shape, dtype):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        self.low = np.asarray(low, dtype=self.dtype).reshape(self.shape)
        self.high = np.asarray(high, dtype=self.dtype).reshape(self.shape)
        self._rng = np.random.default_rng()

    def seed(self, seed=None):
        self._rng = np.random.default_rng(seed)
        return [seed]

    def sample(self):
        low = np.where(np.isfinite(self.low), self.low, -1.0)
        high = np.where(np.isfinite(self.high), self.high, 1.0)
        return self._rng.uniform(low, high).astype(self.dtype)

    def contains(self, x):
        x = np.asarray(x)
        return x.shape == self.shape and bool(np.all(x >= self.low) and np.all(x <= self.high))

    def __repr__(self):
        return f"Box({self.low.min()}, {self.high.max()}, {self.shape}, {self.dtype})"


def space(spec):
    if spec["type"] == "Discrete":
        return Discrete(spec["n"], spec["start"])
    return Box(spec["low"], spec["high"], spec["shape"], spec["dtype"])


class Link:
    def __init__(self, fd):
        sock = socket.socket(fileno=fd)
        self.rd, self.wr = sock.makefile("rb"), sock.makefile("wb", buffering=0)

    def send(self, *msg):
        self.wr.write(json.dumps(msg).encode() + b"\n")

    def recv(self):
        line = self.rd.readline()
        if not line:
            raise SystemExit(0)
        return json.loads(line)


def encode_action(action_space, action):
    if isinstance(action_space, Discrete):
        return operator.index(action)
    return np.asarray(action, dtype=np.float64).reshape(-1).tolist()


class Env:
    """The Gymnasium API the submission sees. Every call is executed by the trusted server."""

    def __init__(self, link, hello):
        self._link = link
        self.observation_space = space(hello["observation"])
        self.action_space = space(hello["action"])
        self.max_episode_steps = hello["max_episode_steps"]
        self.spec = types.SimpleNamespace(id=hello.get("id"), max_episode_steps=hello["max_episode_steps"])
        self.unwrapped = self
        self.metadata = {}

    def _obs(self, value):
        if isinstance(self.observation_space, Discrete):
            return int(value)
        return np.asarray(value, dtype=self.observation_space.dtype)

    def _reply(self):
        msg = self._link.recv()
        if msg[0] == "fail":
            raise (BudgetExhausted if msg[1] == "budget" else EnvError)(msg[2])
        return msg

    def reset(self, *, seed=None, options=None):
        self._link.send("reset", None if seed is None else operator.index(seed))
        return self._obs(self._reply()[1]), {}

    def step(self, action):
        try:
            encoded = encode_action(self.action_space, action)
        except (TypeError, ValueError) as exc:
            raise EnvError(f"invalid action {action!r}: {exc}") from None
        self._link.send("step", encoded)
        _, obs, reward, terminated, truncated = self._reply()
        return self._obs(obs), reward, terminated, truncated, {}

    def close(self):
        pass


def explain(exc, source):
    """Exception summary restricted to agent.py frames, with the offending source lines."""
    lines = source.splitlines()
    frames = [f for f in traceback.extract_tb(exc.__traceback__) if f.filename == "agent.py"]
    out = ["Traceback (agent.py frames only):"]
    for f in frames[-6:]:
        text = lines[f.lineno - 1].strip() if f.lineno and 0 < f.lineno <= len(lines) else ""
        out.append(f"  line {f.lineno}, in {f.name}: {text}")
    if isinstance(exc, SyntaxError) and exc.lineno:
        out.append(f"  line {exc.lineno}: {(exc.text or '').strip()}")
    out.append(f"{type(exc).__name__}: {str(exc)[:600]}")
    return "\n".join(out)


def main():
    link = Link(int(sys.argv[1]))
    init = json.loads(sys.stdin.readline())
    sys.stdin.close()
    try:
        with open("/proc/self/oom_score_adj", "w") as f:  # be the first victim of the memory limit
            f.write("1000")
    except OSError:
        pass
    hello = link.recv()[1]
    source = init["source"]
    phase = "train"
    link.send("ready")  # from here on, everything is agent.py's doing: a failure before this line is the sandbox's
    try:
        namespace = {"__name__": "agent", "__file__": "agent.py"}
        exec(compile(source, "agent.py", "exec"), namespace)
        train = namespace.get("train")
        if not callable(train):
            raise TypeError("agent.py must define train(env, budget, seed)")
        policy = train(Env(link, hello), init["budget"], init["seed"])
        act = getattr(policy, "act", None)
        if not callable(act):
            raise TypeError("train() must return an object with an act(observation) method")
        link.send("trained")
        phase = "act"
        action_space = space(hello["action"])
        obs_space = space(hello["observation"])
        while (msg := link.recv())[0] == "act":
            obs = int(msg[1]) if isinstance(obs_space, Discrete) else np.asarray(msg[1], dtype=obs_space.dtype)
            action = act(obs)
            try:
                encoded = encode_action(action_space, action)
            except (TypeError, ValueError) as exc:
                kind = "an integer" if isinstance(action_space, Discrete) else f"{action_space.shape} numbers"
                raise TypeError(f"act() returned {type(action).__name__} {str(action)[:60]!r}; an action must be "
                                f"{kind} for {action_space!r} ({exc})") from None
            link.send("action", encoded)
    except SystemExit:
        raise
    except BaseException as exc:  # report everything else, including KeyboardInterrupt from user code
        print(explain(exc, source), file=sys.stderr, flush=True)
        try:
            link.send("error", phase, explain(exc, source))
        except OSError:
            pass


if __name__ == "__main__":
    main()
