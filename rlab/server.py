"""Serve the environment over OpenEnv's WebSocket protocol (one session = one episode)."""
from __future__ import annotations

import asyncio
import hashlib
import json
import socket
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path

from hypercorn.asyncio import serve
from hypercorn.config import Config
from openenv.core.env_server.http_server import create_app

from .environment import MAX_TOOL_CALLS, RLBuilderEnvironment, ToolCall, ToolResult
from .evaluation import certify_suite
from .sandbox import Sandbox
from .tasks import Task, suite_identity, tasks_digest


def code_digest() -> str:
    """Fingerprint of the scoring code: every rlab and sandbox source file, independent of git."""
    root = Path(__file__).resolve().parent.parent
    digest = hashlib.sha256()
    for path in sorted([*root.glob("rlab/*.py"), *root.glob("sandbox/*.py"), root / "sandbox" / "Dockerfile"]):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()[:16]


def identity(tasks: dict[str, Task], sandbox, max_tool_calls: int, salt: str | None = None,
             source: str | None = None) -> dict:
    """What a batch records and must match to resume (review 3, I8): code, sandbox image, tasks, budget, seed suite."""
    image = getattr(sandbox, "image", None)
    image_id = None
    if image:
        try:
            out = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image], capture_output=True,
                                 text=True, timeout=30)
            image_id = out.stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            image_id = None
    return {"code": code_digest(), "image": image, "image_id": image_id, "tasks": tasks_digest(tasks),
            "dispatch": {k: t.dispatch() for k, t in tasks.items()},
            "max_tool_calls": max_tool_calls, "suite": suite_identity(salt, source)}


def build_app(tasks: dict[str, Task], sandbox: Sandbox, max_sessions: int = 64, max_tool_calls: int = MAX_TOOL_CALLS,
              log=print):
    """The only way to build a server, so every server certifies its seed suite first (review 4, I2). The identity
    on /health describes the salt certification settled on, which every episode of this server then uses."""
    from . import tasks as task_module
    if any(type(n) is not int or n <= 0 for n in (max_sessions, max_tool_calls)):
        raise ValueError("session and tool budgets must be positive integers")
    salt, _ = certify_suite(tasks, log)
    info = identity(tasks, sandbox, max_tool_calls, salt, task_module.SALT_SOURCE)
    # Bind each WebSocket reset to the certified configuration, even across a server restart.
    server_id = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
    info["server_id"] = server_id
    app = create_app(lambda: RLBuilderEnvironment(tasks, sandbox, max_tool_calls, salt=salt, server_id=server_id),
                     ToolCall, ToolResult, max_concurrent_envs=max_sessions)
    health = json.dumps({"status": "healthy", "rlab": info}).encode()

    async def guarded(scope, receive, send):
        """Expose only the session WebSocket and a health check; OpenEnv's stateless HTTP step is disabled."""
        if scope["type"] == "http" and scope["path"] == "/health":
            await send({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": health})
            return
        if scope["type"] == "http":
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b""})
            return
        if scope["type"] == "websocket" and scope["path"] != "/ws":
            await send({"type": "websocket.close", "code": 1008})
            return
        await app(scope, receive, send)

    return guarded


def _config(sock: socket.socket) -> Config:
    config = Config()
    config.bind = [f"fd://{sock.dup().detach()}"]  # hypercorn closes the fd it is given
    config.websocket_max_message_size = 1 << 20
    config.loglevel = "WARNING"
    config.graceful_timeout = 5
    return config


@asynccontextmanager
async def running(app, host: str = "127.0.0.1", port: int = 0):
    """Run the app in the current event loop; yields its base URL."""
    stop = asyncio.Event()
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        sock.listen(256)
        task = asyncio.create_task(serve(app, _config(sock), shutdown_trigger=stop.wait))
        try:
            yield f"http://{host}:{sock.getsockname()[1]}"
        finally:
            stop.set()
            await asyncio.wait_for(task, 30)


async def serve_forever(app, host: str, port: int) -> None:
    async with running(app, host, port) as url:
        print(f"rlab environment server listening on {url} (WebSocket /ws)", flush=True)
        await asyncio.Event().wait()
