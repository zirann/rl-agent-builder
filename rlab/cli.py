"""Command line: rlab {tasks,serve,run,batch,check,report}."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from . import models
from .harness import HARNESS_VERSION, Limits
from .report import load, render
from .runs import run_batch, run_to_dir
from .sandbox import Sandbox
from .server import build_app, running, serve_forever
from .tasks import DEFAULT_TASKS, evaluation_runs, load_tasks, verify


def make_model(spec: str, temperature: float | None, max_tokens: int | None):
    if spec == "deepseek":
        model = models.deepseek(temperature)
    elif spec.startswith("openai:"):
        name, _, url = spec[len("openai:"):].partition("@")
        model = models.OpenAIChat(name, url, temperature=temperature, label=name.split("/")[-1])
    elif spec.startswith("scripted:"):
        steps = json.loads(Path(spec[len("scripted:"):]).read_text())
        model = models.Scripted([tuple(s) for s in steps], label="scripted")
    else:
        raise SystemExit(f"unknown model spec {spec!r}: use deepseek, openai:MODEL@URL or scripted:FILE.json")
    if max_tokens and hasattr(model, "max_tokens"):
        model.max_tokens = model.config["max_tokens"] = max_tokens
    return model


def certified(tasks: dict, log=print) -> dict:
    """Refuse a seed suite whose evaluation episodes the exactly optimal policy cannot pass (rlab.evaluation.certify).
    A random suite is redrawn whole, at most three times; a chosen salt is refused with the failing lists named."""
    from . import tasks as task_module
    from .evaluation import certify
    for redraw in range(4):
        report = certify(tasks)
        if report["ok"]:
            log(f"evaluation suite certified: {len(report['checked'])} episode lists reach the threshold under the "
                f"optimal policy" + (f"; not checkable (no model): {', '.join(report['not_checkable'])}"
                                     if report["not_checkable"] else "") + (f"; random salt redrawn {redraw}x" if redraw else ""))
            return report
        if not task_module.PROCESS_SALT.startswith("random-") or redraw == 3:
            break
        task_module.redraw_random_salt()
    failed = "; ".join(f"{f['task']} {f['list']} episodes: optimal mean {f['optimal_mean']} < {f['threshold']}"
                       for f in report["failures"])
    raise SystemExit(f"evaluation suite refused, no policy can be expected to pass it: {failed}. "
                     "Choose another RLAB_SEED_SALT.")


@asynccontextmanager
async def environment(args, tasks):
    if args.server:
        yield args.server
        return
    certified(tasks)
    sandbox = Sandbox(cpus=tuple(range(args.slots)))
    sandbox.remove_orphans(older_than_s=3600)
    async with running(build_app(tasks, sandbox, max_tool_calls=args.max_tool_calls)) as url:
        yield url


def cmd_tasks(args):
    for task in load_tasks(args.tasks).values():
        if args.split in (None, task.split):
            print(f"{task.id:40s} {task.split:5s} {task.kind:7s} {task.env_id}")


def cmd_serve(args):
    tasks = load_tasks(args.tasks)
    certified(tasks)
    sandbox = Sandbox(cpus=tuple(range(args.slots)))
    sandbox.remove_orphans(older_than_s=3600)
    app = build_app(tasks, sandbox, max_sessions=args.sessions, max_tool_calls=args.max_tool_calls)
    asyncio.run(serve_forever(app, args.host, args.port))


def adhoc_task(args, sandbox_factory=None):
    """A build task for a Gymnasium environment outside the dataset: the real-world use.

    Ad hoc environments live under their own "adhoc:" keys, so they never collide with the dataset's registry entries
    (review 3, I9: `--env-id CartPole-v1` failed with "already registered differently"). Before any model call, one
    tiny job checks that the sandbox image can create the environment: the host having it installed is not enough.
    """
    from .envs import adhoc_spec, register
    from .tasks import Task
    kwargs = json.loads(args.env_kwargs) if args.env_kwargs else {}
    spec = adhoc_spec(args.env_id, kwargs, args.solved, args.budget)
    key = "adhoc:" + args.env_id + "".join(f";{k}={v}" for k, v in sorted(kwargs.items()))
    register(key, spec)
    preflight(spec, (sandbox_factory or (lambda: Sandbox(cpus=(0,))))())
    task = Task("adhoc-" + key.removeprefix("adhoc:").replace(";", "-"), key, "build", "adhoc")
    from .evaluation import list_checks
    for row in list_checks(task):  # a known model: the threshold must be reachable on these episodes
        if not row["reachable"]:
            raise SystemExit(f"--solved {spec.solved} is above what the optimal policy reaches on the "
                             f"{row['list']} episodes ({row['optimal_mean']:.3f})")
    print(f"ad hoc environment {key}: floor {spec.floor} (measured), solved {spec.solved} ({spec.solved_source}), "
          f"budget {spec.budget} steps", flush=True)
    return task


PREFLIGHT = """
def train(env, budget, seed):
    env.reset(seed=seed)
    env.step(env.action_space.sample())
    class Policy:
        def act(self, obs):
            return env.action_space.sample()
    return Policy()
"""


def preflight(spec, sandbox) -> None:
    """Run one step and one evaluation episode in the sandbox; refuse environments the image cannot create."""
    from .sandbox import Run
    job = sandbox.run(PREFLIGHT, spec.sandbox_config(), [Run("standard", False, 10, 1, (1,), 30, 60)])
    if job.infra_error or not job.runs or job.runs[0].get("status") != "ok":
        detail = job.infra_error or (job.runs[0].get("error") if job.runs else "no result")
        raise SystemExit(f"{spec.id} cannot run in the sandbox image {getattr(sandbox, 'image', '?')}: "
                         f"{str(detail)[-400:]}")


def cmd_run(args):
    if bool(args.task) == bool(args.env_id):
        raise SystemExit("give exactly one of --task (from the dataset) or --env-id (any Gymnasium environment)")
    if args.env_id and args.server:
        raise SystemExit("--env-id registers the environment in this process; it cannot use an external --server")
    tasks = load_tasks(args.tasks)
    if args.env_id:
        task = adhoc_task(args)
        tasks = {task.id: task}
        args.task = task.id
    model = make_model(args.model, args.temperature, args.max_tokens)
    out = Path(args.out) / f"{args.task}__{model.label}__{time.strftime('%Y%m%d-%H%M%S')}"

    async def go():
        async with environment(args, tasks) as url:
            return await run_to_dir(url, model, args.task, out, Limits(max_turns=args.max_turns),
                                    write_narrative=not args.no_narrative)
    summary = asyncio.run(go())
    print((out / "report.md").read_text())
    print(f"run directory: {out}")
    return 0 if summary["scored"] else 2


def cmd_batch(args):
    tasks = load_tasks(args.tasks)
    selected = [t for t in tasks.values() if args.split in (None, t.split) and (not args.task or t.id in args.task)]
    jobs = [(t.id, k) for t in selected for k in range(args.samples)]
    print(f"{len(jobs)} episodes ({len(selected)} tasks x {args.samples} samples), concurrency {args.concurrency}")

    probe = make_model(args.model, args.temperature, args.max_tokens)
    identity = {"model": args.model, "model_config": probe.config,  # base URL and sampling; never the API key
                "harness": HARNESS_VERSION}  # the client's code: with --server, the server digest does not cover it

    async def go():
        async with environment(args, tasks) as url:
            return await run_batch(url, lambda: make_model(args.model, args.temperature, args.max_tokens), jobs,
                                   Path(args.out), args.concurrency, args.retries, Limits(max_turns=args.max_turns),
                                   identity=identity)
    results = asyncio.run(go())
    scored = [r for r in results if r.get("scored")]
    solved = sum(bool(r.get("solved")) for r in scored)
    print(f"finished: {len(scored)} scored, {len(results) - len(scored)} unscored, {solved} solved")


def cmd_check(args):
    task = load_tasks(args.tasks)[args.task]
    sandbox = Sandbox(cpus=tuple(range(args.slots)))
    runs = evaluation_runs(task, args.purpose)
    job = sandbox.run(Path(args.file).read_text(), task.env.sandbox_config(), runs)
    if job.infra_error:
        print(json.dumps({"infra_error": job.infra_error}))
        return 2
    print(json.dumps({"task": task.id, "purpose": args.purpose, **verify(task.env, job.runs, runs),
                      "seconds": job.seconds}, indent=1))


def cmd_summarize(args):
    from .metrics import collect, compare, grouped, markdown
    tasks = load_tasks(args.tasks)
    rows = collect(Path(args.batch_dir))
    groups = grouped(rows, tasks)
    out = {"batch": args.batch_dir, "groups": groups}
    text = markdown(args.name or Path(args.batch_dir).name, groups)
    if args.compare:
        out["paired_vs"] = {"base": args.compare, **compare(collect(Path(args.compare)), rows)}
        p = out["paired_vs"]
        text += (f"\nPaired with {args.compare}: {p['pairs']} pairs over {p['tasks']} tasks; solved only in base "
                 f"{p['solved_base_only']}, only here {p['solved_new_only']}, both {p['solved_both']}, neither "
                 f"{p['solved_neither']}.")
        if "reward_diff" in p:
            d = p["reward_diff"]
            text += f" Mean reward difference (here - base) {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}].\n"
    Path(args.batch_dir, "summary.json").write_text(json.dumps(out, indent=1))
    Path(args.batch_dir, "summary.md").write_text(text)
    print(text)


def cmd_export_sft(args):
    from .distill import export
    stats = export([Path(d) for d in args.batch_dirs], load_tasks(args.tasks), Path(args.out), args.min_reward)
    print(json.dumps({k: v for k, v in stats.items() if k != "sources"}, indent=1))


def cmd_report(args):
    for run_dir in args.run_dirs:
        Path(run_dir, "report.md").write_text(render(load(Path(run_dir))))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rlab", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p, server=True):
        p.add_argument("--tasks", default=str(DEFAULT_TASKS), help="task dataset (JSON lines)")
        if server:
            p.add_argument("--server", help="URL of a running `rlab serve`; default: start one in-process")
            p.add_argument("--slots", type=int, default=4, help="sandbox CPU slots for an in-process server")
            p.add_argument("--max-tool-calls", type=int, default=20)

    def modelopts(p):
        p.add_argument("--model", required=True, help="deepseek | openai:MODEL@URL | scripted:FILE.json")
        p.add_argument("--temperature", type=float)
        p.add_argument("--max-tokens", type=int)
        p.add_argument("--max-turns", type=int, default=30)
        p.add_argument("--out", default="runs")

    p = sub.add_parser("tasks", help="list tasks")
    common(p, server=False)
    p.add_argument("--split")
    p.set_defaults(func=cmd_tasks)

    p = sub.add_parser("serve", help="run the OpenEnv server")
    common(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sessions", type=int, default=64)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("run", help="run one episode and write its report")
    common(p)
    modelopts(p)
    p.add_argument("--task", help="task id from the dataset")
    p.add_argument("--env-id", help="instead of --task: any installed Gymnasium environment (build task)")
    p.add_argument("--env-kwargs", help="JSON keyword arguments for gymnasium.make, with --env-id")
    p.add_argument("--solved", type=float, help="with --env-id: mean return that counts as solved")
    p.add_argument("--budget", type=int, default=50_000, help="with --env-id: training env.step calls per run")
    p.add_argument("--no-narrative", action="store_true", help="skip the model-written experiment report")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("batch", help="run many episodes concurrently, resumable")
    common(p)
    modelopts(p)
    p.add_argument("--split")
    p.add_argument("--task", action="append", help="restrict to these task ids (repeatable)")
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--retries", type=int, default=2, help="extra attempts for unscored episodes")
    p.set_defaults(func=cmd_batch)

    p = sub.add_parser("check", help="score a file with the trusted verifier (no model)")
    common(p, server=False)
    p.add_argument("file")
    p.add_argument("--task", required=True)
    p.add_argument("--purpose", default="final", help="final (hidden episodes) or trial-N")
    p.add_argument("--slots", type=int, default=1)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("summarize", help="batch statistics with confidence intervals (writes summary.md/json)")
    common(p, server=False)
    p.add_argument("batch_dir")
    p.add_argument("--compare", help="a baseline batch directory for a paired comparison")
    p.add_argument("--name")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("export-sft", help="solved train-split teacher episodes -> chat-format JSONL")
    common(p, server=False)
    p.add_argument("batch_dirs", nargs="+")
    p.add_argument("--out", required=True)
    p.add_argument("--min-reward", type=float, default=1.0)
    p.set_defaults(func=cmd_export_sft)

    p = sub.add_parser("report", help="rebuild report.md from trace.jsonl")
    p.add_argument("run_dirs", nargs="+")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
