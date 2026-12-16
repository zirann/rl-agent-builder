"""Distillation data: verified teacher trajectories -> chat-format training examples.

Selection is rejection sampling on the environment's own reward: keep episodes on train-split tasks
whose final submission was solved. Each kept episode becomes one example holding the exact messages
the teacher saw and produced (system, task, assistant turns with tool calls, tool results), cut after
the submitting assistant turn. Any test-split episode in the inputs is an error, not a skip.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .metrics import collect
from .report import load
from .runs import read_attempt
from .harness import FILTERED, NO_TOOL, TRUNCATED, sendable
from .models import Reply, ToolCallRequest


def checked_transcript(row, tasks):
    """Reconstruct the training conversation from this same read of the adopted episode."""
    path = Path(row["dir"])
    events = load(path)
    end, _ = read_attempt(path, tasks, events=events)
    if not end or not end.get("solved") or any(row.get(k) != v for k, v in end.items()):
        raise ValueError(f"{path}: episode changed during export")
    start = events[0]
    messages = [{"role": "system", "content": start["system"]}, {"role": "user", "content": start["prompt"]}]
    limit = start["limits"]["max_calls_per_turn"]
    for event in events:
        if event["type"] == "model":
            calls = [ToolCallRequest(**call) for call in event["tool_calls"]]
            reason = event["finish_reason"]
            reply = Reply(event["content"], calls, reason, event["served_model"], event["seconds"])
            messages.append(sendable(reply))
            feedback = {"length": TRUNCATED, "content_filter": FILTERED}.get(reason)
            if feedback or not calls:
                messages.append({"role": "user", "content": feedback or NO_TOOL})
            index = 0
        elif event["type"] == "tool":
            messages.append({"role": "tool", "tool_call_id": calls[index].id, "content": event["text"]})
            index += 1
            if index == limit and not event.get("done"):
                for extra in calls[index:]:
                    messages.append({"role": "tool", "tool_call_id": extra.id,
                                     "content": f"Not executed: at most {limit} tool calls per reply."})
    copies = [e for e in events if e["type"] == "transcript"]
    if len(copies) != 1 or copies[0]["messages"] != messages or copies[0]["tools"] != start["tools"]:
        raise ValueError(f"{path}: transcript differs from recorded messages or tools")
    return copies[0]


def select(batch_dirs: list[Path], tasks: dict, min_reward: float = 1.0) -> tuple[list[dict], list[dict]]:
    """Return (training examples, manifest of every episode considered with its fate)."""
    if not 0 <= min_reward <= 1:
        raise ValueError("min_reward must be in [0, 1]")
    kept, manifest = [], []
    for batch_dir in batch_dirs:
        for row in collect(batch_dir):
            task = tasks.get(row["task_id"])
            if task is None:
                raise ValueError(f"{row['dir']}: task {row['task_id']} is not in the dataset")
            if task.split != "train":
                raise ValueError(f"{row['dir']}: task {task.id} is in split {task.split!r}; teacher data must be train-only")
            keep = row.get("status") == "submitted" and row.get("solved") and (row.get("reward") or 0) >= min_reward
            entry = {"dir": row["dir"], "task_id": task.id, "status": row.get("status"), "reward": row.get("reward"),
                     "kept": bool(keep)}
            manifest.append(entry)
            if not keep:
                continue
            transcript = checked_transcript(row, tasks)
            messages = list(transcript["messages"])
            while messages and messages[-1]["role"] != "assistant":
                messages.pop()  # drop the final tool result; nothing after the submit call is learned
            last = messages[-1].get("tool_calls") or []
            if not any(c["function"]["name"] == "submit" for c in last):
                raise ValueError(f"{row['dir']}: a solved episode must end with the submitting turn")
            example = json.dumps({"messages": messages, "tools": transcript["tools"]})
            entry["sha256"] = hashlib.sha256(example.encode()).hexdigest()
            kept.append(example)
    return kept, manifest


def export(batch_dirs: list[Path], tasks: dict, out: Path, min_reward: float = 1.0) -> dict:
    kept, manifest = select(batch_dirs, tasks, min_reward)
    out.write_text("".join(row + "\n" for row in kept))
    stats = {"examples": len(kept), "considered": len(manifest),
             "tasks": sorted({m["task_id"] for m in manifest if m["kept"]}),
             "sha256": hashlib.sha256(out.read_bytes()).hexdigest(), "sources": manifest}
    out.with_suffix(".manifest.json").write_text(json.dumps(stats, indent=1))
    return stats
