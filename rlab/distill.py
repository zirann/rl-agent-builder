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


def select(batch_dirs: list[Path], tasks: dict, min_reward: float = 1.0) -> tuple[list[dict], list[dict]]:
    """Return (training examples, manifest of every episode considered with its fate)."""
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
            transcript = next(e for e in load(Path(row["dir"])) if e["type"] == "transcript")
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
