"""Episode reports rebuilt from trace.jsonl, plus an optional model-written experiment report.

Every number in the verified sections comes from environment events. The narrative section is
written by the model after the episode and is labeled as such.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

NARRATIVE_PROMPT = (
    "The task is over. Write a concise experiment report in Markdown for an engineer who will reuse your agent.py: "
    "the objective, the methods you tried and why, what each experiment taught you, the final method and its "
    "hyperparameters, and known limitations. A verified table of every experiment (version, scores, returns, "
    "training steps) is generated from the environment's records and placed above your report, so do not write "
    "tables of results and do not copy scores or returns: refer to experiments by number and to agent.py by version "
    "(for example 'experiment 4, version 6'). Do not call tools."
)


def load(run_dir: Path) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "trace.jsonl").read_text().splitlines() if line.strip()]


def fmt(value, spec=".2f"):
    return "–" if value is None else format(value, spec)


def experiments(events: list[dict]) -> list[dict]:
    """The verified facts of every experiment and of the submission, from the environment's own tool results."""
    facts = []
    for e in events:
        data = e.get("data") or {}
        if e.get("type") != "tool" or e.get("status") != "ok" or e.get("name") not in ("run_experiment", "submit"):
            continue
        verdict = data.get("verdict") or {}
        if not verdict:
            continue
        runs = {r["name"]: r for r in verdict.get("runs", [])}
        facts.append({"kind": "experiment" if e["name"] == "run_experiment" else "submission",
                      "number": data.get("trial"), "version": data.get("version"), "budget": data.get("budget"),
                      "score": verdict.get("reward"), "solved": bool(verdict.get("solved")),
                      **{name: {"status": runs.get(name, {}).get("status"), "mean": runs.get(name, {}).get("mean_return"),
                                "steps": runs.get(name, {}).get("train_steps")} for name in ("standard", "relabeled")}})
    return facts


def _score(value) -> str:
    from .environment import shown
    return "–" if value is None else shown(value)


def render(events: list[dict]) -> str:
    end = next((e for e in events if e["type"] == "end"), {})
    start = next((e for e in events if e["type"] == "start"), end)
    tools = [e for e in events if e["type"] == "tool"]
    submit = next((e for e in tools if e["name"] == "submit" and e.get("data", {}).get("verdict")), None)
    out = [f"# {start['task_id']} · {start['model']}", "",
           f"**Outcome:** {end.get('status', 'incomplete')} · reward {_score(end.get('reward'))} · "
           f"solved {'yes' if end.get('solved') else 'no'}"
           + ("" if end.get("scored", True) else " · **unscored** (not the model's fault)"), ""]
    if submit:
        verdict = submit["data"]["verdict"]
        check = submit["data"].get("learning_check")
        if check:
            detail = check.get("reason") or f"Budget of {check['budget']} steps."
            out += [f"**Learning check · {check['outcome']}**. {detail} "
                    "This budget sensitivity check does not affect the score.", ""]
        out += ["## Verified final evaluation (hidden episodes)", "",
                "| Run | Status | Mean return | Score | Training steps |", "|---|---|---:|---:|---:|"]
        out += [f"| {r['name']} | {r['status']} | {fmt(r['mean_return'])} | {_score(r['score'])} | {r['train_steps']} |"
                for r in verdict["runs"]]
        out += ["", f"Submitted version {submit['data'].get('version')}, SHA-256 `{submit['data'].get('sha256')}`; "
                "the exact source is in `agent.py`.", ""]
    facts = experiments(events)
    if facts:
        out += ["## Experiments (verified)", "",
                "Generated from the environment's records. Experiments use development episodes; the submission uses "
                "hidden ones.", "",
                "| Experiment | Version | Budget | Score | Solved | Standard: status, mean return | "
                "Relabeled: status, mean return | Training steps |", "|---|---:|---:|---:|---|---|---|---|"]
        for f in facts:
            name = f"experiment {f['number']}" if f["kind"] == "experiment" else "**submission**"
            out.append(f"| {name} | {f['version']} | {f['budget'] or '–'} | {_score(f['score'])} | "
                       f"{'yes' if f['solved'] else 'no'} | {f['standard']['status']}, {fmt(f['standard']['mean'])} | "
                       f"{f['relabeled']['status']}, {fmt(f['relabeled']['mean'])} | "
                       f"{f['standard']['steps']} / {f['relabeled']['steps']} |")
        out.append("")
    out += ["## Process", "", "| Turn | Tool | Status | Version | Seconds |", "|---:|---|---|---:|---:|"]
    for e in tools:
        version = (e.get("data") or {}).get("version", "")
        out.append(f"| {e['turn']} | {e['name']} | {e['status']} | {version} | {fmt(e.get('seconds'), '.1f')} |")
    out += ["", "## Resources", "",
            f"- Model replies: {end.get('turns')} ({end.get('no_tool_replies', 0)} without a tool call, "
            f"{end.get('bad_arguments', 0)} with unparseable arguments)",
            f"- Tool calls: {end.get('tool_calls')} (experiments {end.get('experiments')}, writes {end.get('writes')})",
            f"- Tokens: {end.get('prompt_tokens')} prompt ({end.get('cached_tokens')} cached), "
            f"{end.get('completion_tokens')} completion; estimated cost "
            f"{'$' + format(end['cost_usd'], '.4f') if end.get('cost_usd') is not None else 'n/a'} at peak list price",
            f"- Time: model {fmt(end.get('model_seconds'), '.1f')} s, tools {fmt(end.get('tool_seconds'), '.1f')} s, "
            f"wall {fmt(end.get('wall_seconds'), '.1f')} s"]
    narrative = next((e for e in events if e["type"] == "narrative"), None)
    if narrative:
        out += ["", "## Experiment report written by the model", "",
                "*Model-written after the episode. The verified numbers are the ones above; where this text "
                "disagrees with them, the tables are right.*", "", narrative["text"]]
    return "\n".join(out) + "\n"


def outcome(events: list[dict]) -> str:
    """The verified ending, told to the model before it writes. Without it, 1 of 13 E2 reports of episodes that
    never submitted described "the submitted agent.py" (results/narratives/E2-teacher-test)."""
    from .environment import shown
    end = next((e for e in reversed(events) if e["type"] == "end"), {})
    if end.get("status") == "submitted":
        return (f"Verified outcome: you submitted; the hidden-episode score was {shown(end['reward'])}, "
                f"{'solved' if end.get('solved') else 'not solved'}.")
    return "Verified outcome: you did not submit, so nothing was scored on hidden episodes and the score is 0."


def narrative(model, events: list[dict]) -> str:
    """One extra model call without tools, continuing the exact conversation the model had."""
    transcript = next(e for e in events if e["type"] == "transcript")
    prompt = outcome(events) + " " + NARRATIVE_PROMPT
    return model.complete(transcript["messages"] + [{"role": "user", "content": prompt}], []).content


_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w)(?!\.\d)")
_SEPARATOR = re.compile(r"^\s*\|[\s:|-]+\|\s*$")


def _cells(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _first_number(cell: str) -> tuple[float, int] | None:
    match = _NUMBER.search(cell.replace("−", "-").replace("**", ""))
    if not match:
        return None
    text = match.group(0)
    return float(text), len(text.split(".")[1]) if "." in text else 0


def _close(claim: tuple[float, int], actual: float | None) -> bool:
    """Equal to the printed precision: within half a unit of the last printed digit, so "0" no longer passes for
    0.67 (review 4, I6). A score may also be the environment's own display, which never rounds up to 1.000."""
    from .environment import shown
    if actual is None:
        return False
    tolerance = 0.5 * 10 ** -claim[1] + 1e-9
    return abs(claim[0] - actual) <= tolerance or (claim[1] == 3 and abs(claim[0] - float(shown(actual))) <= 1e-9)


def check_narrative(text: str, events: list[dict]) -> dict:
    """Check the result rows of a model-written report against the verified experiments, by version (review 3, I7).

    A table counts as a results table when its header names a score column and a standard or relabeled column. Each
    row is matched by the version in its first cell; all its numbers must agree with one and the same experiment (or
    the submission) of that version, to the precision printed. Findings:
    - a score or a pair of returns that matches none of the version's results; when the row matches another version's,
      the finding names it (the model's version labels drifted);
    - the two return columns matching only when swapped;
    - a score and returns that each exist for the version but come from different experiments;
    - a development score for a version that was never tested (a score of 0 is reported separately, as minor).
    Cells of failed runs (code errors, timeouts) are not compared, rows without a readable version are counted as
    unchecked, and prose is not checked.
    """
    facts = experiments(events)
    by_version = {}
    for f in facts:
        by_version.setdefault(f["version"], []).append(f)

    def matching(claim_score, pair):
        hits = []
        for version, mine in by_version.items():
            for f in mine:
                if claim_score is not None and not _close(claim_score, f["score"]):
                    continue
                if pair and not (_close(pair[0], f["standard"]["mean"]) and _close(pair[1], f["relabeled"]["mean"])):
                    continue
                hits.append(version)
        return sorted(set(hits))

    findings, checked, unchecked = [], 0, 0
    lines = text.splitlines()
    for i, line in enumerate(lines[:-1]):
        if not line.strip().startswith("|") or not _SEPARATOR.match(lines[i + 1]):
            continue
        header = [h.lower() for h in _cells(line)]
        score = next((j for j, h in enumerate(header) if "score" in h and "hidden" not in h), None)
        standard = next((j for j, h in enumerate(header) if j != score and ("standard" in h or h.startswith("std"))), None)
        relabeled = next((j for j, h in enumerate(header) if j != score and "relabel" in h), None)
        if score is None or (standard is None and relabeled is None):
            continue
        for row_line in lines[i + 2:]:
            if not row_line.strip().startswith("|"):
                break
            row = _cells(row_line)
            version = re.match(r"\**\s*(?:v|ver|version\s*)?(\d+)", row[0].lower())
            if not version:
                unchecked += 1
                continue
            checked += 1
            v = int(version.group(1))
            mine = by_version.get(v, [])
            cell = lambda j: _first_number(row[j]) if j is not None and j < len(row) else None
            claim = {"score": cell(score), "standard": cell(standard), "relabeled": cell(relabeled)}
            if claim["score"] is not None and not any(f["kind"] == "experiment" for f in mine):
                kind = ("untested version listed with a score of 0" if claim["score"][0] == 0 else
                        "development score for a version never tested")
                findings.append({"version": v, "kind": kind, "claimed": claim["score"][0], "matches_version":
                                 matching(claim["score"], None) if claim["score"][0] else []})
                continue
            if not mine:
                continue

            def fits(f, swap=False, strict=False):
                """Every printed cell of the row agrees with this one experiment. Cells of runs that failed are skipped
                for the row's own version (a cell like "crash at line 26" is not a return), but a match with another
                version needs every printed number to exist there."""
                s_, r_ = (claim["relabeled"], claim["standard"]) if swap else (claim["standard"], claim["relabeled"])

                def ok(c, actual):
                    return c is None or (_close(c, actual) if actual is not None else not strict)
                return (claim["score"] is None or _close(claim["score"], f["score"])) and ok(
                    s_, f["standard"]["mean"]) and ok(r_, f["relabeled"]["mean"])
            if any(fits(f) for f in mine):
                continue
            # review 4, I6: score and returns used to be matched separately, so a row could take its score from one
            # experiment and its returns from another and still pass
            pair = claim["standard"] is not None and claim["relabeled"] is not None
            comparable = [f for f in mine if f["standard"]["mean"] is not None and f["relabeled"]["mean"] is not None]
            others = sorted({version for version, theirs in by_version.items() if version != v
                             for f in theirs if fits(f, strict=True)})
            if pair and comparable and any(fits(f, swap=True) for f in mine):
                kind = "standard and relabeled swapped"
            elif claim["score"] is not None and not any(_close(claim["score"], f["score"]) for f in mine):
                kind = "score matches none of this version's results"
            elif pair and comparable and not any(_close(claim["standard"], f["standard"]["mean"])
                                                 and _close(claim["relabeled"], f["relabeled"]["mean"]) for f in comparable):
                kind = "returns match none of this version's results"
            else:
                kind = "score and returns come from different experiments"
            findings.append({"version": v, "kind": kind,
                             "claimed": [c[0] if c else None for c in (claim["score"], claim["standard"], claim["relabeled"])],
                             "actual": [[round(f["score"], 4), f["standard"]["mean"], f["relabeled"]["mean"]] for f in mine],
                             "matches_version": [] if kind == "standard and relabeled swapped" else others})
    return {"rows_checked": checked, "rows_unchecked": unchecked, "findings": findings}
