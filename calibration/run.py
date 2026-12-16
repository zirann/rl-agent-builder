"""Run the calibration grid and write results.jsonl and SUMMARY.md.

    python run.py                 # full grid; resumes, skipping runs already in results.jsonl for unchanged code
    python run.py --quick         # smoke test: smallest budget, seed 0, all envs -> results_quick.jsonl, table on stdout
    python run.py --summary-only  # rebuild SUMMARY.md from results.jsonl and noise_floor.json
    python run.py --envs CartPole-v1,Taxi-v3

Agents are discovered from files: learners/<slug>_<method>.py, heuristics/<slug>.py, heuristics/<slug>_<variant>.py.
"""
import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import gymnasium as gym
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness  # noqa: E402

# Priority order: jobs are submitted in this order, so priority-1 envs finish first.
ENVS = {
    "CartPole-v1": ("cartpole", "control", 1),
    "MountainCar-v0": ("mountaincar", "control", 1),
    "Acrobot-v1": ("acrobot", "control", 1),
    "FrozenLake-v1": ("frozenlake", "toy", 1),
    "Taxi-v3": ("taxi", "toy", 1),
    "Pendulum-v1": ("pendulum", "control", 2),
    "CliffWalking-v1": ("cliffwalking", "toy", 2),
    "MountainCarContinuous-v0": ("mountaincarcontinuous", "control", 2),
}
BUDGETS = {"control": [10_000, 25_000, 50_000, 100_000, 200_000], "toy": [5_000, 10_000, 25_000, 50_000]}
SEEDS = [0, 1, 2, 3, 4]
CONDITIONS = ["canonical", "relabeled"]
MAX_WORKERS = 4
MOST_SEEDS = 3                      # "reaches the threshold in most seeds" = at least 3 of 5
NOISE_BLOCKS, NOISE_SEED_BASE = 50, 20_000_000
SUMMARY_NOTES_BEGIN = "<!-- BEGIN HAND-WRITTEN NOTES (kept when run.py regenerates this file) -->"
SUMMARY_NOTES_END = "<!-- END HAND-WRITTEN NOTES -->"
# Relabeling verdict rules, fixed before the full run (author's choice, not an external standard):
RETENTION_COLLAPSE = 0.5            # relabeled keeps < 50% of the canonical gain over random
PERM_ALPHA = 0.05                   # exact two-sided permutation test, 5 vs 5 seeds
MIN_GAIN_FRACTION = 0.25            # judge a learner only where canonical gain >= 25% of the reference gain


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


def agents_for(env_id):
    """(agent, kind, path) for an env, derived from the files on disk."""
    slug = ENVS[env_id][0]
    out = [("random", "random", HERE / "harness.py")]
    hdir, ldir = HERE / "heuristics", HERE / "learners"
    for p in sorted(hdir.glob(f"{slug}.py")) + sorted(hdir.glob(f"{slug}_*.py")):
        out.append(("heuristic" if p.stem == slug else "heuristic_" + p.stem[len(slug) + 1:], "heuristic", p))
    for p in sorted(ldir.glob(f"{slug}_*.py")):
        out.append((p.stem[len(slug) + 1:], "learner", p))
    return out


def build_jobs(env_ids, quick=False):
    jobs = []
    for env_id in env_ids:
        budgets = BUDGETS[ENVS[env_id][1]]
        seeds = SEEDS
        if quick:
            budgets, seeds = budgets[:1], seeds[:1]
        for agent, kind, path in agents_for(env_id):
            # Random and heuristic agents ignore the budget, so they run once, at the smallest budget.
            agent_budgets = budgets if kind == "learner" else budgets[:1]
            for budget, seed, condition in itertools.product(agent_budgets, seeds, CONDITIONS):
                jobs.append(dict(env=env_id, agent=agent, kind=kind, path=str(path), code_sha=sha(path),
                                 budget=budget, train_seed=seed, condition=condition))
    return jobs


def key(r):
    return (r["env"], r["agent"], r["budget"], r["train_seed"], r["condition"])


def load_rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_grid(jobs, out_path, workers):
    done = {key(r): r.get("code_sha") for r in load_rows(out_path) if r["status"] in ("ok", "timeout")}
    todo = [j for j in jobs if done.get(key(j)) != j["code_sha"]]
    print(f"{len(todo)} runs to do, {len(jobs) - len(todo)} already in {Path(out_path).name}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, MAX_WORKERS)) as pool, open(out_path, "a") as f:
        futures = {pool.submit(harness.run_one, j): j for j in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            job = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:          # worker crash: record it, keep going
                row = {k: job[k] for k in ("env", "agent", "kind", "budget", "train_seed", "condition")}
                row.update(status="crash", error=repr(exc))
            row["code_sha"] = job["code_sha"]
            f.write(json.dumps(row) + "\n")
            f.flush()
            mean = "-" if row.get("mean_return") is None else f"{row['mean_return']:.2f}"
            print(f"[{i}/{len(todo)} {time.time() - t0:6.0f}s] {row['env']} {row['agent']} b={row['budget']} "
                  f"s={row['train_seed']} {row['condition']}: {row['status']} mean={mean} "
                  f"train={row.get('train_seconds')}s", flush=True)


def noise_floor(env_ids, out_path):
    """Spread of the 20-episode evaluation score for the (canonical) heuristic on fresh seeds."""
    out = {}
    for env_id in env_ids:
        thr = gym.spec(env_id).reward_threshold
        heur = [a for a in agents_for(env_id) if a[0] == "heuristic"]
        if not heur:
            continue
        policy = harness.load_train(heur[0][2])(harness.BudgetEnv(harness.make_env(env_id), 0, 0), 0, 0)
        rets = harness.evaluate(policy, env_id, False, NOISE_BLOCKS * harness.N_EVAL_EPISODES, NOISE_SEED_BASE)
        blocks = np.array(rets).reshape(NOISE_BLOCKS, harness.N_EVAL_EPISODES).mean(axis=1)
        out[env_id] = dict(threshold=thr, episodes=len(rets), mean=float(np.mean(rets)),
                           block_mean_std=float(blocks.std()), block_min=float(blocks.min()),
                           block_max=float(blocks.max()),
                           frac_blocks_at_threshold=None if thr is None else float(np.mean(blocks >= thr)))
    Path(out_path).write_text(json.dumps(out, indent=1))
    return out


# ----------------------------------------------------------------------------- summary

def perm_pvalue(a, b):
    """Exact two-sided permutation test on the difference of means."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled, n, obs = np.concatenate([a, b]), len(a), abs(a.mean() - b.mean())
    diffs = [abs(pooled[list(c)].mean() - np.delete(pooled, list(c)).mean())
             for c in itertools.combinations(range(len(pooled)), n)]
    return float(np.mean(np.array(diffs) >= obs - 1e-12))


def fmt(x, nd=1):
    return "-" if x is None else f"{x:.{nd}f}"


def cell(vals, nd=1):
    if not vals:
        return "-"
    return f"{np.mean(vals):.{nd}f} ± {np.std(vals):.{nd}f}"


def current_rows(rows):
    """Last row per key whose code hash matches the file on disk now; count stale rows."""
    shas = {}
    for env_id in ENVS:
        for agent, _, path in agents_for(env_id):
            shas[(env_id, agent)] = sha(path)
    latest, stale = {}, 0
    for r in rows:
        if shas.get((r["env"], r["agent"])) != r.get("code_sha"):
            stale += 1
            continue
        latest[key(r)] = r
    return list(latest.values()), stale


def no_skill_floor(env_id, random_mean):
    """Best canonical score on the eval seeds among policies that ignore the observation: uniform random
    (measured in the grid) and every constant action (Box: low, 0, high). Relabeling maps this set of
    policies onto itself, so the floor is the same in both conditions."""
    space = harness.make_env(env_id).action_space
    if isinstance(space, gym.spaces.Discrete):
        consts = [int(space.start + k) for k in range(space.n)]
    else:
        consts = [float(space.low[0]), 0.0, float(space.high[0])]
    scores = {"random": random_mean}
    for c in consts:
        class Constant:
            def act(self, obs, c=c):
                return c
        scores[f"constant action {c:g}"] = float(np.mean(harness.evaluate(Constant(), env_id, False)))
    best = max(scores, key=scores.get)
    return scores[best], best


def judge(vc, vr, anchor, ref, p):
    """Relabeling verdict for one (agent, budget): retention of the canonical gain over `anchor`."""
    gain_c = float(np.mean(vc)) - anchor
    ret = (float(np.mean(vr)) - anchor) / gain_c if gain_c > 0 else None
    if ref <= anchor or gain_c < MIN_GAIN_FRACTION * (ref - anchor):
        return ret, "not judged (canonical gain too small)"
    if ret < RETENTION_COLLAPSE and p < PERM_ALPHA:
        return ret, "COLLAPSED"
    if p < PERM_ALPHA:
        return ret, "shifted (significant, not a collapse)"
    return ret, "no detectable difference"


def single_run_pairs(rows_c, rows_r, anchor, ref):
    """Pair canonical and relabeled runs by training seed, as a one-run-per-condition check would.
    Returns (pairs judged, pairs that such a check would flag as collapsed)."""
    c = {r["train_seed"]: r["mean_return"] for r in rows_c if r["status"] == "ok"}
    rl = {r["train_seed"]: r["mean_return"] for r in rows_r if r["status"] == "ok"}
    judged = flagged = 0
    for s in sorted(set(c) & set(rl)):
        gain = c[s] - anchor
        if ref > anchor and gain >= MIN_GAIN_FRACTION * (ref - anchor):
            judged += 1
            flagged += int((rl[s] - anchor) / gain < RETENTION_COLLAPSE)
    return judged, flagged


def summarize(rows, noise, cmdline):
    rows, stale = current_rows(rows)
    by = {}
    for r in rows:
        by.setdefault((r["env"], r["agent"], r["budget"], r["condition"]), []).append(r)

    def vals(env, agent, budget, cond):
        return [r["mean_return"] for r in by.get((env, agent, budget, cond), []) if r["status"] == "ok"]

    lines = ["# Calibration: classic RL learners, hardcoded controllers and the relabeling check", "",
             f"Generated by `run.py` from `results.jsonl` ({len(rows)} current rows"
             + (f", {stale} stale rows from older code ignored" if stale else "") + "). "
             f"Regenerate with `{cmdline}`.", "",
             "Setup: Gymnasium " + gym.__version__ + ", numpy " + np.__version__ + ", Python "
             + platform.python_version() + f". Evaluation: {harness.N_EVAL_EPISODES} episodes, reset seeds "
             f"{harness.EVAL_SEED_BASE}+i, greedy/deterministic policy as returned by train(). "
             f"Training seeds {SEEDS}. train() wall-clock cap {harness.TRAIN_TIMEOUT_S:.0f} s. "
             f"Cells are mean ± std across training seeds of each run's 20-episode mean return. "
             f"'Seeds ≥ thr' counts seeds whose mean return reaches the Gymnasium reward_threshold. "
             f"Random and heuristic agents ignore the budget and were run once at the smallest budget. "
             f"Agents named *_randomties are ablation variants that differ from their base learner only in "
             f"breaking ties between equal Q-values at random.", ""]
    old = (HERE / "SUMMARY.md").read_text() if (HERE / "SUMMARY.md").exists() else ""
    if SUMMARY_NOTES_BEGIN in old:
        lines += [old[old.index(SUMMARY_NOTES_BEGIN):old.index(SUMMARY_NOTES_END) + len(SUMMARY_NOTES_END)], ""]
    else:
        lines += [SUMMARY_NOTES_BEGIN, "", SUMMARY_NOTES_END, ""]

    overview, verdicts, single, sections = [], [], [], []
    n_tests = n_sig = 0
    for env_id, (slug, group, prio) in ENVS.items():
        if not any(k[0] == env_id for k in by):
            continue
        thr = gym.spec(env_id).reward_threshold
        tl = harness.make_env(env_id).spec.max_episode_steps
        budgets = BUDGETS[group]
        agents = [a for a in agents_for(env_id) if any(k[0] == env_id and k[1] == a[0] for k in by)]
        rand_c = vals(env_id, "random", budgets[0], "canonical")
        rand = float(np.mean(rand_c)) if rand_c else None
        heur_c = vals(env_id, "heuristic", budgets[0], "canonical")
        ref = thr if thr is not None else (float(np.mean(heur_c)) if heur_c else None)
        floor, floor_src = no_skill_floor(env_id, rand) if rand is not None else (None, None)
        env_means = [r["mean_return"] for r in rows if r["env"] == env_id and r["status"] == "ok"]
        nd = 2 if max(abs(v) for v in env_means) <= 1 else 1
        sec = [f"### {env_id}", "",
               f"Priority {prio}. TimeLimit {tl} steps" + (" (added by the harness; the spec has none)"
                                                          if env_id in harness.EXTRA_TIME_LIMITS else " (spec)")
               + f". reward_threshold: {thr if thr is not None else 'none'}. "
               f"Random baseline (canonical): {cell(rand_c, nd)}. No-skill floor (best policy that ignores the "
               f"observation): {fmt(floor, 2)} ({floor_src}).", "",
               "| agent | kind | budget | canonical | relabeled | seeds ≥ thr (c/r) | ok runs | "
               "median train s | max train s | steps used (median) |",
               "|---|---|---:|---:|---:|:-:|:-:|---:|---:|---:|"]
        reach_parts = []
        for agent, kind, _ in agents:
            judged_pairs = flagged_pairs = 0
            for budget in (budgets if kind == "learner" else budgets[:1]):
                rc = by.get((env_id, agent, budget, "canonical"), [])
                rr = by.get((env_id, agent, budget, "relabeled"), [])
                rs = rc + rr
                if not rs:
                    continue
                vc, vr = vals(env_id, agent, budget, "canonical"), vals(env_id, agent, budget, "relabeled")
                hit = "-" if thr is None else f"{sum(v >= thr for v in vc)}/{sum(v >= thr for v in vr)}"
                ts = [r["train_seconds"] for r in rs if r.get("train_seconds") is not None]
                st = [r["steps_used"] for r in rs if r.get("steps_used") is not None]
                bad = [r["status"] for r in rs if r["status"] != "ok"]
                okc = f"{len(rs) - len(bad)}/{len(rs)}" + (f" ({', '.join(sorted(set(bad)))})" if bad else "")
                sec.append(f"| {agent} | {kind} | {budget:,} | {cell(vc, nd)} | {cell(vr, nd)} | {hit} | {okc} | "
                           f"{fmt(float(np.median(ts)) if ts else None)} | {fmt(max(ts) if ts else None)} | "
                           f"{int(np.median(st)) if st else '-'} |")
                if kind == "random" or len(vc) < 2 or len(vr) < 2 or None in (rand, ref, floor):
                    continue
                p = perm_pvalue(vc, vr)
                ret_a, verdict_a = judge(vc, vr, rand, ref, p)
                ret_b, verdict_b = judge(vc, vr, floor, ref, p)
                verdicts.append(f"| {env_id} | {agent} | {kind} | {budget:,} | {np.mean(vc):.{nd}f} | {np.mean(vr):.{nd}f} "
                                f"| {p:.3f} | {fmt(ret_a, 2)} | {verdict_a} | {fmt(ret_b, 2)} | {verdict_b} |")
                if kind == "learner" and not verdict_b.startswith("not judged"):
                    n_tests += 1
                    n_sig += int(p < PERM_ALPHA)
                j, f = single_run_pairs(rc, rr, floor, ref)
                judged_pairs, flagged_pairs = judged_pairs + j, flagged_pairs + f
            if kind != "random":
                single.append(f"| {env_id} | {agent} | {kind} | {judged_pairs} | {flagged_pairs} | "
                              f"{fmt(flagged_pairs / judged_pairs if judged_pairs else None, 2)} |")
            if kind == "learner" and thr is not None:
                for cond in CONDITIONS:
                    hits = [b for b in budgets if sum(v >= thr for v in vals(env_id, agent, b, cond)) >= MOST_SEEDS]
                    first = f"{hits[0]:,}" if hits else "not reached within budget"
                    if hits and any(b > hits[0] and b not in hits for b in budgets):
                        first += " (not monotone: fails again at a larger budget)"
                    reach_parts.append(f"{agent} ({cond}): {first}")
        if thr is not None:
            sec += ["", "Smallest budget with ≥ 3/5 seeds at threshold: " + "; ".join(reach_parts) + "."]
        sections += sec + [""]
        best = []
        for agent, kind, _ in agents:
            v = vals(env_id, agent, budgets[-1], "canonical")
            ts = [r["train_seconds"] for r in by.get((env_id, agent, budgets[-1], "canonical"), [])
                  if r.get("train_seconds") is not None]
            if kind == "learner" and v:
                best.append(f"{agent} {np.mean(v):.{nd}f} ({np.median(ts):.0f} s)")
        hc, hr = cell(heur_c, nd), cell(vals(env_id, "heuristic", budgets[0], "relabeled"), nd)
        overview.append(f"| {env_id} | {thr if thr is not None else 'none'} | {tl} | {cell(rand_c, nd)} | {fmt(floor, nd)} | "
                        f"{hc} | {hr} | {'; '.join(best) or '-'} | "
                        f"{'; '.join(p for p in reach_parts if '(canonical)' in p) or 'n/a'} |")

    lines += ["## Overview", "",
              "Learner column: canonical mean at the largest budget (median train seconds for that budget). "
              "No-skill floor: best canonical score of a policy that ignores the observation "
              "(uniform random or any constant action).", "",
              "| env | threshold | TimeLimit | random | no-skill floor | heuristic canonical | heuristic relabeled | "
              "learners at max budget | smallest budget reaching threshold in ≥3/5 seeds (canonical) |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"] + overview + [""]
    lines += ["## Relabeling check, per agent and budget", "",
              f"p = exact two-sided permutation test, 5 vs 5 training seeds (smallest attainable p ≈ 0.008). "
              f"Retention = (relabeled − anchor) / (canonical − anchor). Verdict: COLLAPSED if retention < "
              f"{RETENTION_COLLAPSE} and p < {PERM_ALPHA}; 'shifted' if p < {PERM_ALPHA} otherwise; not judged when "
              f"the canonical gain over the anchor is below {MIN_GAIN_FRACTION:.0%} of the reference gain "
              f"(reference = threshold, or the heuristic's canonical score when there is no threshold). "
              f"Rule A (fixed before the full run) anchors on the random policy. Rule B anchors on the no-skill "
              f"floor; it was added after the full run because rule A scored the CliffWalking heuristic, which goes "
              f"from -13 to -200 and never reaches the goal when relabeled, as keeping 91% of its gain (random play "
              f"falls off the cliff and scores about -2000). 'No detectable difference' with 5 seeds is weak "
              f"evidence of equality.", "",
              "| env | agent | kind | budget | canonical mean | relabeled mean | p | retention A (vs random) | "
              "verdict A | retention B (vs floor) | verdict B |",
              "|---|---|---|---:|---:|---:|---:|---:|---|---:|---|"] + verdicts + [""]
    lines += [f"Multiple comparisons: {n_sig} of {n_tests} learner comparisons judged under rule B have p < "
              f"{PERM_ALPHA}; about {PERM_ALPHA * n_tests:.1f} would be expected by chance even if relabeling "
              f"had no effect on any learner.", ""]
    lines += ["## Relabeling check as a single-run test", "",
              "Pairs one canonical and one relabeled run with the same training seed, as a check that trains once per "
              "condition would. 'Judged' pairs are those whose canonical run clears the rule-B gain bar; 'flagged' "
              f"pairs keep < {RETENTION_COLLAPSE:.0%} of that gain when relabeled. Learner rows pool all budgets.", "",
              "| env | agent | kind | pairs judged | pairs flagged as collapsed | flag rate |",
              "|---|---|---|---:|---:|---:|"] + single + [""]
    lines += ["## Per-environment tables", ""] + sections
    if noise:
        lines += ["## Evaluation noise floor", "",
                  f"Canonical heuristic on {NOISE_BLOCKS} fresh blocks of {harness.N_EVAL_EPISODES} episodes "
                  f"(reset seeds {NOISE_SEED_BASE}+i): how much a fixed policy's 20-episode score moves between "
                  "seed blocks, and how often it clears the threshold.", "",
                  "| env | threshold | mean over all episodes | std of 20-episode block means | block min | block max "
                  "| fraction of blocks ≥ threshold |", "|---|---:|---:|---:|---:|---:|---:|"]
        for env_id, d in noise.items():
            lines.append(f"| {env_id} | {d['threshold'] if d['threshold'] is not None else 'none'} | {d['mean']:.3f} | "
                         f"{d['block_mean_std']:.3f} | {d['block_min']:.3f} | {d['block_max']:.3f} | "
                         f"{fmt(d['frac_blocks_at_threshold'], 2)} |")
        lines.append("")
    return "\n".join(lines)


def print_quick(rows):
    print(f"\n{'env':26s} {'agent':16s} {'budget':>7s} {'cond':10s} {'mean':>9s} {'train_s':>8s} status")
    for r in sorted(rows, key=lambda r: (list(ENVS).index(r["env"]), r["agent"], r["condition"])):
        print(f"{r['env']:26s} {r['agent']:16s} {r['budget']:7d} {r['condition']:10s} "
              f"{fmt(r.get('mean_return'), 2):>9s} {fmt(r.get('train_seconds'), 2):>8s} {r['status']}"
              + (f"  {r['error'].strip().splitlines()[-1]}" if r.get("error") else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    ap.add_argument("--envs", default=",".join(ENVS))
    ap.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = ap.parse_args()
    env_ids = [e for e in args.envs.split(",") if e]
    unknown = set(env_ids) - set(ENVS)
    if unknown:
        sys.exit(f"unknown envs: {sorted(unknown)}")
    if args.quick:
        out = HERE / "results_quick.jsonl"
        out.unlink(missing_ok=True)
        run_grid(build_jobs(env_ids, quick=True), out, args.workers)
        print_quick(load_rows(out))
        return
    out, noise_path = HERE / "results.jsonl", HERE / "noise_floor.json"
    if not args.summary_only:
        run_grid(build_jobs(env_ids), out, args.workers)
        noise_floor(list(ENVS), noise_path)
    noise = json.loads(noise_path.read_text()) if noise_path.exists() else {}
    (HERE / "SUMMARY.md").write_text(summarize(load_rows(out), noise, "python run.py --summary-only"))
    print(f"wrote {HERE / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
