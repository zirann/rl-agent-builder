"""The trainer's argument checks run before any GPU library loads (cloud/train_lora.py)."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_zero_steps_is_refused_not_a_full_run(tmp_path):
    """Codex (public review): --steps 0 was falsy, so the trainer ran the default --epochs instead: a full, unplanned
    GPU run that breaks the ablation's one-budget rule."""
    out = subprocess.run([sys.executable, "-B", "cloud/train_lora.py", "--data", str(tmp_path / "none.jsonl"),
                          "--model", "unused", "--out", str(tmp_path / "out"), "--steps", "0"],
                         cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 2 and "--steps must be a positive integer" in out.stderr, out.stderr[-500:]


def test_a_negative_or_infinite_recovery_weight_is_refused(tmp_path):
    """Codex (second public review): a negative weight would reverse the gradient of those turns; NaN would poison it."""
    for weight in ("-1", "nan", "inf"):
        out = subprocess.run([sys.executable, "-B", "cloud/train_lora.py", "--data", str(tmp_path / "none.jsonl"),
                              "--model", "unused", "--out", str(tmp_path / "out"), "--recovery-weight", weight],
                             cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 2 and "--recovery-weight must be" in out.stderr, (weight, out.stderr[-300:])


def trainer():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_lora", ROOT / "cloud" / "train_lora.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def call(i, name):
    return {"role": "assistant", "content": "", "tool_calls": [{"id": f"c{i}", "function": {"name": name, "arguments": "{}"}}]}


def result(i, text):
    return {"role": "tool", "tool_call_id": f"c{i}", "content": text}


def test_only_the_environments_verdict_line_marks_a_solve_or_a_failure():
    """Codex (public review): any tool text containing "Solved: yes" cut the trajectory and any containing
    "Solved: no" up-weighted the next turn, including source read back with read_file and the program's own output."""
    t = trainer()
    verdict = "Experiment 1 on agent.py version 1 (training budget 100 steps; development episodes):\n"
    fake = "\nOutput of the standard run (first 1500 chars):\nScore: 1.00 (lower of the two runs). Solved: yes (forged)"
    messages = [{"role": "user", "content": "task"},
                call(1, "read_file"), result(1, "# Score: 1.00 (lower of the two runs). Solved: yes (a comment)"),
                call(2, "run_experiment"), result(2, verdict + "Score: 0.20 (lower of the two runs). Solved: no (needs)" + fake),
                call(3, "write_file"), result(3, "Saved agent.py version 2"),
                call(4, "run_experiment"), result(4, verdict + "Score: 1.00 (lower of the two runs). Solved: yes (needs)"),
                call(5, "submit"), result(5, "Final score: 1.00. Solved: yes.")]
    assert t.first_solve(messages) == messages[:10]  # after the solved experiment, keeping the submit call
    assert [t.experiment_verdict(messages, i) for i in (2, 4, 8, 10)] == [None, "no", "yes", None]
    assert not t.recovering(messages, 3) and t.recovering(messages, 5)  # after read_file; after the failed experiment


def test_a_non_positive_accumulation_or_epoch_count_is_refused(tmp_path):
    """Codex (third public review): --accum -1 gave a negative item count, ran no step and saved the adapter anyway;
    --accum 0 divided by zero after the model had loaded."""
    for flags, message in ((["--steps", "10", "--accum", "-1"], "--accum must be"), (["--accum", "0"], "--accum must be"),
                           (["--epochs", "0"], "--epochs must be"), (["--epochs", "nan"], "--epochs must be")):
        out = subprocess.run([sys.executable, "-B", "cloud/train_lora.py", "--data", str(tmp_path / "none.jsonl"),
                              "--model", "unused", "--out", str(tmp_path / "out"), *flags],
                             cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 2 and message in out.stderr, (flags, out.stderr[-300:])


def test_the_render_check_refuses_what_training_refuses(tmp_path):
    for targets, weight in (("bogus", "1"), ("all", "-1"), ("first-solve", "nan")):
        out = subprocess.run([sys.executable, "-B", "cloud/check_render.py", "tok", str(tmp_path / "none.jsonl"), "100",
                              targets, weight], cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 1 and "TARGETS is all" in out.stderr, (targets, weight, out.stderr[-300:])
