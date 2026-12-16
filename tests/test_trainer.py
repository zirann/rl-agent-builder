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
