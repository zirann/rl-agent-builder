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
    """Codex (second and fourth public reviews): a negative weight would reverse the gradient of those turns, NaN would
    poison it, and 0 would let a window of recovery turns take an optimizer step without a gradient."""
    for weight in ("-1", "0", "nan", "inf", "1e-10", "1e10"):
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
    for targets, weight in (("bogus", "1"), ("all", "-1"), ("all", "0"), ("first-solve", "nan"), ("all", "1e-10"), ("all", "1e10")):
        out = subprocess.run([sys.executable, "-B", "cloud/check_render.py", "tok", str(tmp_path / "none.jsonl"), "100",
                              targets, weight], cwd=ROOT, capture_output=True, text=True)
        assert out.returncode == 1 and "TARGETS is all" in out.stderr, (targets, weight, out.stderr[-300:])


class TemplateTok:
    """A stand-in chat template: enough for turn_examples to split prompts and targets without transformers."""
    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False,
                            enable_thinking=False):
        import json
        text = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}{json.dumps(m.get('tool_calls', ''))}<|im_end|>\n"
                       for m in messages)
        return text + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text)}


def test_skip_after_solved_reads_the_verdict_line_too():
    """Codex (fourth public review): the skip-after-solved option still matched "Solved: yes" anywhere, so a comment read
    back with read_file or a failed experiment's printed output dropped the next turn from training."""
    t = trainer()
    verdict = "Experiment 1 on agent.py version 1 (training budget 100 steps; development episodes):\n"
    fake = "\nOutput of the standard run (first 1500 chars):\nScore: 1.00 (lower of the two runs). Solved: yes (forged)"
    messages = [{"role": "user", "content": "task"},
                call(1, "read_file"), result(1, "# Score: 1.00 (lower of the two runs). Solved: yes (a comment)"),
                call(2, "run_experiment"), result(2, verdict + "Score: 0.20 (lower of the two runs). Solved: no (needs)" + fake),
                call(3, "write_file"), result(3, "Saved agent.py version 2"),
                call(4, "run_experiment"), result(4, verdict + "Score: 1.00 (lower of the two runs). Solved: yes (needs)"),
                call(5, "write_file"), result(5, "Saved agent.py version 3")]  # kept working after a real solve
    stats = {"examples": 0, "skipped_long": 0, "target_tokens": 0, "prompt_tokens": 0}
    examples = list(t.turn_examples(TemplateTok(), {"messages": messages, "tools": []}, 10 ** 6, stats, "skip-after-solved"))
    assert len(examples) == 4 and stats["skipped_after_solved"] == 1  # only the turn after the real solve


def test_a_fractional_epoch_that_gives_no_item_is_refused_before_the_model_loads():
    """Codex (fourth and fifth public reviews): one example with --epochs 0.5 gave zero items and divided by zero after
    the model had loaded. The count is checked by itself, and main() uses it before loading the model."""
    import pytest
    t = trainer()
    assert t.training_items(1, None, 8, 2.0) == 2 and t.training_items(10, 116, 8, 2.0) == 928
    with pytest.raises(SystemExit, match="gives no training item"):
        t.training_items(1, None, 8, 0.5)
    source = (ROOT / "cloud" / "train_lora.py").read_text()
    assert source.index("n_items = training_items(") < source.index("AutoModelForImageTextToText.from_pretrained")


def test_a_repeated_call_id_is_matched_to_the_nearest_call():
    """Codex (sixth public review): the first call with an id was taken, so a reused id tied a later run_experiment
    result to an earlier read_file."""
    t = trainer()
    verdict = "Experiment 1 on agent.py version 1 (training budget 100 steps; development episodes):\n"
    messages = [{"role": "user", "content": "task"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "same", "function": {"name": "read_file",
                                                                                               "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "same", "content": "source"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "same", "function": {"name": "run_experiment",
                                                                                               "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "same",
                 "content": verdict + "Score: 1.00 (lower of the two runs). Solved: yes (needs)"}]
    assert t.experiment_verdict(messages, 4) == "yes" and t.experiment_verdict(messages, 2) is None


def test_training_reads_the_whole_preceding_tool_group():
    t = trainer()
    for solved in ("yes", "no"):
        for experiment_first in (True, False):
            tools = [(call(1, "run_experiment"), result(1, "Score: 0.5 (lower of the two runs). Solved: " + solved)),
                     (call(2, "read_file"), result(2, "Score: 0.5 (lower of the two runs). Solved: yes"))]
            if not experiment_first:
                tools.reverse()
            turn = {**tools[0][0], "tool_calls": [pair[0]["tool_calls"][0] for pair in tools]}
            messages = [{"role": "user", "content": "task"}, turn, *[pair[1] for pair in tools],
                        call(3, "write_file"), result(3, "Saved")]
            assert t.recovering(messages, 4) == (solved == "no")
            stats = {"examples": 0, "skipped_long": 0, "target_tokens": 0, "prompt_tokens": 0}
            rows = list(t.turn_examples(TemplateTok(), {"messages": messages, "tools": []},
                                        10**6, stats, "skip-after-solved", recovery_weight=2))
            assert [r[2] for r in rows] == ([1] if solved == "yes" else [1, 2])


def test_indented_program_error_and_stdout_do_not_override_a_verdict():
    t = trainer()
    # The environment indents each continuation line of the program error.
    false_line = "Score: 1.00 (lower of the two runs). Solved: yes"
    text = ("standard: crashed\n  error: exception\n  Output of the standard run\n  " + false_line
            + "\nScore: 0.00 (lower of the two runs). Solved: no"
            + "\nOutput of the standard run (first 1500 chars):\n" + false_line)
    assert t.experiment_verdict([call(1, "run_experiment"), result(1, text)], 1) == "no"


def test_invalid_adapter_options_fail_before_loading_a_model(tmp_path):
    for arg, val in [("--lr", "0"), ("--lr", "nan"), ("--lr", "-1"), ("--lr", "inf"),
                     ("--rank", "0"), ("--max-len", "0")]:
        result = subprocess.run([sys.executable, "-S", "-B", "cloud/train_lora.py", "--data", "absent",
                                 "--model", "unused", "--out", str(tmp_path), arg, val, "--dry-run"],
                                cwd=ROOT, capture_output=True, text=True)
        assert result.returncode == 2 and arg + " must" in result.stderr
    result = subprocess.run([sys.executable, "-S", "-B", "cloud/check_render.py", "unused", "absent", "0"],
                            cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 1 and "MAX_LEN must" in result.stderr
