# RL Agent Builder

Can a language model write code that trains a controller, notice when training goes wrong, and fix it before submitting?

RL Agent Builder gives a coding agent an editable Python file and a Gymnasium task. The agent can train, read the results, change the code and try again. At submission the environment retrains the program and scores it on held-out episodes. You get the submitted program, a trajectory and an experiment report.

[Run the demo](#run-the-demo) · [Evaluation design](EVALUATION.md) · [What changed after testing](EVALUATION.md#what-changed-after-testing) · [Episode data](benchmarks/episodes.csv) · [Fine-tuning study](experiments/fine-tuning/) · [Training code](cloud/train_lora.py)

## Run the demo

Use Python 3.11, [uv](https://docs.astral.sh/uv/) and Docker with at least four CPU slots for the default configuration. Run the commands from the repository root. The demo uses a fixed sequence of tool calls with real controller training. It needs no API key, model download or GPU.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e . pytest
docker build -t rlab-sandbox:4 sandbox
RLAB_PUBLIC_SALT=1 .venv/bin/rlab run --task cliffwalking-build \
  --model scripted:demo/cliffwalking_scripted.json --no-narrative --out runs/demo
```

The script writes two versions of a CliffWalking learner, tests both, then submits. Open the printed run directory. Start with `report.md` to compare the experiments, then check the actual actions in `trace.jsonl` and the final verdict and learning check in `result.json`. `agent.py` holds the submission. Changing the source changes what the sandbox trains.

For an interactive coding agent, start a compatible chat model server with tool calling and pass its model name and base URL. This example assumes a local server that accepts the client's placeholder credential.

```sh
.venv/bin/rlab run --task taxi-improve --model openai:my-model@http://127.0.0.1:8000/v1 --out runs/local
```

A live run can request one extra model reply for a narrative. Use `--no-narrative` for only the tables generated from recorded observations. Keep run directories private. They can contain prompts, responses, submitted code and service addresses.

## What gets evaluated

| Component | Responsibility |
|---|---|
| [Tasks](tasks/tasks.jsonl) | Build from scratch, repair an injected defect or improve a weak learner. |
| [Harness](rlab/harness.py) | Ask the model what to do next and relay tool calls over OpenEnv. |
| [Environment](rlab/environment.py) | Own the file, count calls, run experiments and issue the final reward. |
| [Sandbox](sandbox/) | Run submitted code separately from the process that owns the Gymnasium environments and measures returns. |
| [Scoring](rlab/tasks.py) | Combine the scores from normal and remapped actions. |
| [Analysis](rlab/metrics.py) | Compare matched tasks and samples, summarize uncertainty and distinguish missed submissions from execution failures. |

A controller can perform well without learning much from training. The two action mappings catch some fixed policies, but a high score alone does not establish how the controller acquired its behavior. After a solve, a separate learning check tries the program at 1% of its training budget, rounded down to at least one step. A one-step task has no smaller budget, so the check is inconclusive. The reward stays unchanged. [Evaluation design](EVALUATION.md) explains the check, the control runs and remaining limitations.

## Recover a batch and check its scores

Plan for resume before starting. Keep the original server running or configure a stable seed suite for both runs (`RLAB_PUBLIC_SALT=1` is suitable for local reproducibility). A new process draws a fresh salt by default, so the runner will refuse a changed suite. Repeat the batch command with the same configuration and output directory. The runner preserves a completed outcome if the trace was saved just before a process stopped. If the files disagree or a read fails, it stops that job and reports a record error. After addressing the storage issue, rerun the same command. The [evaluation guide](EVALUATION.md) explains the retry limits and how to rescore saved returns without a new model call.

## Recorded results

The same small model was evaluated before and after LoRA fine-tuning on successful teacher trajectories. The change in mean reward was inconclusive. The train and test rows use different tasks.

<!-- scorecard -->
| Batch | Model | Split | Submitted | Solved | Mean reward |
|---|---|---|---:|---:|---:|
| E2 | DeepSeek Flash | test | 29/42 | 26/42 | 0.640 |
| E3 | DeepSeek Flash | train | 50/80 | 45/80 | 0.614 |
| E4 | Qwen3.5-4B base | test | 13/42 | 11/42 | 0.295 |
| E5 | Qwen3.5-4B LoRA | test | 13/42 | 12/42 | 0.286 |

E5 minus E4 over 42 pairs on 14 tasks was **-0.010** in mean reward (95% task-clustered bootstrap interval [-0.137, +0.116]).

| Student test slice | Base solved | LoRA solved |
|---|---:|---:|
| Environments in the training split | 6/15 | 8/15 |
| Held-out environments | 5/27 | 4/27 |
<!-- scorecard -->

Recompute the table and the paired interval directly from the [per-episode outcomes](benchmarks/episodes.csv). This check runs without Docker or a model.

```sh
.venv/bin/python scripts/scorecard.py --check
```

These are historical measurements. Earlier releases trained the two controllers with different seeds. The current code pairs their seeds and uses a revised development suite. The CSV supports recomputing the aggregate statistics. It cannot replay the original model conversations or prove that a fresh run will produce the same results.

### Can the student learn to fix failed experiments?

I tested a second round of fine-tuning on fresh repair tasks and kept the base model. The selected adapter repeated writes more often and recovered from a smaller share of failed experiments. The reward comparison was inconclusive. The [follow-up study](experiments/fine-tuning/) includes the development decision, two training seeds, failure counts and paired results.

```sh
python3 experiments/fine-tuning/reproduce.py --check
```

## Test and extend

```sh
.venv/bin/python -m pytest -q -m "not docker"
.venv/bin/python -m pytest -q
.venv/bin/rlab tasks
.venv/bin/python scripts/make_tasks.py --check
.venv/bin/rlab check demo/hardcoded_cartpole.py --task cartpole-build
.venv/bin/rlab check demo/probe_cliffwalking.py --task cliffwalking-build
```

Both test commands exercise real calibration learners on the CPU. The full test suite also uses Docker. Use a dedicated local Docker engine with no other builder runs in progress. The two `rlab check` commands score a file in the sandbox without a model. The fixed CartPole controller fails the remapped run. The probing CliffWalking route solves both runs, but its learning check reports `independent`. For another Gymnasium environment, see [the custom task example](EVALUATION.md#try-another-environment). The public repository contains the implementation, reusable tests, demonstration scripts and numerical outcomes. Private run archives, model weights and cloud credentials are excluded.
