# Evaluating a coding agent that trains a controller

A user has a Taxi learner that rarely delivers its passenger. Can a coding agent diagnose the problem, test a change and leave a program that works when retrained? This asks two different questions. How well does the controller drive? What did the coding agent do to get there?

## One episode

The [CS329Z evaluation assignment](https://cs329z.stanford.edu/logistics) describes an evaluation in terms of a request, environment, stopping criteria and scorer. This repository implements those parts in Python.

| Part | Example with `taxi-improve` |
|---|---|
| Request | Improve a supplied learner under a training budget of 50,000 Gymnasium steps per run. The target mean return is 7. |
| Environment | One OpenEnv session holds `agent.py`. The model can call `read_file`, `write_file`, `run_experiment` and `submit`. The [harness](rlab/harness.py) handles model messages. The [environment](rlab/environment.py) owns the file and the budget. |
| Stop | Submission ends the episode. The defaults also cap the episode at 20 tool calls and 30 model turns. A model that runs out of chances without submitting earns zero. |
| Scorer | On submission the [verifier](rlab/tasks.py) starts training again on two action mappings and evaluates the resulting policies on separate final episodes. The smaller of the two normalized scores is the reward. |

For each mapping the score is `clip((mean_return - floor) / (solved - floor), 0, 1)`. Both mean returns must reach the target to count as solved. The [environment registry](rlab/envs.py) records the floor, target, budgets and episode counts. In this version the two mappings share a training seed. On Taxi each mapping gets 100 evaluation episodes, both during development and at submission. Development and final evaluation use different seed sets. Across development experiments the training seed changes, so a change between trials might reflect training variation.

A program implements `train(env, budget, seed)` and returns a controller with `act(obs)`. The trusted process owns Gymnasium and measures returns. A separate process runs the submitted Python. Inspect [a reference learner](tasks/references/taxi_dyna_q.py) and [the sandbox](sandbox/) for the contract. The generated narrative has no vote in scoring.

## What the score misses

- A fixed policy can interact with the environment once and discard the result. Some controllers can infer the action mapping during evaluation. Even full reward on both runs cannot prove learning. Compare the same program with its updates disabled, inspect its training behavior and report that evidence separately. The [fixed CartPole policy](demo/hardcoded_cartpole.py) is a negative control.
- The 20 training tasks span five environments. The 14 test tasks mix five new repairs on those environments with nine tasks on Acrobot, CliffWalking and MountainCarContinuous, which are absent from the training split. The two groups differ in both environment and task mix. Comparing their scores alone cannot isolate the effect of seeing an environment in training. See [the task generator](scripts/make_tasks.py) for the injected defects, weak learners and split.
- The public salt makes the demo repeatable and its episode seeds predictable. For a fresh comparison, keep a randomly generated `RLAB_SEED_SALT` private and stable across both arms and resumes. Without a configured salt each server process generates its own. Use the same server for both arms and check the suite identities in `batch.json`.
- Use a dedicated local Docker engine and trusted operators. Run only one writer per batch directory. Use a fresh output directory after changing scripts, model weights or server configuration. If report creation fails, the single-run CLI can exit with an error even after the result was written. Inspect the trace and result before retrying. The runner cannot detect every change behind a reused path or URL. Inspect interrupted attempts before resuming. A trace can contain a final event without a corresponding completed result file.
- Model errors and missing submissions are scored separately from infrastructure failures. Check the number planned, scored and excluded before comparing averages. Classification is imperfect. For example, startup overhead can consume a time budget. Inspect anomalous timeouts and the underlying trace. Treat generated reports as drafts.

## Try another environment

After the [installation steps](README.md#run-the-demo), try a deterministic 8×8 FrozenLake map. Ad hoc tasks use the in-process server and require an environment available in the sandbox. The scripted run reached reward 1 with the public salt. Other training seeds can miss the goal during exploration.

```sh
RLAB_PUBLIC_SALT=1 .venv/bin/rlab run --env-id FrozenLake-v1 \
  --env-kwargs '{"map_name":"8x8","is_slippery":false}' --solved 1 \
  --model scripted:demo/frozenlake8x8_scripted.json --no-narrative --out runs/custom
```

## Compare two coding models

Use this example with your own tool-calling servers. Set `BASE` and `TUNED` to model specifications in the format `openai:MODEL@URL`. Start the environment server in one terminal and leave it running.

```sh
.venv/bin/rlab serve --port 8765 --slots 4
```

In a second terminal, use distinct output directories. This launches real model requests. Concurrency bounds simultaneous coding sessions. CPU slots bound concurrent sandbox jobs.

```sh
.venv/bin/rlab batch --server http://127.0.0.1:8765 --model "$BASE" \
  --split test --samples 3 --concurrency 8 --out runs/base
.venv/bin/rlab batch --server http://127.0.0.1:8765 --model "$TUNED" \
  --split test --samples 3 --concurrency 8 --out runs/tuned
.venv/bin/rlab summarize runs/tuned --compare runs/base
```

For training, collect a separate teacher batch with `--split train --samples 4 --out runs/teacher`. Export successful teacher episodes, then run the optional single-GPU script in a separate CUDA environment with PyTorch, Transformers and PEFT supporting Qwen3.5. The training file contains model conversations. Keep it private. The script accepts a local checkpoint directory or [downloads the model snapshot](https://huggingface.co/docs/huggingface_hub/en/guides/download) before training. For repeated experiments, use the same pinned local checkpoint for training and serving.

```sh
.venv/bin/rlab export-sft runs/teacher --out runs/sft.jsonl
python cloud/train_lora.py --data runs/sft.jsonl --model Qwen/Qwen3.5-4B --out runs/student-lora
```

[Training](cloud/train_lora.py) turns each retained assistant reply into a prediction target with its preceding context. It weights the loss by target token count over each gradient accumulation window. Serving the adapter is a separate step. This repository does not provision GPUs.

## How to read the published comparison

The [CSV](benchmarks/episodes.csv) has one row per planned sample in four completed historical batches. The [scorecard](scripts/scorecard.py) checks task membership, missing or repeated samples and consistency of outcomes before computing the table. The comparison pairs the two student models on task and sample, then resamples tasks and samples within tasks. Three samples on one task are not three independent tasks.

The teacher solved 45 training episodes. The student solved one more test episode after training, while its mean reward declined slightly. The interval includes both improvement and deterioration. These data cannot establish an improvement or equivalence. The CSV can reproduce the published arithmetic. References in source comments to historical reports and validation artifacts describe development runs. These archives are excluded from this release. Assessing a particular model decision or verifying the original simulator return would require the private traces and programs.
