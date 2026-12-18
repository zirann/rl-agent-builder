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

## What changed after testing

**Who counts a training step?** A counter on a Python wrapper only sees calls through that wrapper. Code with direct access to Gymnasium could create a second simulator. I kept the simulator in a separate process inside the container. Every step now costs a round trip, but the trusted process decides when to stop and measures the return. In the [sandbox tests](tests/test_sandbox.py), the learner requests step 301 under a limit of 300. Another learner prints a return of 999. The first gets no extra transition and the second cannot set the score through its log.

**Could a fixed controller pass?** The [CartPole example](demo/hardcoded_cartpole.py) assumes which way action zero moves the cart. Reversing the labels exposes that assumption. A [CliffWalking program](demo/probe_cliffwalking.py) probes the controls and can still pass both runs. I kept the lower score to measure performance under both mappings. A separate short training run flags cases worth inspecting. An efficient learner could also pass that check with very little training.

**Could the task itself prevent a pass?** On Taxi, a list of starting states can make the target unreachable even for an optimal policy. The [task tests](tests/test_tasks.py) include a list where the best possible mean is 6.97 against a target of 7. The server must reject that list. Checking the best possible return works where we know the transition model. A reference learner failing on another task leaves the question open.

**What happens when the runner fails?** Retrying a completed job after a read error gives the model an extra chance. The [batch tests](tests/test_batch.py) distinguish an interrupted attempt from a record that cannot be read. A damaged record calls for inspection. A valid end event can restore a missing result. [Regrading](rlab/regrade.py) can then test another threshold on saved returns without paying for another model run. It cannot test how the model would respond to different feedback.

**Would I switch to the tuned model?** I kept the base model. The [historical comparison](README.md#recorded-results) shows why. Across the same 42 task and sample pairs, the tuned model solved four cases that the base model missed and lost three that the base solved. Both submitted 13 times. The change in mean reward was too uncertain to justify switching. In a [second study](experiments/fine-tuning/), I added examples of edits after failed experiments and tested a different loss. I picked one recipe on development tasks, then checked it against Base on separate repairs. I saw no reliable gain that justified switching.

You can check the paired outcomes from the repository root with Python alone. The two digits give the base and tuned solve flags in that order.

```sh
python3 - <<'PY'
import csv
from collections import Counter

with open("benchmarks/episodes.csv", newline="") as stream:
    rows = {(r["batch"], r["task_id"], r["sample"]): r["solved"]
            for r in csv.DictReader(stream)}
print(Counter(base + rows["E5", task, sample]
              for (batch, task, sample), base in rows.items() if batch == "E4"))
PY
```

## What the score misses

- A fixed policy can interact with the environment once and discard the result. Some controllers can infer the action mapping during evaluation. The [probing CliffWalking route](demo/probe_cliffwalking.py) plays a fixed opening, reads which state it reached and follows a hand-written path that solves both mappings. Even full reward on both runs cannot prove learning. The [fixed CartPole policy](demo/hardcoded_cartpole.py) is a negative control that fails the remapped run.
- Each solved submission also gets a [learning check](rlab/evaluation.py). The check retrains the same program on both mappings with the same seeds at 1% of the original budget, rounded down to at least one step. For a one-step task it reports an inconclusive result and skips the second run. Solving again is labeled `independent`: the solve did not need the full budget, which is what a controller that needs no learning shows. Running cleanly without solving at 1% is labeled `dependent`. That is consistent with a solve that needed training, but a random retrain can also fail. A program failure at the small budget proves nothing (`inconclusive`), and an infrastructure failure leaves the check `unavailable`. `result.json` records the check under `final` and `rlab check` prints it. It never changes the reward. In development calibration all eight reference learners read `dependent` and the probing route `independent`. The [random-direction CartPole controller](demo/random_direction_cartpole.py) shows a limit. It guesses its direction convention, passes both runs about one time in four and guesses again when retrained, so the check flagged only 1 of its 3 solves. A very sample-efficient learner also reads as `independent`, and a program can read its budget and behave differently. Switching the fixed CliffWalking route to action zero only at small budgets made the check label it `dependent` in three of three trials. This measures sensitivity to the budget. It cannot certify the learning algorithm.
- The 20 training tasks span five environments. The 14 test tasks mix five new repairs on those environments with nine tasks on Acrobot, CliffWalking and MountainCarContinuous, which are absent from the training split. The two groups differ in both environment and task mix. Comparing their scores alone cannot isolate the effect of seeing an environment in training. See [the task generator](scripts/make_tasks.py) for the injected defects, weak learners and split.
- The public salt makes the demo repeatable and its episode seeds predictable. For a fresh comparison, keep a randomly generated `RLAB_SEED_SALT` private and stable across both arms and resumes. Without a configured salt each server process generates its own. Use the same server for both arms and check the suite identities in `batch.json`.
- Use a dedicated local Docker engine and trusted operators. A lock file allows one writer per batch directory, and a second process or call is refused. Use a fresh output directory after changing model weights or server configuration. An edited script counts as a different model, but the runner cannot detect every change behind a reused path or URL. If report creation fails, the single-run CLI can exit with an error even after the result was written. Inspect the trace and result before retrying. If a complete, consistent trace ends with its final event and the result file is absent, resume rebuilds the result without running the episode again. An unreadable latest attempt, broken JSON or contradictory outcome stops that job with `record_error`. Its neighbors can finish and the batch command exits nonzero. Keep the attempt, resolve the storage problem and resume. Only a readable event prefix without a terminal outcome or result file counts as an interruption. After three attempts killed before any outcome, a job stops instead of starting another.
- Model errors and missing submissions are scored separately from infrastructure failures. The main evaluation and its learning check share 900 seconds of queue time. Each pass still has its own compute allowance. The client allows both passes, cleanup and a 30-second transport margin. If the diagnostic cannot get a slot, it is unavailable and the original score stands. Check the number planned, scored and excluded before comparing averages. Start-up inside a run has its own 30-second limit, and the training clock starts only when `agent.py` is about to run, so a slow start no longer uses the program's training time. A run records its start-up time once training begins and its training time once training ends; a run stopped by a deadline records only the phases it finished. Classification is still imperfect. For example, training and evaluation deadlines are wall-clock, so a busy machine can turn a slow program into a timeout. Inspect anomalous timeouts and the underlying trace. Treat generated reports as drafts.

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

After changing a floor, threshold or reward rule, run `rlab regrade` on the batch directory. The command reads the latest attempt for each job. A directory read failure is reported on the affected job. An unreadable batch root stops the operation. It needs no model or Docker.

- Before starting, the CLI checks the selected tasks against the server, including budgets, the reward floor and the success threshold. Each reset must return the expected task and configuration fingerprint before the first model request. The fingerprint covers the certified seed suite, tool limit, code, task registry and sandbox image identity reported at startup. A mismatch ends the job unscored. A remote server owns the tool limit. The CLI rejects nonpositive limits and slot counts.
- Summaries check both sides against the supplied tasks. When an earlier attempt is unreadable, the summary lists its path under the affected batch. Historical prompts supply the environment, task kind, scoring scale, training budget and final episode count. Old development trials could use the earlier ten-episode list. Checks on both runs still cover labels, budgets, returns and recorded run facts. The prompt alone cannot establish split membership. A batch without a client configuration cannot establish model identity across directories.
- The batch reader only includes job names ending in `__s` and a nonnegative sample number. Single runs can share the output directory. An untested overwrite occurs when a successful write replaces an earlier saved version before an experiment returns a verdict for that version. Reading the file or rejecting another write leaves the state unchanged.
- File versions advance on successful writes. A read, experiment or submission must refer to the current version, even on an interrupted attempt. Process metrics use the same events that passed validation. Early verdicts recorded no intervals. Two historical display variants explicitly suppressed them. That exception does not apply to new runs.
- Offline regrading allows a different reward floor or success threshold. It still checks the task, budgets, evaluation length and recorded run facts before applying the new rule.
- Before using an outcome, the reader checks the terminal status against the successful submit event, compares the recorded reward, version, program digest, verdict and learning check, and requires an existing result file to match the terminal event. New batch traces record the sample index. Each event has a SHA-256 checksum that includes the previous checksum. When a manifest exists, the chain starts with the configuration digest. This detects accidental edits within the saved prefix. Removing a suffix may look like a genuine interruption if the result file is also absent. Older traces lack that field, so a complete swap of two old samples of one task may be undetectable. If an older, superseded attempt is unreadable, the summary lists its index under `unreadable_prior_attempts` and omits it from the retry counts. A genuine empty submission counts as zero and appears in the `empty_submissions` count. There are no returns to rescore in that case.
- Regrading checks the run labels, budgets, episode counts and stored run facts against the task and the recorded verdict. Changes under a new rule are distinct from record errors. The `same` flag compares episode reward (within 1e-9) and solved status. A score change in the better run alone can leave both unchanged. An error makes the command exit nonzero and leaves other results available for inspection.
- The local operator is trusted. Checksums do not authenticate an operator. New records carry the environment ID, configuration, time limits and task identity. For old records the original prompt identifies the environment, budget and episode count. It cannot establish that every other configuration field stayed the same. The verifier checks the saved copies it reads. It cannot reconstruct a deleted directory, detect matching edits to every copy, or authenticate individual returns that preserve the recorded summaries. The exported Python file and reports are derived views. Regrading neither executes them nor repeats the learning check.

```sh
.venv/bin/rlab regrade runs/base runs/tuned --changed
```

For training, collect a separate teacher batch with `--split train --samples 4 --out runs/teacher`. Export successful teacher episodes, then run the optional single-GPU script in a separate CUDA environment with PyTorch, Transformers and PEFT supporting Qwen3.5. The training file contains model conversations. Keep it private. The script accepts a local checkpoint directory or [downloads the model snapshot](https://huggingface.co/docs/huggingface_hub/en/guides/download) before training. For repeated experiments, use the same pinned local checkpoint for training and serving.

```sh
.venv/bin/rlab export-sft runs/teacher --out runs/sft.jsonl
python cloud/train_lora.py --data runs/sft.jsonl --model Qwen/Qwen3.5-4B --out runs/student-lora
```

[Training](cloud/train_lora.py) turns each retained assistant reply into a prediction target with its preceding context. Export checks the saved conversation against the ordered model calls and tool replies, including repeated call IDs. Training weights the loss by target token count over each gradient accumulation window. These are the defaults; for ablations, `--targets first-solve` ends each trajectory at its first solved experiment, `--loss turn` gives every trained turn the same weight, `--recovery-weight` up-weights turns that answer a failed experiment, and `--steps` fixes the number of optimizer steps so that arms share one budget. The accepted recovery weight is between 1e-9 and 1e9. The trainer uses the last experiment verdict in the preceding tool group for recovery weighting and for `skip-after-solved`. Reading a file later in the same group does not cancel the verdict. Serving the adapter is a separate step. This repository does not provision GPUs.

## How to read the published comparison

The [CSV](benchmarks/episodes.csv) has one row per planned sample in four completed historical batches. The [scorecard](scripts/scorecard.py) checks task membership, missing or repeated samples and consistency of outcomes before computing the table. The comparison pairs the two student models on task and sample, then resamples tasks and samples within tasks. Three samples on one task are not three independent tasks.

The teacher solved 45 training episodes. The student solved one more test episode after training, while its mean reward declined slightly. The interval includes both improvement and deterioration. These data cannot establish an improvement or equivalence. The CSV can reproduce the published arithmetic. References in source comments to historical reports and validation artifacts describe development runs. These archives are excluded from this release. Assessing a particular model decision or verifying the original simulator return would require the private traces and programs.

Two later checks used those private traces and programs. Rescoring the stored results with the current scoring code (`rlab regrade`) reproduced all 105 recorded verdicts of submitted episodes. The learning check retrained the 94 solved programs with 1% of the budget: 93 ran cleanly without solving and 1 was inconclusive. Neither check can be repeated from the CSV.

## How to read the follow-up

The [fine-tuning study](experiments/fine-tuning/) asks whether extra repair examples helped Qwen3.5-4B recover. The earlier test set supplied the development tasks. Only the new repair set was reserved for confirmation. The [protocol](experiments/fine-tuning/protocol.md) explains how the examples overlap, which comparisons were secondary, and when partial results were visible.

Compare model variants within each study. The original and follow-up scores come from different task mixes and evaluation versions. The new [episode outcomes](experiments/fine-tuning/confirmatory-results.csv) and [behavior counts](experiments/fine-tuning/behavior-analysis.csv) share a key of model, task and sample. This lets you check, for example, whether repeated writes came from a few difficult tasks.
