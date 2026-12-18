# F1 methods and limitations

This note reconstructs the plan, amendments and execution from the December 16, 2026 experiment records. F1 is the name of the follow-up study. Its primary metric is the **paired difference in mean reward**. The [results](README.md) and [reproduction script](reproduce.py) were prepared for publication afterward.

## Training data

The [task catalog](../../tasks/tasks.jsonl) has 20 training tasks in CartPole, MountainCar, FrozenLake, Taxi and Pendulum. DeepSeek Flash supplied the teacher conversations. Qwen3.5-4B learned to predict assistant replies, including tool calls, given the preceding conversation. This was supervised fine-tuning. Simulator returns helped select examples and evaluate the resulting model.

| Data | Complete conversations | Edits with context | How they entered the dataset |
| --- | ---: | ---: | --- |
| Original | 45 | 0 | All solved episodes in [E3](../../benchmarks/episodes.csv), out of 80 |
| Expanded | 58 | 56 | Added 13 solved improve-task runs and recovery examples from other training episodes |
| Filtered | 58 | 47 | Kept the original 45 and rechecked the additions across three training seeds |

One edit example uses the conversation up to the change and supervises only the selected reply. Its episode need not end in a successful submission. A full conversation contributes multiple targets. For example, B's 114 rows gave 617 targets from complete conversations and 56 single edits.

I compared consecutive experiments on different code after an unsuccessful trial. I kept the last write of the later version when it began to run, its score went from zero to positive, it gained at least 0.2, or it solved the task. I deduplicated edits by task and resulting code, capped them at six per task and limited extra complete Taxi improvement runs to four.

**Why recheck the additions?** The controller training seed could change between experiments. In 14 of 56 edits the training budget changed too. For the filtered data I compared versions with the same full budget and three matched seeds. A crash fix had to go from program failure to running on both mappings on all three seeds. A score improvement had to be positive on all three, with a mean gain of at least 0.1. An extra complete submission had to solve at least twice. Infrastructure errors were retried and excluded from labels.

The filter retained all 13 extra conversations, 22 crash fixes and 25 score improvements. Nine edits did not meet the criteria. The records do not isolate the effect of the budget. Some older recheck logs lack simulator or evaluation-list identifiers, which limits independent verification. The selected B recipe used the **expanded** set.

## Training runs

| Recipe | Data | Objective | Target replies per pass |
| --- | --- | --- | ---: |
| Base | None | Frozen Qwen3.5-4B | — |
| A2 | Original | Token | 478 |
| B | Expanded | Token | 673 |
| C | Original | Turn | 199 |
| D | Expanded | Turn | 341 |
| Bv | Filtered | Token | 664 |
| Dv | Filtered | Turn | 332 |

**Token** gives each supervised token equal weight. **Turn** averages loss within a reply and gives replies equal weight, with two changes. Full conversations stop at the first solved development result, retaining an immediate submission if present. A target reply gets double weight when the preceding tool message contains `Solved: no`. That historical text check counted 53 of D's 56 recovery examples. The [current trainer](../../cloud/train_lora.py) has since changed its verdict parsing.

I trained LoRA adapters on the language model's attention and MLP projections in bfloat16, with rank 16, alpha 32, dropout 0.05, AdamW, learning rate 0.0001, a short warmup and cosine decay. Each run used 116 updates of eight replies and a maximum length of 24,576 tokens. Equal updates gave unequal token exposure and repetition. For example, 928 draws cover C about 4.7 times and B about 1.4 times. The turn variants bundle three changes, so this comparison cannot separate their effects.

## Selection and confirmation

1. **Development.** Start from the 14 tasks in the earlier test split. Omit `acrobot-build`, `acrobot-improve`, `mcc-build` and `mcc-improve`, where the teacher had no solves. Run one sample per remaining task per model. Base and A2 are controls. Select the highest unrounded mean reward among B, C, D, Bv and Dv at seed 0. The tie preference starts with Dv then D. B won outright.
2. **Confirmation.** Test Base, A2 and the selected recipe at training seeds 0 and 1 on 16 new repair tasks. Each starter differs from a reference learner by one controlled edit. Each environment has a crash and a silent defect. A silent defect runs but can damage training or evaluation. The two samples per task are model episodes. Training seeds distinguish adapters.
3. **Scoring.** The historical evaluator used four shared sandbox slots, a public evaluation seed suite, at most 20 tool calls and 30 model replies. It retrained submissions with standard and remapped actions and took the lower score under the [scoring rule](../../EVALUATION.md#one-episode). Exhausting the session without submitting earns zero. The plan allowed two retries for unscored episodes and excluded incomplete pairs. All 70 development and 128 confirmation episodes scored on the first attempt.
4. **Estimation.** Subtract Base from B0 on each matched task and sample. Average within task and then across tasks. Draw 16 tasks with replacement, then resample the two paired differences within each drawn task. Repeat 2,000 times with Python's random seed 0. The 51st and 1,950th sorted estimates give the 95% interval. Subsets use their own task counts. The secondary seed average first combines B0 and B1 rewards for each key. These intervals describe task and sample variation with the fitted models held fixed. They do not estimate variation over arbitrary retraining seeds.

## What changed and what was visible

- The plan added Bv and Dv before development scoring. A2 and C had already started training when the preflight check was introduced. They were checked retrospectively. Bv and Dv were checked manually. The plan called for a second training seed for D. I have records for seven adapters including B1, with no verifiable D1 artifact. Only seed 0 entered development selection, and D did not advance.
- An early amendment excluded two crash tasks because the repaired reference missed the target on the submission seed. Before confirmation I restored all 16 tasks for the primary comparison and kept the 14-task subset as a sensitivity check. The two misses were `mountaincar-confirm-crash` and `acrobot-confirm-crash`.
- The primary comparison and sample count were fixed before confirmation. The development analysis script was committed after development jobs started. Partial confirmation results were viewed while B1 was running. The planned two-seed average was missing from the script and was added when B1 had completed 18 of 32 episodes. The analysis was open to interim inspection. No extra confirmation samples were taken. Secondary intervals have no multiplicity correction.
- Acrobot, CliffWalking and continuous MountainCar (`mcc`) were absent from the student training tasks. Some correct lines for 12 of 16 defects already appeared in training text. Short lines can match by chance. The study tests new defect combinations and gives limited evidence about generalization to unfamiliar code.

## Behavior counts

Each [behavior row](behavior-analysis.csv) joins to [one confirmation episode](confirmatory-results.csv) by `arm`, `task_id` and `sample`. The table pools event counts before division.

| Column in the report | Numerator and denominator |
| --- | --- |
| Ran | Episodes with a development experiment that ran on both mappings / all episodes |
| Repeats | Writes identical to the previous successful write / successful writes, including first writes |
| Recovered | Failed experiments followed by a different version that ran on both mappings / experiments that failed on either mapping |
| Improved | Runnable unsolved experiments followed by a different version scoring at least 0.05 higher / runnable unsolved experiments |
| Invalid | Invalid tool names or arguments / all tool calls |
| Budget sensitive | Solved submissions that ran but missed the target with 1% of training budget / solved submissions |
| Tokens | Mean prompt plus completion tokens per episode |
| Seconds | Mean episode wall time, including queueing |

A later experiment may use a different budget and seed. Recovery and improvement count any qualifying later experiment in the episode. Several failures may share one recovery. The budget check cannot certify how the policy learned. B1 mostly ran alone, so the lower wall time cannot establish a speed advantage.

## What can be reproduced

The CSVs preserve all scored outcomes and derived counts for the two stages. The script checks their SHA-256 snapshots with normalized line endings and recomputes the published tables. These checks detect changes to a local copy. They cannot authenticate the original runs. The training manifests, task starters for confirmation, raw transcripts, checkpoints and service configuration stay private. The released numbers describe the historical evaluator. A new run of today's repository may differ.
