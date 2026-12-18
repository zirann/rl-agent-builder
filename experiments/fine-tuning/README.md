# Can a small coding model learn to recover from a failed experiment?

**I kept the base Qwen3.5-4B model.** Giving it more examples of how to repair a learner looked promising during development. On a separate set of repair tasks, the selected adapter solved fewer cases than the base model. The uncertainty in the reward difference leaves room for either a loss or a gain.

This is a retrospective report on runs completed December 16, 2026. It extends the [first comparison](../../README.md#recorded-results). The follow-up uses new adapters and a separate confirmation set.

## What happened on new repairs?

I gave the model a broken Python learner. For each of eight environments, one defect caused a crash and one let the program run with incorrect behavior. Each model got two attempts per task. Every submission trained from scratch with two action mappings. The lower normalized score on hidden episodes determined the reward. An episode that ended without a submission earned zero. All 128 attempts received scores.

**B0 vs Base was the primary test.** B0 and B1 use the same recipe with different training seeds. A2 repeats the original training recipe with a fresh adapter.

<!-- f1-confirmation -->
| Model | Submitted | Solved | Mean reward | Difference vs Base [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Base | 15/32 | 14/32 | 0.4687 | — |
| B0 | 12/32 | 11/32 | 0.3706 | -0.098 [-0.344, +0.147] |
| B1 | 10/32 | 9/32 | 0.3103 | -0.158 [-0.408, +0.094] |
| A2 | 8/32 | 8/32 | 0.2500 | -0.219 [-0.437, -0.031] |
| B seed average | — | — | — | -0.128 [-0.328, +0.076] |
<!-- f1-confirmation -->

The comparison pairs the same task and sample across models. The intervals resample tasks and then samples within each task. A2's interval falls below zero in a secondary comparison without a multiple-comparison adjustment. The two-seed result averages paired rewards before subtraction. There is no combined submission or solve decision.

## Why I selected B

In the first study I trained on successful conversations. That leaves a practical question. When a program crashes halfway through a session, has the student seen enough examples of what to do next?

I tried adding both complete solutions and single repairs, changing how much weight each reply received, and checking candidate edits again under matched conditions. The [protocol](protocol.md) describes the data, filtering, training budget and selection rule.

<!-- f1-development -->
| Recipe | Submitted | Solved | Mean reward |
| --- | ---: | ---: | ---: |
| Base | 4/10 | 4/10 | 0.4000 |
| A2 | 5/10 | 4/10 | 0.4000 |
| B | 5/10 | 4/10 | 0.4718 |
| C | 4/10 | 4/10 | 0.4000 |
| D | 3/10 | 3/10 | 0.3000 |
| Bv | 4/10 | 4/10 | 0.4000 |
| Dv | 3/10 | 3/10 | 0.3000 |
<!-- f1-development -->

B and Base each solved four tasks. They solved different sets. B also submitted a partial solution on `cartpole-repair-c` worth 0.718, which accounts for its entire lead in mean reward. This was a narrow basis for choosing a model. I used the development scores only to choose the recipe.

## What the model did after an error

<!-- f1-behavior -->
| Model | Ran | Repeats | Recovered | Improved | Invalid | Budget sensitive | Tokens | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base | 30/32 | 10/186 | 50/84 | 17/95 | 3/420 | 14/14 | 141,606 | 186.1 |
| A2 | 24/32 | 97/297 | 27/105 | 17/78 | 0/534 | 8/8 | 151,106 | 175.5 |
| B0 | 28/32 | 61/244 | 39/99 | 26/90 | 1/492 | 11/11 | 123,954 | 176.5 |
| B1 | 24/32 | 155/308 | 22/90 | 6/58 | 0/494 | 9/9 | 136,002 | 85.8 |
<!-- f1-behavior -->

A repeated write replaces the file with exactly the same contents as the previous successful write. Recovery means a failed experiment was followed at some point by a different version that ran under both mappings. A single working edit can count for several earlier failures. The [column definitions](protocol.md#behavior-counts) explain each denominator and the unequal queue times.

Both B runs repeated more writes and recovered from a smaller share of failed experiments than Base. The events cluster within tasks. Three tasks account for 67 of B1's 155 repeats. B0 also improved more often after a runnable but unsolved experiment. The outcome depends on what kind of failure we measure.

One hypothesis is that predicting a whole file rewards reproducing unchanged lines. This study did not isolate that mechanism. I would next compare a full-file target with an edit-only target on the same failed programs, apply both edits through the same interface, and check recovery on the very next experiment.

## How sensitive was the result to task choice?

<!-- f1-subsets -->
| Subset | Pairs | B0 vs Base [95% interval] |
| --- | ---: | ---: |
| Reference solved | 28 | -0.107 [-0.357, +0.143] |
| Crash | 16 | -0.259 [-0.571, +0.090] |
| Silent | 16 | +0.062 [-0.250, +0.375] |
| Environments held out of training | 12 | -0.167 [-0.500, +0.167] |
| Familiar environments | 20 | -0.057 [-0.400, +0.243] |
<!-- f1-subsets -->

Two reference fixes missed the threshold on their submission seed. Keeping all tasks was the primary analysis. Restricting the comparison to the other fourteen did not change the decision. These small subsets overlap. Even a new defect can share code with a training example.

## Check the numbers

Run this from the repository root with Python 3.11 or later. It uses the standard library and runs offline.

```sh
python3 experiments/fine-tuning/reproduce.py --check
```

The [script](reproduce.py) checks the released CSV snapshots, matches the planned samples, repeats model selection and recomputes the four tables. Inspect the [development episodes](ablations.csv), [confirmation episodes](confirmatory-results.csv) and [per-episode behavior counts](behavior-analysis.csv). The [protocol and limitations](protocol.md) cover the timing of the analysis change and the scope of these checks.

The public files let you audit the arithmetic. Replaying the sessions, verifying how a raw return was measured or retraining these exact adapters would require the private trajectories, training data and model artifacts.
