# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

The label is `exam_result` from the group's case records: `change` (1) or `no change` (0) for a
closed examination. An empty `exam_result` means the examination had not closed; it is neither
outcome and those returns are left out of learning and judging (rule 4). Source: notebook section 1
and the "Choose model features" cell (section 2), pinned `closed_returns` version 34.

| Tax year | change | no change | empty (excluded) |
|---|---|---|---|
| 2020 | 62 | 588 | 50 |
| 2021 | 77 | 573 | 50 |
| 2022 | 53 | 647 | 50 |
| 2023 | 95 | 905 | 60 |

Baseline: the majority class learned on the 2,000 closed-result returns from 2020-2022 is
`no change`. Always predicting `no change` scores **0.905 accuracy on the 1,000 closed-result
returns from 2023**. Every candidate must beat 0.905 on those returns (section 3 training cell).

## What the model learns from

Every feature below exists when a new return is filed, before anyone selects it (rule 1).

| Feature | Source field | Reason | Timing |
|---|---|---|---|
| `wages_amt` | Form 1040 body | income reported on the return | when filed |
| `wages_prior_year_amt` | previous year's Form 1040 body | change in wages from last year | already on file |
| `agi_amt` | Form 1040 body | adjusted gross income | when filed |
| `deduction_amt` | Form 1040 body | standard or itemized deduction | when filed |
| `total_tax_amt` | Form 1040 body | tax reported | when filed |
| `withholding_amt` | Form 1040 body | tax withheld | when filed |
| `prior_year_amended` | group's filing records | filer amended last year's return | before this return is filed |
| `withholding_missing` | derived from `withholding_amt` | 1 where the amount is empty | when filed |

Left out: `return_id` (identifier), `filer_zip` (where the filer lives, rule 2), `synthetic_group`
(rule 3), `posted_adjustment_amt` (written when the case closes, so it leaks the result),
`tax_year` (used only to split learn / judge / list), `exam_result` (the label).

Empty amounts: only `withholding_amt` has empty values (272 of 3,210 closed returns, 257 of them
with a closed result; 49 of the 500 new returns). Empty values are filled with 0 and flagged
`withholding_missing = 1`, so a missing amount and a true zero stay different. `deduction_amt` is
never empty.

## Two candidates, from the record

Both runs are in the MLflow experiment `week-04-challenge` and in `outputs/runs.csv`. Each records
the threshold, train years (2020-2022), judge year (2023), capacity, tie rule, seed and input
versions as parameters, and `tn`, `fp`, `fn`, `tp`, `precision`, `recall`, `accuracy` on its final
2023 flags as metrics.

| Run name | Run ID | Model | Accuracy (2023) | vs baseline 0.905 |
|---|---|---|---|---|
| `logistic-regression` | `d89804a81f214306a327420874ec4344` | standard scaler + logistic regression | 0.911 | +0.006 |
| `decision-tree` | `f250692860f64351a920b1b986fb4542` | decision tree, max depth 3, seed 0 | 0.909 | +0.004 |

Both runs are scored with the list filled to capacity (top 40 of the 1,000 closed-result returns
from 2023). Both beat the 0.905 baseline. Logistic regression is ahead of the tree on every count:
one more change caught (23 vs 22), one fewer no-change case opened (17 vs 18), and higher precision
(0.575 vs 0.550) and recall (0.242 vs 0.232).

## Which error costs more for this group, and the list

**Which error costs more for this group:** a missed change costs the group more than a no-change
examination. A missed change leaves the tax as filed and counts as missed in the director's yearly
report; a no-change examination costs about six examiner hours and the taxpayer's time, but the
examiners already have capacity for 4 returns in every 100.

**2023 counts for each candidate** (cell "Compare 2023 errors: policy threshold vs filling to
capacity"; 1,000 closed-result returns, 95 changes). The chosen policy is "fill to capacity"; the
0.80 rows show the stricter alternative that was rejected:

| Candidate | Policy | Flagged | TP (change caught) | FP (no-change opened) | FN (change missed) | TN | Precision | Recall |
|---|---|---|---|---|---|---|---|---|
| logistic-regression | threshold 0.80 | 1 | 1 | 0 | 94 | 905 | 1.000 | 0.011 |
| logistic-regression | fill to capacity (top 40) | 40 | 23 | 17 | 72 | 888 | 0.575 | 0.242 |
| decision-tree | threshold 0.80 | 2 | 2 | 0 | 93 | 905 | 1.000 | 0.021 |
| decision-tree | fill to capacity (top 40) | 40 | 22 | 18 | 73 | 887 | 0.550 | 0.232 |

**Chosen candidate and threshold:** `logistic-regression`, with the list filled to capacity (no
score floor: the notebook's `chosen_threshold = 0.0`, so the top-capacity returns are flagged).
Because missed changes cost more, the group should use every place it has: at 0.80 the list would
miss 94 of 95 changes, while filling to capacity catches 23 for 17 no-change cases (about 102
examiner hours). Between the two candidates at capacity, logistic regression catches the most
changes with the fewest no-change cases.

**Capacity:** 4 returns for every 100 scored, rounded down: **40** for the 1,000 closed-result
returns from 2023 and **20** for the 500 new returns from 2024. Capacity thresholds (score of the
40th / 20th return): logistic regression 2023 = 0.3753; decision tree 2023 = 0.4815; logistic
regression (chosen) 2024 = 0.3909.

**Ties at the cut:** for the chosen logistic regression, no returns share the score at the cut:
1 return sits exactly at the cutoff in 2023 and in 2024 (39 and 19 above it). The decision tree
would have 34 returns tied at its 2023 cutoff. In every case the list holds no more than capacity:
returns are ordered by score descending, then `return_id` ascending, and the first ones up to
capacity are taken.

**The 2024 list:** **20 returns** (the full capacity of 20 for 500 new returns), the rows with
`selected = 1` in `outputs/new_returns_list.csv`, in list order.

### Checks from the submitted notebook

Produced by the notebook cell "Export predictions and the check table" (section 4).

| Check | Years | Eligible rows / batch size | Run ID | Capacity | Capacity-score cutoff | Above cutoff | Equal to cutoff | Final flagged |
|---|---|---|---|---|---|---|---|---|
| Baseline: learn majority class (`no change`) | 2020-2022 | 2,000 | - | - | - | - | - | - |
| Baseline: measure accuracy (0.905) | 2023 | 1,000 | - | - | - | - | - | - |
| logistic-regression | 2023 | 1,000 | `d89804a81f214306a327420874ec4344` | 40 | 0.3753 | 39 | 1 | 40 |
| decision-tree | 2023 | 1,000 | `f250692860f64351a920b1b986fb4542` | 40 | 0.4815 | 30 | 34 | 40 |
| logistic-regression (chosen) | 2024 | 500 | `d89804a81f214306a327420874ec4344` | 20 | 0.3909 | 19 | 1 | 20 |

The same cell recomputes each run's confusion counts from `outputs/holdout_predictions.csv` and
checks that they match the metrics logged to MLflow; the check passed.

## Why a return is on the list

Return **HN-2024-0429** is first on the 2024 list with a score of 0.826: compared with an average
return, its wages (16,100), adjusted gross income (19,230) and deduction (48,530) pushed its score
up the most (+1.337, +1.272 and +1.109 in log-odds), and the amended prior-year return added
+0.399. These contributions only say what moved the model's score, not that anything on the return
is wrong; whether to open the return is an examiner's decision.

Source: section 5 cell using the given `pushes` helper (pushes in log-odds for logistic regression).

## Groups A and B

Chosen candidate's final flags on the same 1,000 closed-result returns from 2023 (section 5 cell):

| Group | Selected | Eligible closed-result returns | Rate |
|---|---|---|---|
| A | 28 | 663 | 4.22% |
| B | 12 | 337 | 3.56% |

Gap: **0.66 percentage points** (A selected at a higher rate). The examiner can see that the list
takes group A returns a little more often than group B, on 40 selections in total. `synthetic_group`
is not a feature, and this comparison alone cannot tell the group what caused the difference:
whether it comes from differences in the returns' amounts, from how the model scores them, or from
chance, nor whether the selected returns in each group are equally likely to have a change.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

- **Labelled data the group has:** none. The group keeps no past summaries marked good or bad.
- **Choice:** Prompting (a language model writes the cover-sheet summary).
- **Cost to build:** Writing and testing a prompt, rather than collecting and labelling summaries to train on; a couple of days of development time and a week to validate the results with the group.
- **Cost to run:** One model call per case, plus review time.
- **Harm of a wrong summary:** A wrong or invented detail could mislead the examiner about the case.
- **Data handling for any prompt:** Do not include any PII data that could be exposed.
- **Who checks the output:** The reviewing lead / intake lead (pre-assignment check) and the assigned examiner (against the source return and case records).
- **Reasons:** The model summarizes known case and return attributes into a readable briefing using explicit formatting and grounding rules, without requiring a labelled training corpus; it is easy to adjust as briefing templates evolve.

### Letters about paying over time, sent to one of three teams

- **Labelled data the group has:** 6,000 past letters, each marked with the team that answered it. About 40 new letters arrive each week.
- **Choice:** LLM can classify where to route the letter.
- **Cost to build:** Training and scoring a three-team classifier on held-out letters vs. writing a prompt; a few days of development time to deploy the agentic solution.
- **Cost to run:** About 40 letters a week (about 2,000 a year): one model call per letter, plus review time.
- **Harm of a letter sent to the wrong team:** It is delayed, not lost: it waits until that team sends it on.
- **Data handling for any prompt:** Don't include any PII data.
- **Who checks the output:** The intake coordinator / team leads, reviewing ambiguous or edge-case letters and running periodic quality spot-checks.
- **Reasons:** LLMs are a good time saver but can't be trusted without human review. Prompting is quicker to start than training a classifier on the 6,000 labelled letters, and the harm of a wrong answer is low: a misrouted letter is only delayed, not lost.

## Files and limits

**Files in `outputs/` for this report:** `runs.csv`, `holdout_predictions.csv` (2,000 rows: 1,000
per candidate), `new_returns_list.csv` (500 rows).

**Notebook source commit SHA:** TODO (full SHA of the commit used for the evidence run).
**Chosen MLflow run ID:** `d89804a81f214306a327420874ec4344` (`logistic-regression`). TODO: update
both run IDs if the evidence run creates new ones.

**Pinned inputs:** `training.to6_challenge4_inputs.closed_returns` version 34;
`training.to6_challenge4_inputs.new_returns` version 13 (read with `versionAsOf`).

**Environment:** serverless, Python 3.12.3; scikit-learn 1.7.2, MLflow 3.12.0, SHAP 0.49.1,
pandas 2.3.3, numpy 2.3.4. Seed 0 (decision tree `random_state`). Tie rule: score descending,
then `return_id` ascending. Rows sorted by `return_id` after reading.

**To regenerate the three CSVs:** open `notebook` in the Git folder on the assigned serverless
Python 3.12 environment; run all cells top to bottom (the `%pip install shap==0.49.1` cell, the
`restartPython` cell, then the rest). The setup cell sets the MLflow experiment
`/Users/<user>/week-04-challenge`; the pin cell fixes the input versions, seed and tie rule; the
training cell logs two fresh runs; the export helper writes `runs.csv`, and the cell "Export
predictions and the check table" writes the other two files under `outputs/`.

**What I could not check:** the side-task choices (prompting for the cover-sheet summary and for
routing letters) were not tested on real summaries or letters.
