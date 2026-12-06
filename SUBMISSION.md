# Report to the Harbor examination group

Complete this file in Databricks, at the root of your public fork of the Harbor starter. Keep its README.md as the task's navigation page. Write for the group's
manager; name the notebook section or export that holds each number. To hand in, commit and
push this file, `notebook.py` and your exports in `outputs/` to your fork's `main`, then submit
your fork's base URL, `main` and the final commit SHA in Classroom
([START_HERE.md](START_HERE.md), step 4).

## The group's result

What the label records; its counts before training; the accuracy every candidate must beat, and
on which returns.

## What the model learns from

Each feature kept: its source field, its reason, its timing. The columns left out, in one line.
How empty amounts were handled.

## Two candidates, from the record

The two runs (names and IDs), what each recorded, and how they compare with each other and with
the accuracy they must beat.

## Which error costs more for this group, and the list

Your sentence on which error costs more for this group, and why. For each candidate on the 2023
returns: the four counts, precision and recall. The candidate and threshold you chose and how
your sentence decided them; the group's capacity; whether returns share the score at the cut, and
how the group chooses between them so that the list holds no more than the capacity. The 2024
list: how many returns, and where it is. Give the capacity threshold for each year's eligible
batch. If you select fewer than capacity, report your stricter cutoff and use numbers from the 2023 results
to explain why a shorter list serves the group (for example, compare the errors at both cutoffs).

### Checks from the submitted notebook

Insert your notebook's table here. Show the actual years and eligible row counts for learning
and evaluating the majority baseline. For both candidates on 2023 and the chosen candidate on
2024, show batch size, capacity-score cutoff, counts above and equal to that cutoff, and the
final flagged count. Name the notebook cell that produced these values.

## Why a return is on the list

The top 2024 return, explained in two sentences an
examiner can read. Give its return ID as it appears in the new list. Refer to the model's
calculated contributions for that return and describe the main features and directions.

## Groups A and B

For each group, report selected / eligible closed-result returns in the 2023 holdout, its rate, and the gap in percentage points. Explain what the comparison tells the examiner and what remains unknown.

## Two tasks: trained model or prompting

For each task: your choice, your reasons by the labelled data the group has, the cost (to build,
and to run) and the harm of a wrong answer, and who checks the output.

### The cover-sheet summary

- **Labelled data the group has:** none. The group keeps no past summaries marked good or bad.
- **Choice:** TODO (your choice; the notebook's section 6 cell currently records prompting).
- **Cost to build and to run:** TODO (your words).
- **Harm of a wrong summary:** TODO (your words).
- **Data handling for any prompt:** TODO (your words).
- **Who checks the output:** TODO (your words).
- **Reasons:** TODO (your words, in full sentences).

### Letters about paying over time, sent to one of three teams

- **Labelled data the group has:** 6,000 past letters, each marked with the team that answered it. About 40 new letters arrive each week.
- **Choice:** TODO (your choice).
- **Cost to build and to run:** TODO (your words).
- **Harm of a letter sent to the wrong team:** it waits until that team sends it on.
- **Data handling for any prompt:** TODO (your words).
- **Who checks the output:** TODO (your words).
- **Reasons:** TODO (your words, in full sentences).

## Files and limits

The files under `outputs/` that belong to this report (not practice files). What
you could not check. Give the full notebook source commit SHA and chosen MLflow run ID.
List both pinned input versions, effective Python and model-library versions, seeds and tie rule,
and the Databricks steps/settings to regenerate the three CSVs from scratch.
