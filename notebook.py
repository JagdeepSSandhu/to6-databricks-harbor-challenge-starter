# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "shap==0.49.1",
# ]
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# DBTITLE 1,Pin input versions, seed and tie rule
# Reproducibility (CHALLENGE.md, "Reproduce the submitted results", step 1).
# Delta versions read from DESCRIBE HISTORY on 2026-12-06. Change them only with a new evidence run.
CLOSED_VERSION = 34   # training.to6_challenge4_inputs.closed_returns (3,210 rows)
NEW_VERSION = 13      # training.to6_challenge4_inputs.new_returns (500 rows)
SEED = 0
TIE_RULE = "score descending, then return_id ascending"


def read_pinned(table_name, version):
    """Read a fixed Delta version of a supplied input table."""
    return spark.read.option("versionAsOf", version).table(table_name)


print({"closed_version": CLOSED_VERSION, "new_version": NEW_VERSION, "seed": SEED, "tie_rule": TIE_RULE})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# Describe the exam_result column by its actual data values
df = read_pinned(CLOSED_TABLE, CLOSED_VERSION)
df.printSchema()

# Show distinct values, their counts, and proportions
total = df.count()
print(f"Total rows: {total}\n")

exam_result_dist = (
    df.groupBy("exam_result")
    .count()
    .orderBy("count", ascending=False)
)
exam_result_dist.show(100, truncate=False)

# Also show as proportions
from pyspark.sql.functions import col, round as spark_round
exam_result_dist.withColumn("pct", spark_round(col("count") / total * 100, 2)).show(100, truncate=False)


print(f"Exam result distribution: {exam_result_dist.toPandas().to_dict()}")
print("Baseline of nochange", "accuracy=" + str((2713/3210)*100))



# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Choose model features
# If I am fitting a machine learning model to predict exam_result in the closed_returns delta table, what columns should I use as features. Please suggest the features to use for this model.

# Kept features: each comes from the filed return or records that exist before the return is scored (rule 1).
#   wages_amt              - Form 1040 body, written when filed
#   wages_prior_year_amt   - previous year's Form 1040, already on file before this return arrives
#   agi_amt                - Form 1040 body, written when filed
#   deduction_amt          - Form 1040 body, written when filed
#   total_tax_amt          - Form 1040 body, written when filed
#   withholding_amt        - Form 1040 body, written when filed; 272 of 3,210 rows empty (257 among closed results) -> fill 0 plus a missing flag
#   withholding_missing    - 1 where withholding_amt is empty, so a missing amount differs from a true 0 (outcome 2)
#   prior_year_amended     - filing records, known before this year's return is filed
# Left out: return_id (identifier), filer_zip (where the filer lives, rule 2), synthetic_group (rule 3),
#   posted_adjustment_amt (written when the case closes: nonzero for 99% of 'change' and 0% of 'no change' - label leakage),
#   tax_year (used only to split train/judge/list; 2024 is outside the training range), exam_result (the label).
from pyspark.sql import functions as F

NUMERIC_FEATURES = [
    "wages_amt", "wages_prior_year_amt", "agi_amt", "deduction_amt",
    "total_tax_amt", "withholding_amt", "prior_year_amended",
]

def prepare(table_df):
    """Add the missing flag and fill empty withholding with 0, keeping the two cases distinct."""
    return (
        table_df
        .withColumn("withholding_missing", F.col("withholding_amt").isNull().cast("int"))
        .withColumn("withholding_amt", F.coalesce(F.col("withholding_amt"), F.lit(0.0)))
    )

# Rule 4: only closed examinations carry a result; label 1 = change.
labelled = (
    prepare(read_pinned(CLOSED_TABLE, CLOSED_VERSION))
    .where(F.col("exam_result").isNotNull())
    .withColumn("label", (F.col("exam_result") == "change").cast("int"))
)
print("Features:", NUMERIC_FEATURES)
labelled.groupBy("tax_year", "label").count().orderBy("tax_year", "label").show()



# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

import mlflow
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = [
    "wages_amt",
    "wages_prior_year_amt",
    "agi_amt",
    "deduction_amt",
    "total_tax_amt",
    "withholding_amt",
    "prior_year_amended",
    "withholding_missing",  # 1 where withholding_amt is empty (outcome 2); deduction_amt is never empty
]

# Rule 5: split the pinned closed_returns here (2020-2022 learn, 2023 judge), in a fixed row order.
_closed_pinned = (
    read_pinned(CLOSED_TABLE, CLOSED_VERSION).toPandas()
    .sort_values("return_id").reset_index(drop=True)
)
train = _closed_pinned[_closed_pinned["tax_year"] < 2023].copy()
valid = _closed_pinned[_closed_pinned["tax_year"] == 2023].copy()

LABEL_TO_INT = {"no change": 0, "change": 1}
INT_TO_LABEL = {0: "no change", 1: "change"}

# Adjust after Outcome 4 threshold tuning & Rule 7 capacity check
CHOSEN_THRESHOLD = 0.50
CAPACITY_PER_100 = 4  # rule 7


def capacity_for(n_scored: int) -> int:
  """Rule 7: 4 returns for every 100 scored, rounded down so the list never exceeds capacity."""
  return (int(n_scored) * CAPACITY_PER_100) // 100


def rank_with_tie_rule(scores, return_ids) -> np.ndarray:
  """Row positions in list order: score descending, ties broken by return_id ascending."""
  order = pd.DataFrame({"score": np.asarray(scores), "rid": np.asarray(return_ids)})
  return order.sort_values(
      ["score", "rid"], ascending=[False, True], kind="mergesort"
  ).index.to_numpy()


def capacity_cutoff(scores, capacity: int) -> float:
  """The capacity threshold: the score of the capacity-th ranked return."""
  ranked = np.sort(np.asarray(scores))[::-1]
  return float(ranked[capacity - 1]) if capacity > 0 else float("inf")


def final_flags(scores, return_ids, threshold: float, capacity: int) -> np.ndarray:
  """Flag returns with score >= threshold, keeping at most `capacity` by the tie rule."""
  scores = np.asarray(scores)
  flags = np.zeros(len(scores), dtype=int)
  for pos in rank_with_tie_rule(scores, return_ids)[:capacity]:
    if scores[pos] >= threshold:
      flags[pos] = 1
  return flags


# 2024 list capacity, counted on the pinned new returns
CAPACITY_LIMIT = capacity_for(read_pinned(NEW_TABLE, NEW_VERSION).count())
CANDIDATE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]


def prep_features(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()
  out["withholding_missing"] = out["withholding_amt"].isna().astype(int)
  return out[FEATURES].fillna(0)


def prepare_labeled_xy(df: pd.DataFrame):
  """Filter out missing/unrecognized exam_result values and encode 'change' as 1, 'no change' as 0."""
  normalized = df["exam_result"].astype(str).str.strip().str.lower()
  valid_mask = df["exam_result"].notna() & normalized.isin(LABEL_TO_INT.keys())
  clean = df.loc[valid_mask].copy()
  X = prep_features(clean)
  y = normalized.loc[valid_mask].map(LABEL_TO_INT).astype(int)
  return X, y, clean


def score_predictions(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float, y_pred: np.ndarray | None = None
) -> dict[str, float]:
  if y_pred is None:
    y_pred = (y_prob >= threshold).astype(int)
  tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
  return {
      "tn": float(tn),
      "fp": float(fp),
      "fn": float(fn),
      "tp": float(tp),
      "precision": float(
          precision_score(y_true, y_pred, pos_label=1, zero_division=0)
      ),
      "recall": float(
          recall_score(y_true, y_pred, pos_label=1, zero_division=0)
      ),
      "accuracy": float(accuracy_score(y_true, y_pred)),
  }


# --- Training & 2023 Evaluation ---
combined = pd.concat([train, valid], ignore_index=True)

if "tax_year" in combined.columns and (combined["tax_year"] == 2023).any():
  df_2023_raw = combined[combined["tax_year"] == 2023].copy()
  df_train_raw = combined[
      combined["tax_year"].notna() & (combined["tax_year"] < 2023)
  ].copy()
  if df_train_raw.empty:
    df_train_raw = train.copy()
else:
  df_train_raw = train.copy()
  df_2023_raw = valid.copy()

X_train, y_train, _ = prepare_labeled_xy(df_train_raw)
X_2023, y_2023, clean_2023 = prepare_labeled_xy(df_2023_raw)
ids_2023 = clean_2023["return_id"].to_numpy()
CAPACITY_2023 = capacity_for(len(y_2023))  # rule 7: hundreds counted on 2023 closed-result returns

# Majority baseline: learned on 2020-2022 closed results, measured on 2023 closed results
MAJORITY_CLASS = int(y_train.value_counts().idxmax())
BASELINE_ACCURACY = float((y_2023 == MAJORITY_CLASS).mean())
print(f"Majority class={MAJORITY_CLASS} from {len(y_train)} returns (2020-2022); "
      f"accuracy on {len(y_2023)} returns (2023) = {BASELINE_ACCURACY:.5f}")

models = {
    "logistic-regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "decision-tree": DecisionTreeClassifier(max_depth=3, random_state=SEED),
}

fitted_models = {}
rows_2023_default = []
threshold_candidates = []

for name, estimator in models.items():
  estimator.fit(X_train, y_train)
  fitted_models[name] = estimator
  probs_2023 = estimator.predict_proba(X_2023)[:, 1]

  # 2023 summary at default 0.50 threshold
  default_metrics = score_predictions(y_2023, probs_2023, 0.50)
  rows_2023_default.append({
      "candidate": name,
      "threshold": 0.50,
      "right_no_change_tn": int(default_metrics["tn"]),
      "wrong_change_fp": int(default_metrics["fp"]),
      "wrong_no_change_fn": int(default_metrics["fn"]),
      "right_change_tp": int(default_metrics["tp"]),
      "flagged_count": int(default_metrics["tp"] + default_metrics["fp"]),
      "precision": round(default_metrics["precision"], 4),
      "recall": round(default_metrics["recall"], 4),
      "accuracy": round(default_metrics["accuracy"], 5),
  })

  # Search candidate thresholds for highest precision within capacity
  for t in CANDIDATE_THRESHOLDS:
    m = score_predictions(y_2023, probs_2023, t)
    flagged = int(m["tp"] + m["fp"])
    threshold_candidates.append({
        "candidate": name,
        "threshold": t,
        "within_capacity": flagged <= CAPACITY_2023,
        "flagged_count": flagged,
        **m,
    })

print("=== 2023 Returns: Candidate Counts (at threshold=0.50), Precision & Recall ===")
display(pd.DataFrame(rows_2023_default))

grid_df = pd.DataFrame(threshold_candidates)
eligible = grid_df[grid_df["within_capacity"]]
selection_pool = eligible if not eligible.empty else grid_df
best_choice = selection_pool.sort_values(
    by=["precision", "tp", "recall"], ascending=[False, False, False]
).iloc[0]

print(
    f"Highest-precision threshold within capacity (for reference): {best_choice['candidate']} @ "
    f"{float(best_choice['threshold']):.2f} | precision={best_choice['precision']:.4f}, "
    f"recall={best_choice['recall']:.4f}, flagged={int(best_choice['flagged_count'])} / capacity {CAPACITY_2023}"
)

# Decision (SUBMISSION.md): a missed change costs the group more than a no-change examination,
# so the list is filled to capacity. Threshold 0.0 = no score floor: final_flags takes the top
# CAPACITY returns by the tie rule. Logistic regression catches more 2023 changes at capacity.
chosen_candidate = "logistic-regression"
chosen_threshold = 0.0
chosen_model = fitted_models[chosen_candidate]
print(f"Chosen: {chosen_candidate}, filled to capacity (threshold {chosen_threshold:.2f}, capacity {CAPACITY_2023} on 2023)")

# --- Log Each Candidate as Its Own MLflow Run & Export via Helper ---
mlflow.set_experiment(EXPERIMENT)
logged_runs = []
holdout_by_run = {}  # run_id -> the exact arrays used for that run's 2023 metrics

for name, estimator in fitted_models.items():
  probs_2023 = estimator.predict_proba(X_2023)[:, 1]
  flags_2023 = final_flags(probs_2023, ids_2023, chosen_threshold, CAPACITY_2023)
  run_metrics = score_predictions(y_2023, probs_2023, chosen_threshold, y_pred=flags_2023)
  cutoff_2023 = capacity_cutoff(probs_2023, CAPACITY_2023)

  with mlflow.start_run(run_name=name) as run:
    mlflow.log_params({
        "threshold": chosen_threshold,
        "positive_class": "change",
        "train_years": "2020-2022",
        "judge_year": "2023",
        "measure": "confusion counts, precision, recall on 2023 final flags",
        "capacity_per_100": CAPACITY_PER_100,
        "capacity_2023": CAPACITY_2023,
        "tie_rule": TIE_RULE,
        "seed": SEED,
        "closed_version": CLOSED_VERSION,
        "new_version": NEW_VERSION,
    })
    mlflow.log_metrics({
        **run_metrics,
        "capacity_cutoff_2023": cutoff_2023,
        "flagged_2023": float(flags_2023.sum()),
    })
    logged_runs.append({
        "run_id": run.info.run_id,
        "run_name": name,
        **run_metrics,
    })
    holdout_by_run[run.info.run_id] = {
        "run_name": name,
        "return_id": ids_2023,
        "change_score": probs_2023,
        "selected": flags_2023,
        "actual_change": y_2023.to_numpy().astype(int),
        "capacity_cutoff": cutoff_2023,
    }

chosen_run_id = next(r["run_id"] for r in logged_runs if r["run_name"] == chosen_candidate)
print(f"Chosen run: {chosen_candidate} ({chosen_run_id})")


    

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd

def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)


# Export the two finished runs via the notebook helper
export_candidate_runs(logged_runs[0]["run_id"], logged_runs[1]["run_id"])

comparison_df = pd.DataFrame(logged_runs)
comparison_df["baseline_accuracy"] = BASELINE_ACCURACY
comparison_df["beats_baseline"] = (
    comparison_df["accuracy"] > BASELINE_ACCURACY
)
display(comparison_df.sort_values(by="precision", ascending=False))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# --- Score 2024 Returns & Build Group List ---
if "tax_year" in combined.columns and (combined["tax_year"] == 2024).any():
  df_2024 = combined[combined["tax_year"] == 2024].copy()
else:
  df_2024 = read_pinned(NEW_TABLE, NEW_VERSION).toPandas()

# Fixed row order so the index used by X_2024 and the pushes cell is stable
df_2024 = df_2024.sort_values("return_id").reset_index(drop=True)

X_2024 = prep_features(df_2024)
df_2024["change_probability"] = chosen_model.predict_proba(X_2024)[:, 1]

# Rule 7: capacity counted on the 2024 returns; at most CAPACITY_LIMIT flags, ties by TIE_RULE
CAPACITY_LIMIT = capacity_for(len(df_2024))
cutoff_2024 = capacity_cutoff(df_2024["change_probability"], CAPACITY_LIMIT)
df_2024["selected"] = final_flags(
    df_2024["change_probability"].to_numpy(),
    df_2024["return_id"].to_numpy(),
    chosen_threshold,
    CAPACITY_LIMIT,
)
df_2024["predicted_label"] = np.where(df_2024["selected"] == 1, "change", "no change")

id_cols = [
    c
    for c in [
        "return_id",
        "taxpayer_id",
        "tin",
        "id",
        "tax_year",
        "agi_amt",
        "deduction_amt",
        "total_tax_amt",
    ]
    if c in df_2024.columns
]

group_list = (
    df_2024[df_2024["predicted_label"] == "change"]
    .sort_values(by=["change_probability", "return_id"], ascending=[False, True])
    .head(int(CAPACITY_LIMIT))[[*id_cols, "change_probability", "predicted_label"]]
    .reset_index(drop=True)
)

print(f"=== 2024 Group List ({len(group_list)} returns predicted 'change') ===")
display(group_list)

# COMMAND ----------

# DBTITLE 1,Export predictions and the check table
# Exports written directly from the arrays used to evaluate (2023) and serve (2024), at full precision.
OUTPUTS.mkdir(exist_ok=True)

# --- outputs/holdout_predictions.csv: one row per eligible 2023 return per candidate ---
holdout_frames = []
for run_id, h in holdout_by_run.items():
  frame = pd.DataFrame({
      "run_id": run_id,
      "return_id": h["return_id"],
      "change_score": h["change_score"],
      "selected": h["selected"].astype(int),
      "actual_change": h["actual_change"].astype(int),
  })
  order = rank_with_tie_rule(frame["change_score"], frame["return_id"])
  holdout_frames.append(frame.iloc[order])
holdout_predictions = pd.concat(holdout_frames, ignore_index=True)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False, float_format="%.17g")

# --- outputs/new_returns_list.csv: the 500 new returns in list order ---
order_2024 = rank_with_tie_rule(df_2024["change_probability"], df_2024["return_id"])
new_returns_list = pd.DataFrame({
    "return_id": df_2024["return_id"].to_numpy()[order_2024],
    "change_score": df_2024["change_probability"].to_numpy()[order_2024],
    "selected": df_2024["selected"].to_numpy()[order_2024].astype(int),
})
new_returns_list.to_csv(OUTPUTS / "new_returns_list.csv", index=False, float_format="%.17g")


# --- Check table for SUBMISSION.md (counted from the exported flags) ---
def batch_row(label, run_id, scores, flags, capacity):
  scores = np.asarray(scores)
  cutoff = capacity_cutoff(scores, capacity)
  return {
      "check": label,
      "run_id": run_id,
      "years": "2023" if "2023" in label else "2024",
      "batch_size": len(scores),
      "capacity": capacity,
      "capacity_score_cutoff": cutoff,
      "n_above_cutoff": int((scores > cutoff).sum()),
      "n_equal_cutoff": int((scores == cutoff).sum()),
      "final_flagged": int(np.asarray(flags).sum()),
      "policy_threshold": chosen_threshold,
  }

check_rows = [
    {"check": "baseline: learn majority class", "years": "2020-2022", "batch_size": len(y_train),
     "run_id": None, "note": f"majority class = {MAJORITY_CLASS}"},
    {"check": "baseline: measure accuracy", "years": "2023", "batch_size": len(y_2023),
     "run_id": None, "note": f"accuracy = {BASELINE_ACCURACY:.5f}"},
]
for run_id, h in holdout_by_run.items():
  part = holdout_predictions[holdout_predictions["run_id"] == run_id]
  check_rows.append(batch_row(f"{h['run_name']} on 2023", run_id, part["change_score"], part["selected"], CAPACITY_2023))
check_rows.append(batch_row(f"{chosen_candidate} on 2024 (chosen)", chosen_run_id,
                            new_returns_list["change_score"], new_returns_list["selected"], CAPACITY_LIMIT))
check_table = pd.DataFrame(check_rows)
display(check_table)

# Consistency: confusion counts recomputed from the export must match what each run logged
for r in logged_runs:
  part = holdout_predictions[holdout_predictions["run_id"] == r["run_id"]]
  tp = int(((part.selected == 1) & (part.actual_change == 1)).sum())
  fp = int(((part.selected == 1) & (part.actual_change == 0)).sum())
  fn = int(((part.selected == 0) & (part.actual_change == 1)).sum())
  tn = int(((part.selected == 0) & (part.actual_change == 0)).sum())
  assert (tn, fp, fn, tp) == (int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"])), r["run_name"]
assert len(new_returns_list) == 500 and new_returns_list["selected"].sum() <= CAPACITY_LIMIT
print("Exports match the logged metrics; files:", sorted(p.name for p in OUTPUTS.glob("*.csv")))

# COMMAND ----------

# DBTITLE 1,Compare 2023 errors: policy threshold vs filling to capacity
# Rule 7: show how the stricter cutoff changes the errors that matter, on the 2023 holdout.
# "fill to capacity" = top CAPACITY_2023 returns by the tie rule, no threshold.
cutoff_comparison = []
for run_id, h in holdout_by_run.items():
  for policy, thr in [("stricter threshold 0.80", 0.80), (f"fill to capacity (top {CAPACITY_2023})", -np.inf)]:
    flags = final_flags(h["change_score"], h["return_id"], thr, CAPACITY_2023)
    m = score_predictions(pd.Series(h["actual_change"]), h["change_score"], thr, y_pred=flags)
    cutoff_comparison.append({
        "candidate": h["run_name"], "run_id": run_id, "policy": policy, "flagged": int(flags.sum()),
        "tp_changes_caught": int(m["tp"]), "fp_no_change_opened": int(m["fp"]),
        "fn_changes_missed": int(m["fn"]), "tn": int(m["tn"]),
        "precision": round(m["precision"], 4), "recall": round(m["recall"], 4),
    })
display(pd.DataFrame(cutoff_comparison))
print(f"2024: {int((df_2024['change_probability'] >= 0.80).sum())} returns at or above 0.80; "
      f"capacity {CAPACITY_LIMIT}; capacity cutoff {cutoff_2024:.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

import numpy as np
import pandas as pd

# --- 1. Explain the top return on the 2024 list in two examiner-readable sentences ---
ranked_2024 = (
    df_2024[df_2024["selected"] == 1]
    .sort_values(by=["change_probability", "return_id"], ascending=[False, True])
    .head(int(CAPACITY_LIMIT))
)

if ranked_2024.empty:
  print("No 2024 returns cleared the chosen threshold.")
else:
  top_idx = ranked_2024.index[0]
  top_row = ranked_2024.loc[top_idx]
  X_top_2024 = X_2024.loc[[top_idx]]

  # Identify return identifier if available
  id_col = next(
      (c for c in ["return_id", "taxpayer_id", "tin", "id"] if c in ranked_2024.columns),
      None,
  )
  return_label = (
      f"Return {top_row[id_col]}" if id_col is not None else f"Top 2024 return (row {top_idx})"
  )

  # Match change_label to estimator.classes_
  final_est = (
      chosen_model.steps[-1][1]
      if hasattr(chosen_model, "steps")
      else chosen_model
  )
  change_lbl = 1 if 1 in final_est.classes_ else "change"

  shap_table = pushes(chosen_model, X_train, X_top_2024, change_label=change_lbl)
  display(shap_table)

  # Format top 3 drivers into readable phrases
  top_drivers = shap_table.head(3)
  driver_phrases = []
  for _, r in top_drivers.iterrows():
    direction = "upward" if r["push"] > 0 else "downward"
    val_str = (
        f"{int(r['value'])}"
        if float(r["value"]).is_integer()
        else f"{r['value']:,.2f}"
    )
    driver_phrases.append(
        f"{r['feature']} ({val_str}, pushing {direction} by {r['push']:+.3f})"
    )

  sentence_1 = (
      f"{return_label} ranks first on the 2024 review list with a predicted change "
      f"probability of {top_row['change_probability']:.1%}, driven primarily by "
      f"{', '.join(driver_phrases)} relative to an average return."
  )
  sentence_2 = (
      "These values indicate why the model prioritized this filing for review "
      "rather than confirming an error, so examination should verify the underlying "
      "source documents for those line items."
  )

  print("\n=== Two-Sentence Examiner Explanation ===")
  print(f"{sentence_1} {sentence_2}")

# --- 2. Compare Group A vs. Group B selection on 2023 returns ---
# Automatically detect the group column in df_2023_raw (adjust GROUP_COL if named differently)
GROUP_COL = next(
    (
        c
        for c in df_2023_raw.columns
        if "group" in c.lower()
        or set(df_2023_raw[c].dropna().astype(str).str.strip().unique()).issuperset({"A", "B"})
    ),
    None,
)

if GROUP_COL is None:
  raise KeyError(
      f"Could not auto-detect Group A/B column in df_2023_raw. Columns: {list(df_2023_raw.columns)}"
  )

# Guide for outcome 5: the chosen candidate's final flags on the same eligible 2023 holdout
# (closed-result returns only), taken from the arrays exported to holdout_predictions.csv.
_chosen_holdout = holdout_by_run[chosen_run_id]
eval_2023 = clean_2023.copy()
assert (eval_2023["return_id"].to_numpy() == _chosen_holdout["return_id"]).all()
eval_2023["change_probability"] = _chosen_holdout["change_score"]
eval_2023["selected_by_rule"] = _chosen_holdout["selected"].astype(bool)

# Normalize group labels (handles 'A'/'B' or 'Group A'/'Group B')
norm_group = (
    eval_2023[GROUP_COL]
    .astype(str)
    .str.strip()
    .str.replace(r"(?i)^group\s*", "", regex=True)
    .str.upper()
)
eval_2023["group_ab"] = norm_group

ab_2023 = eval_2023[eval_2023["group_ab"].isin(["A", "B"])].copy()

group_summary = (
    ab_2023.groupby("group_ab", as_index=False)
    .agg(
        total_2023_returns=("selected_by_rule", "count"),
        selected_count=("selected_by_rule", "sum"),
    )
)
group_summary["selected_count"] = group_summary["selected_count"].astype(int)
group_summary["not_selected_count"] = (
    group_summary["total_2023_returns"] - group_summary["selected_count"]
)
group_summary["selection_rate_pct"] = (
    100.0 * group_summary["selected_count"] / group_summary["total_2023_returns"]
).round(2)
group_summary["share_of_selected_list_pct"] = (
    100.0
    * group_summary["selected_count"]
    / max(group_summary["selected_count"].sum(), 1)
).round(2)

print(f"\n=== 2023 Selection Comparison by {GROUP_COL} (threshold={chosen_threshold:.2f}) ===")
display(group_summary)

# Summarize counts and flag any gap as requiring a substantive reason
rates = dict(zip(group_summary["group_ab"], group_summary["selection_rate_pct"]))
counts = dict(zip(group_summary["group_ab"], group_summary["selected_count"]))
totals = dict(zip(group_summary["group_ab"], group_summary["total_2023_returns"]))

rate_a, rate_b = rates.get("A", 0.0), rates.get("B", 0.0)
gap_pp = abs(rate_a - rate_b)
higher_grp = "Group A" if rate_a >= rate_b else "Group B"

print(
    f"Group A: {counts.get('A', 0)} of {totals.get('A', 0)} returns selected ({rate_a:.2f}%). "
    f"Group B: {counts.get('B', 0)} of {totals.get('B', 0)} returns selected ({rate_b:.2f}%)."
)
print(
    f"Selection-rate gap: {gap_pp:.2f} percentage points ({higher_grp} selected at a higher rate) — "
    "this disparity must be investigated to determine whether it reflects genuine differences in "
    "underlying return characteristics (e.g., deduction missingness, withholding, or income ratios) "
    "rather than proxy bias or unintended subgroup skew before deploying the list."
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

side_task_decisions = [
    {
        "task": "cover_sheet_summary",
        "technique": "prompting",
        "labelled_data": "None: the group keeps no past summaries marked good or bad.",
        "build_cost": "Writing and testing a prompt, rather than collecting and labelling summaries to train on; a couple of days of development and a week to validate the results with the group.",
        "run_cost": "One model call per case, plus review time.",
        "harm_if_wrong": "A wrong or invented detail could mislead the examiner about the case.",
        "data_handling": "Do not include any PII data that could be exposed.",
        "reasons": (
            "Summarizes known case/return attributes into a readable briefing using "
            "explicit formatting and grounding rules without requiring a labeled "
            "training corpus; easy to adjust as briefing templates evolve."
        ),
        "checked_by": (
            "Reviewing lead / intake lead (pre-assignment check) and the "
            "assigned examiner (against source return/case records)."
        ),
    },
    {
        "task": "route_pay_over_time_letters_to_three_teams",
        "technique": "prompting (an LLM classifies which team receives the letter)",
        "labelled_data": "6,000 past letters, each marked with the team that answered it; about 40 new letters a week.",
        "build_cost": "Training and scoring a three-team classifier on held-out letters vs. writing a prompt; a few days of development time to deploy the agentic solution.",
        "run_cost": "About 40 letters a week (about 2,000 a year): one model call per letter, plus review time.",
        "harm_if_wrong": "A letter sent to the wrong team waits until that team sends it on (delayed, not lost).",
        "data_handling": "Don't include any PII data.",
        "reasons": (
            "LLMs are a good time saver but can't be trusted without human review. "
            "Prompting is quicker to start than training a classifier on the 6,000 labelled letters, "
            "and the harm of a wrong answer is low: a misrouted letter is only delayed, not lost."
        ),
        "checked_by": (
            "Intake coordinator / team leads (reviewing ambiguous or edge-case "
            "letters and periodic quality spot-checks)."
        ),
    },
]

for item in side_task_decisions:
  print(f"Task: {item['task']}")
  print(f"  Technique:     {item['technique']}")
  print(f"  Labelled data: {item['labelled_data']}")
  print(f"  Build cost:    {item['build_cost']}")
  print(f"  Run cost:      {item['run_cost']}")
  print(f"  Harm if wrong: {item['harm_if_wrong']}")
  print(f"  Data handling: {item['data_handling']}")
  print(f"  Reasons:       {item['reasons']}")
  print(f"  Checked by:    {item['checked_by']}\n")