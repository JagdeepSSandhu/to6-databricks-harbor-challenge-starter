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

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# Describe the exam_result column by its actual data values
df = spark.table("training.to6_challenge4_inputs.closed_returns")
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
    prepare(spark.table(CLOSED_TABLE))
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
    "deduction_missing",
]

train = spark.table("training.to6_c3_aa72a91315d8.model_train").toPandas()
valid = spark.table("training.to6_c3_aa72a91315d8.model_valid").toPandas()

LABEL_TO_INT = {"no change": 0, "change": 1}
INT_TO_LABEL = {0: "no change", 1: "change"}

# Adjust after Outcome 4 threshold tuning & Rule 7 capacity check
CHOSEN_THRESHOLD = 0.50
BASELINE_ACCURACY = 0.84517  # decimal scale [0.0, 1.0]; use 84.517 if comparing 0-100 scale
CAPACITY_LIMIT = 500 * .04
CANDIDATE_THRESHOLDS = [0.50, 0.60, 0.70, 0.80]


def prep_features(df: pd.DataFrame) -> pd.DataFrame:
  out = df.copy()
  out["deduction_missing"] = out["deduction_amt"].isna().astype(int)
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
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float
) -> dict[str, float]:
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
X_2023, y_2023, _ = prepare_labeled_xy(df_2023_raw)

models = {
    "logistic-regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "decision-tree": DecisionTreeClassifier(max_depth=3, random_state=0),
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
        "within_capacity": flagged <= CAPACITY_LIMIT,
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

chosen_candidate = best_choice["candidate"]
chosen_threshold = float(best_choice["threshold"])
chosen_model = fitted_models[chosen_candidate]

print(
    f"Selected: {chosen_candidate} @ threshold={chosen_threshold:.2f} | "
    f"2023 precision={best_choice['precision']:.4f}, recall={best_choice['recall']:.4f}, "
    f"flagged={int(best_choice['flagged_count'])} / {CAPACITY_LIMIT}"
)

# --- Log Each Candidate as Its Own MLflow Run & Export via Helper ---
mlflow.set_experiment(EXPERIMENT)
logged_runs = []

for name, estimator in fitted_models.items():
  probs_2023 = estimator.predict_proba(X_2023)[:, 1]
  run_metrics = score_predictions(y_2023, probs_2023, chosen_threshold)

  with mlflow.start_run(run_name=name) as run:
    mlflow.log_param("threshold", chosen_threshold)
    mlflow.log_param("positive_class", "change")
    mlflow.log_metrics(run_metrics)
    logged_runs.append({
        "run_id": run.info.run_id,
        "run_name": name,
        **run_metrics,
    })


    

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
  df_2024 = spark.table(NEW_TABLE).toPandas()

X_2024 = prep_features(df_2024)
df_2024["change_probability"] = chosen_model.predict_proba(X_2024)[:, 1]
df_2024["predicted_label"] = np.where(
    df_2024["change_probability"] >= chosen_threshold, "change", "no change"
)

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
    .sort_values(by="change_probability", ascending=False)
    .head(int(CAPACITY_LIMIT))[[*id_cols, "change_probability", "predicted_label"]]
    .reset_index(drop=True)
)

print(f"=== 2024 Group List ({len(group_list)} returns predicted 'change') ===")
display(group_list)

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

# Your work here.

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

# Your work here.