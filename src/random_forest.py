
from pathlib import Path
import time
import json

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    auc,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

SPLIT_DIR = BASE_DIR / "datasets" / "splits"

MODEL_DIR = BASE_DIR / "outputs" / "models"

METRIC_DIR = (
    BASE_DIR / "outputs" / "metrics"
    / "random_forest"
)

FIGURE_DIR = (
    BASE_DIR / "outputs" / "figures"
    / "random_forest"
)

for directory in [MODEL_DIR, METRIC_DIR, FIGURE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

print("=" * 60)
print("RANDOM FOREST - KNOWN TOOL EVALUATION")
print("=" * 60)

# ==========================================
# 2. LOAD DATA PARTITIONS
# ==========================================

train_df = pd.read_csv(
    SPLIT_DIR / "train.csv",
    dtype={"feature_group_id": "string"}
)

val_df = pd.read_csv(
    SPLIT_DIR / "validation.csv",
    dtype={"feature_group_id": "string"}
)

test_df = pd.read_csv(
    SPLIT_DIR / "test.csv",
    dtype={"feature_group_id": "string"}
)

print("\nTraining records:", len(train_df))
print("Validation records:", len(val_df))
print("Testing records:", len(test_df))

# ==========================================
# 3. VERIFY DATA LEAKAGE
# ==========================================

train_groups = set(train_df["feature_group_id"])
val_groups = set(val_df["feature_group_id"])
test_groups = set(test_df["feature_group_id"])

assert not train_groups.intersection(val_groups)
assert not train_groups.intersection(test_groups)
assert not val_groups.intersection(test_groups)

print("\nFeature group leakage check: PASSED")

# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

metadata = [
    "label",
    "tool",
    "feature_group_id"
]

feature_columns = [
    col for col in train_df.columns
    if col not in metadata
]

X_train = train_df[feature_columns]
X_val = val_df[feature_columns]
X_test = test_df[feature_columns]

y_train = train_df["label"]
y_val = val_df["label"]
y_test = test_df["label"]

print("\nNumber of features:", len(feature_columns))

# ==========================================
# 5. MISSING VALUE IMPUTATION
# ==========================================

imputer = SimpleImputer(
    strategy="median",
    keep_empty_features=True
)

# Fit only on training data

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=feature_columns
)

X_val = pd.DataFrame(
    imputer.transform(X_val),
    columns=feature_columns
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=feature_columns
)

print("Missing value imputation: COMPLETED")

# ==========================================
# 6. HYPERPARAMETER CONFIGURATIONS
# ==========================================

configurations = [
    {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 200,
        "max_depth": 20,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 300,
        "max_depth": 20,
        "min_samples_leaf": 4
    }
]

best_score = -1
best_model = None
best_params = None

tuning_results = []

# ==========================================
# 7. TRAIN AND TUNE RANDOM FOREST
# ==========================================

print("\nStarting hyperparameter tuning...")

total_start = time.perf_counter()

for index, params in enumerate(configurations, 1):

    print("\n" + "-" * 50)

    print(
        f"Configuration {index}/"
        f"{len(configurations)}"
    )

    print("Parameters:", params)

    start = time.perf_counter()

    model = RandomForestClassifier(
        **params,
        max_features="sqrt",
        min_samples_split=5,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)

    val_f1 = f1_score(
        y_val,
        val_pred,
        zero_division=0
    )

    val_macro_f1 = f1_score(
        y_val,
        val_pred,
        average="macro",
        zero_division=0
    )

    val_recall = recall_score(
        y_val,
        val_pred,
        zero_division=0
    )

    val_balanced_accuracy = balanced_accuracy_score(
        y_val,
        val_pred
    )

    elapsed = time.perf_counter() - start

    print("Validation F1:", val_f1)
    print("Validation Macro F1:", val_macro_f1)
    print("Validation Recall:", val_recall)
    print("Balanced Accuracy:", val_balanced_accuracy)
    print("Elapsed seconds:", round(elapsed, 2))

    tuning_results.append({
        "Configuration": index,
        **params,
        "Validation_F1": val_f1,
        "Validation_Macro_F1": val_macro_f1,
        "Validation_Recall": val_recall,
        "Validation_Balanced_Accuracy":
            val_balanced_accuracy,
        "Elapsed_Seconds": elapsed
    })

    # Select using validation macro F1
    # Both classes receive equal importance

    if val_macro_f1 > best_score:

        best_score = val_macro_f1
        best_model = model
        best_params = params.copy()

pd.DataFrame(tuning_results).to_csv(
    METRIC_DIR / "hyperparameter_results.csv",
    index=False
)

print("\nBest parameters:", best_params)
print("Best validation macro F1:", best_score)

# ==========================================
# 8. FINAL TESTING
# ==========================================

print("\nEvaluating independent test dataset...")

y_pred = best_model.predict(X_test)

y_prob = best_model.predict_proba(
    X_test
)[:, 1]

# ==========================================
# 9. PERFORMANCE METRICS
# ==========================================

tn, fp, fn, tp = confusion_matrix(
    y_test,
    y_pred,
    labels=[0, 1]
).ravel()

precision_curve, recall_curve, _ = (
    precision_recall_curve(y_test, y_prob)
)

results = {
    "Model": "Random Forest",
    "Experiment": "Known Tool",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1_Score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "Macro_F1": f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    ),
    "Balanced_Accuracy": balanced_accuracy_score(
        y_test, y_pred
    ),
    "ROC_AUC": roc_auc_score(
        y_test, y_prob
    ),
    "PR_AUC": auc(
        recall_curve, precision_curve
    ),
    "Average_Precision": average_precision_score(
        y_test, y_prob
    ),
    "False_Positive_Rate": fp / (fp + tn),
    "False_Negative_Rate": fn / (fn + tp),
    "True_Negatives": tn,
    "False_Positives": fp,
    "False_Negatives": fn,
    "True_Positives": tp
}

print("\n" + "=" * 60)
print("RANDOM FOREST TEST RESULTS")
print("=" * 60)

for metric, value in results.items():

    if isinstance(value, (float, np.floating)):
        print(f"{metric}: {value:.6f}")

    else:
        print(f"{metric}: {value}")

pd.DataFrame([results]).to_csv(
    METRIC_DIR / "known_tool_results.csv",
    index=False
)

# ==========================================
# 10. CLASSIFICATION REPORT
# ==========================================

report = classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Benign", "Malicious"],
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).T

report_df.to_csv(
    METRIC_DIR / "classification_report.csv"
)

print("\nClassification Report:")
print(report_df)

# ==========================================
# 11. PER-TOOL BASELINE PERFORMANCE
# ==========================================

tool_results = []

for tool in sorted(
    test_df.loc[test_df["label"] == 1, "tool"].unique()
):

    mask = (
        (test_df["label"] == 0) |
        (test_df["tool"] == tool)
    ).to_numpy()

    tool_y = y_test.to_numpy()[mask]
    tool_pred = y_pred[mask]

    tool_results.append({
        "Tool": tool,
        "Malicious_Samples": int((tool_y == 1).sum()),
        "Precision": precision_score(
            tool_y, tool_pred, zero_division=0
        ),
        "Recall": recall_score(
            tool_y, tool_pred, zero_division=0
        ),
        "F1_Score": f1_score(
            tool_y, tool_pred, zero_division=0
        )
    })

pd.DataFrame(tool_results).to_csv(
    METRIC_DIR / "known_per_tool_results.csv",
    index=False
)

# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    labels=[0, 1],
    display_labels=["Benign", "Malicious"],
    cmap="Blues",
    values_format="d"
)

plt.title("Random Forest - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "confusion_matrix.png",
    dpi=300
)

plt.close()

# ==========================================
# 13. ROC CURVE
# ==========================================

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    name="Random Forest"
)

plt.title("Random Forest - ROC Curve")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "roc_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 14. PRECISION-RECALL CURVE
# ==========================================

PrecisionRecallDisplay.from_predictions(
    y_test,
    y_prob,
    name="Random Forest"
)

plt.title("Random Forest - Precision Recall Curve")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "precision_recall_curve.png",
    dpi=300
)

plt.close()

# ==========================================
# 15. FEATURE IMPORTANCE
# ==========================================

importance = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": best_model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    METRIC_DIR / "feature_importance.csv",
    index=False
)

top_features = importance.head(15).sort_values(
    "Importance"
)

plt.figure(figsize=(10, 8))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Random Forest - Top 15 Features")
plt.xlabel("Impurity-based Feature Importance")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "feature_importance.png",
    dpi=300
)

plt.close()

# ==========================================
# 16. SAVE TRAINED MODEL
# ==========================================

joblib.dump(
    {
        "model": best_model,
        "imputer": imputer,
        "features": feature_columns,
        "best_params": best_params,
        "random_state": RANDOM_STATE
    },
    MODEL_DIR / "random_forest_known.pkl"
)

# Save complete selected hyperparameters

with open(
    METRIC_DIR / "best_parameters.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        best_model.get_params(),
        file,
        indent=4
    )

# ==========================================
# 17. SAVE TEST PREDICTIONS
# ==========================================

predictions = test_df[
    ["label", "tool", "feature_group_id"]
].copy()

predictions["Predicted_Label"] = y_pred
predictions["Malicious_Probability"] = y_prob

predictions.to_csv(
    METRIC_DIR / "test_predictions.csv",
    index=False
)

# ==========================================
# 18. FINAL SUMMARY
# ==========================================

total_elapsed = time.perf_counter() - total_start

print("\n" + "=" * 60)
print("RANDOM FOREST COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Best parameters:", best_params)
print("Total elapsed seconds:", round(total_elapsed, 2))

print("\nModel saved to:", MODEL_DIR)
print("Metrics saved to:", METRIC_DIR)
print("Figures saved to:", FIGURE_DIR)
