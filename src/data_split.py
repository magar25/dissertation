
from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedGroupKFold

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "datasets" / "processed"
    / "prepared_doh.csv"
)

SPLIT_DIR = BASE_DIR / "datasets" / "splits"
REPORT_DIR = BASE_DIR / "outputs" / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

df = pd.read_csv(
    DATA_PATH,
    dtype={"feature_group_id": "string"}
)

print("=" * 60)
print("LEAKAGE-AWARE DATA PARTITIONING")
print("=" * 60)

print("Dataset shape:", df.shape)

required_columns = {
    "label",
    "tool",
    "feature_group_id"
}

if not required_columns.issubset(df.columns):
    raise ValueError(
        "Required metadata columns are missing."
    )

if df[list(required_columns)].isna().any().any():
    raise ValueError("Missing metadata values.")

# ==========================================
# 3. SEPARATE FEATURES AND METADATA
# ==========================================

metadata_columns = [
    "label",
    "tool",
    "feature_group_id"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata_columns
]

X = df[feature_columns]
y = df["label"]
tools = df["tool"]
groups = df["feature_group_id"]

print("Total records:", len(df))
print("Model features:", len(feature_columns))
print("Unique groups:", groups.nunique())

# ==========================================
# 4. CREATE GROUPED STRATIFIED FOLDS
# ==========================================

# 20 folds:
# 14 folds = approximately 70% training
# 3 folds  = approximately 15% validation
# 3 folds  = approximately 15% testing

splitter = StratifiedGroupKFold(
    n_splits=20,
    shuffle=True,
    random_state=RANDOM_STATE
)

folds = []

for _, fold_indices in splitter.split(
    X,
    tools,
    groups
):
    folds.append(fold_indices)

train_indices = np.concatenate(folds[:14])

validation_indices = np.concatenate(
    folds[14:17]
)

test_indices = np.concatenate(
    folds[17:20]
)

# ==========================================
# 5. CREATE DATA PARTITIONS
# ==========================================

train_df = df.iloc[
    train_indices
].copy()

validation_df = df.iloc[
    validation_indices
].copy()

test_df = df.iloc[
    test_indices
].copy()

# ==========================================
# 6. VERIFY NO RECORD OVERLAP
# ==========================================

assert not (
    set(train_indices) &
    set(validation_indices)
)

assert not (
    set(train_indices) &
    set(test_indices)
)

assert not (
    set(validation_indices) &
    set(test_indices)
)

assert (
    len(train_df) +
    len(validation_df) +
    len(test_df)
    == len(df)
)

print("\nRecord overlap check: PASSED")

# ==========================================
# 7. VERIFY NO FEATURE GROUP OVERLAP
# ==========================================

train_groups = set(
    train_df["feature_group_id"]
)

validation_groups = set(
    validation_df["feature_group_id"]
)

test_groups = set(
    test_df["feature_group_id"]
)

assert not (
    train_groups & validation_groups
)

assert not (
    train_groups & test_groups
)

assert not (
    validation_groups & test_groups
)

print("Feature group overlap check: PASSED")

# ==========================================
# 8. VERIFY CLASS AND TOOL REPRESENTATION
# ==========================================

expected_tools = set(df["tool"].unique())

for name, partition in {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}.items():

    if set(partition["tool"].unique()) != expected_tools:
        raise ValueError(
            f"{name}: Missing tunneling tool categories."
        )

    if set(partition["label"].unique()) != {0, 1}:
        raise ValueError(
            f"{name}: Missing binary class."
        )

print("Class and tool representation: PASSED")

# ==========================================
# 9. DISPLAY PARTITION INFORMATION
# ==========================================

partitions = {
    "Training": train_df,
    "Validation": validation_df,
    "Testing": test_df
}

summary = []

for name, partition in partitions.items():

    print("\n" + "=" * 50)
    print(name.upper())
    print("=" * 50)

    print("Total records:", len(partition))

    print(
        "Percentage:",
        round(len(partition) / len(df) * 100, 2)
    )

    print("\nBinary class distribution:")
    print(partition["label"].value_counts())

    print("\nTool distribution:")
    print(partition["tool"].value_counts())

    summary.append({
        "Partition": name,
        "Total_Records": len(partition),
        "Percentage": round(
            len(partition) / len(df) * 100, 2
        ),
        "Benign": (
            partition["label"] == 0
        ).sum(),
        "Malicious": (
            partition["label"] == 1
        ).sum(),
        "Unique_Groups": (
            partition["feature_group_id"].nunique()
        )
    })

# ==========================================
# 10. SAVE PARTITIONS
# ==========================================

train_df.to_csv(
    SPLIT_DIR / "train.csv",
    index=False
)

validation_df.to_csv(
    SPLIT_DIR / "validation.csv",
    index=False
)

test_df.to_csv(
    SPLIT_DIR / "test.csv",
    index=False
)

# ==========================================
# 11. SAVE PARTITION REPORT
# ==========================================

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    REPORT_DIR / "split_summary.csv",
    index=False
)

tool_distribution = pd.DataFrame({
    "Training": train_df["tool"].value_counts(),
    "Validation": validation_df["tool"].value_counts(),
    "Testing": test_df["tool"].value_counts()
}).fillna(0).astype(int)

tool_distribution.to_csv(
    REPORT_DIR / "split_tool_distribution.csv"
)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATA PARTITIONING COMPLETED")
print("=" * 60)

print(summary_df.to_string(index=False))

print("\nDataset partitions saved to:")
print(SPLIT_DIR)

print("\nReports saved to:")
print(REPORT_DIR)

print("\nNo identical feature groups overlap.")
