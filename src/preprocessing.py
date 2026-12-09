
from pathlib import Path
import pandas as pd
import numpy as np
import re

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "datasets" / "raw"
PROCESSED_DIR = BASE_DIR / "datasets" / "processed"
OUTPUT_DIR = BASE_DIR / "outputs"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOAD DATASETS
# ==========================================

print("Loading datasets...")

df_l2 = pd.read_csv(RAW_DIR / "l2-total-add.csv")
df_l3 = pd.read_csv(RAW_DIR / "l3-total-add.csv")

df_l2.columns = df_l2.columns.str.strip()
df_l3.columns = df_l3.columns.str.strip()

print("Layer 2 shape:", df_l2.shape)
print("Layer 3 shape:", df_l3.shape)

# ==========================================
# 3. VERIFY LABELS
# ==========================================

df_l2["Label"] = (
    df_l2["Label"].astype("string")
    .str.strip().str.lower()
)

df_l3["Label"] = (
    df_l3["Label"].astype("string")
    .str.strip().str.lower()
)

print("\nLayer 2 labels:")
print(df_l2["Label"].value_counts(dropna=False))

print("\nLayer 3 labels:")
print(df_l3["Label"].value_counts(dropna=False))

# ==========================================
# 4. EXTRACT BENIGN TRAFFIC
# ==========================================

benign = df_l2[
    df_l2["Label"] == "benign"
].copy()

if benign.empty:
    raise ValueError(
        "No benign records found. "
        "Check the Layer 2 label distribution."
    )

benign["tool"] = "benign"
benign["label"] = 0

# ==========================================
# 5. EXTRACT MALICIOUS TRAFFIC
# ==========================================

expected_tools = {
    "dns2tcp",
    "dnscat2",
    "iodine",
    "dnstt",
    "tcp-over-dns",
    "tuns"
}

actual_tools = set(
    df_l3["Label"].dropna().unique()
)

if actual_tools != expected_tools:
    raise ValueError(
        f"Unexpected tool labels: {actual_tools}"
    )

if df_l3["Label"].isna().any():
    raise ValueError("Missing malicious tool labels.")

malicious = df_l3.copy()

malicious["tool"] = malicious["Label"]
malicious["label"] = 1

print("\nBenign records:", len(benign))
print("Malicious records:", len(malicious))

# ==========================================
# 6. VERIFY FEATURE SCHEMA
# ==========================================

if set(benign.columns) != set(malicious.columns):
    raise ValueError(
        "Layer 2 and Layer 3 columns do not match."
    )

# ==========================================
# 7. COMBINE DATASETS
# ==========================================

df = pd.concat(
    [benign, malicious],
    ignore_index=True
)

df = df.drop(columns=["Label"])

original_count = len(df)

print("\nCombined dataset:", df.shape)

# ==========================================
# 8. REMOVE EXACT DUPLICATES
# ==========================================

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates().reset_index(drop=True)

print("Exact duplicates removed:", duplicate_count)

# ==========================================
# 9. REMOVE LEAKAGE-PRONE FEATURES
# ==========================================

leakage_keys = {
    "sourceip",
    "destinationip",
    "sourceport",
    "destinationport",
    "timestamp",
    "flowid",
    "srcip",
    "dstip",
    "srcport",
    "dstport"
}

def normalize_name(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())

removed_columns = [
    col for col in df.columns
    if normalize_name(col) in leakage_keys
]

# Preserve original identifiers for leakage audit
audit = df[removed_columns + ["label", "tool"]].copy()

audit.to_csv(
    OUTPUT_DIR / "flow_metadata_audit.csv",
    index=False
)

df = df.drop(columns=removed_columns)

print("\nRemoved leakage-prone columns:")
print(removed_columns)

# ==========================================
# 10. VERIFY NUMERICAL FEATURES
# ==========================================

feature_columns = [
    col for col in df.columns
    if col not in ["label", "tool"]
]

for col in feature_columns:
    df[col] = pd.to_numeric(
        df[col], errors="raise"
    )

# ==========================================
# 11. HANDLE INVALID VALUES
# ==========================================

df[feature_columns] = df[
    feature_columns
].replace([np.inf, -np.inf], np.nan)

# Negative rate values cannot represent
# valid non-negative flow rates.

for col in ["FlowSentRate", "FlowReceivedRate"]:
    if col in df.columns:

        invalid_count = (df[col] < 0).sum()

        print(
            f"{col}: {invalid_count} negative values"
        )

        df.loc[df[col] < 0, col] = np.nan

# Missing values are retained for now.
# Imputation must be fitted on training data only.

print("\nMissing values after cleaning:")
print(df.isna().sum())

# ==========================================
# 12. CHECK IDENTICAL FEATURE VECTORS
# ==========================================

feature_duplicates = df.duplicated(
    subset=feature_columns,
    keep=False
).sum()

print(
    "\nRows sharing identical feature vectors:",
    feature_duplicates
)

# Create groups for identical feature vectors.
# These groups must not cross data partitions.

df["feature_group_id"] = (
    pd.util.hash_pandas_object(
        df[feature_columns],
        index=False
    ).astype(str)
)

# ==========================================
# 13. FINAL DATASET INFORMATION
# ==========================================

print("\nFinal dataset shape:", df.shape)
print("Number of model features:", len(feature_columns))

print("\nBinary class distribution:")
print(df["label"].value_counts())

print("\nTool distribution:")
print(df["tool"].value_counts())

# ==========================================
# 14. SAVE PROCESSED DATASET
# ==========================================

output_file = PROCESSED_DIR / "prepared_doh.csv"

df.to_csv(output_file, index=False)

# ==========================================
# 15. SAVE PREPROCESSING REPORT
# ==========================================

report = pd.DataFrame({
    "Metric": [
        "Original combined records",
        "Exact duplicates removed",
        "Final records",
        "Benign records",
        "Malicious records",
        "Retained model features",
        "Removed identifier columns",
        "Rows sharing identical features",
        "Missing feature values"
    ],
    "Value": [
        original_count,
        duplicate_count,
        len(df),
        (df["label"] == 0).sum(),
        (df["label"] == 1).sum(),
        len(feature_columns),
        len(removed_columns),
        feature_duplicates,
        df[feature_columns].isna().sum().sum()
    ]
})

report.to_csv(
    OUTPUT_DIR / "preprocessing_report.csv",
    index=False
)

df["tool"].value_counts().rename(
    "Records"
).to_csv(
    OUTPUT_DIR / "tool_distribution.csv"
)

pd.DataFrame({
    "Feature": feature_columns
}).to_csv(
    OUTPUT_DIR / "retained_features.csv",
    index=False
)

print("\n" + "=" * 50)
print("DATA PREPROCESSING COMPLETED")
print("=" * 50)

print("Saved dataset:", output_file)
print(report.to_string(index=False))
