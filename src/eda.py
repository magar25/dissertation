
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "datasets" / "processed"
    / "prepared_doh.csv"
)

FIGURE_DIR = BASE_DIR / "outputs" / "figures" / "eda"
REPORT_DIR = BASE_DIR / "outputs" / "eda"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

# ==========================================
# 2. LOAD PREPROCESSED DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nDataset shape:", df.shape)

# Metadata must not be used as model features
metadata = [
    "label",
    "tool",
    "feature_group_id"
]

feature_columns = [
    col for col in df.columns
    if col not in metadata
]

print("Total model features:", len(feature_columns))

print("\nRetained features:")
for feature in feature_columns:
    print(feature)

# ==========================================
# 3. CLASS DISTRIBUTION
# ==========================================

class_counts = (
    df["label"].value_counts().sort_index()
)

print("\nClass distribution:")
print(class_counts)

class_counts.to_csv(
    REPORT_DIR / "class_distribution.csv"
)

plt.figure(figsize=(8, 6))

ax = sns.barplot(
    x=["Benign", "Malicious"],
    y=class_counts.reindex([0, 1]).values,
    hue=["Benign", "Malicious"],
    palette=["#2E8B57", "#4472C4"],
    legend=False
)

for container in ax.containers:
    ax.bar_label(container, fmt="%d")

plt.title("Distribution of Benign and Malicious DoH Traffic")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "01_class_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 4. CLASS DISTRIBUTION PIE CHART
# ==========================================

plt.figure(figsize=(8, 7))

plt.pie(
    class_counts.reindex([0, 1]).values,
    labels=["Benign", "Malicious"],
    autopct="%1.2f%%",
    colors=["#2E8B57", "#4472C4"],
    startangle=90,
    explode=[0.05, 0]
)

plt.title("Class Distribution After Preprocessing")

plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "02_class_distribution_pie.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. TUNNELING TOOL DISTRIBUTION
# ==========================================

malicious = df[df["label"] == 1]

tool_counts = malicious["tool"].value_counts()

print("\nMalicious tunneling tool distribution:")
print(tool_counts)

tool_counts.to_csv(
    REPORT_DIR / "malicious_tool_distribution.csv"
)

plt.figure(figsize=(11, 6))

ax = sns.barplot(
    x=tool_counts.values,
    y=tool_counts.index,
    color="#4472C4"
)

for container in ax.containers:
    ax.bar_label(container, padding=3, fmt="%d")

ax.margins(x=0.15)

plt.title("Malicious DoH Traffic by Tunneling Tool")
plt.xlabel("Number of Records")
plt.ylabel("Tunneling Tool")
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "03_tool_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. DESCRIPTIVE STATISTICS
# ==========================================

statistics = df[feature_columns].describe().T

statistics.to_csv(
    REPORT_DIR / "descriptive_statistics.csv"
)

print("\nDescriptive statistics:")
print(statistics)

# ==========================================
# 7. MISSING VALUE ANALYSIS
# ==========================================

missing = df[feature_columns].isna().sum()

missing = missing[missing > 0].sort_values(
    ascending=False
)

print("\nMissing feature values:")
print(missing)

missing.to_csv(
    REPORT_DIR / "missing_values.csv"
)

if not missing.empty:

    plt.figure(figsize=(12, 6))

    sns.barplot(
        x=missing.values,
        y=missing.index,
        color="#E69F00"
    )

    plt.title("Missing Values by Feature")
    plt.xlabel("Number of Missing Values")
    plt.ylabel("Network Flow Feature")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "04_missing_values.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 8. CORRELATION ANALYSIS
# ==========================================

correlation = df[feature_columns].corr()

correlation.to_csv(
    REPORT_DIR / "feature_correlation.csv"
)

plt.figure(figsize=(20, 17))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1,
    annot=False,
    square=True
)

plt.title(
    "Correlation Matrix of Network Flow Features"
)

plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()

plt.savefig(
    FIGURE_DIR / "05_correlation_heatmap.png",
    dpi=300
)

plt.close()

# ==========================================
# 9. INDIVIDUAL FEATURE DISTRIBUTIONS
# ==========================================

selected_features = [
    "Duration",
    "FlowBytesSent",
    "FlowBytesReceived",
    "FlowSentRate",
    "FlowReceivedRate",
    "PacketLengthVariance",
    "PacketLengthMean",
    "PacketLengthStandardDeviation"
]

selected_features = [
    col for col in selected_features
    if col in df.columns
]

plot_data = df.copy()

plot_data["TrafficClass"] = (
    plot_data["label"].map({
        0: "Benign",
        1: "Malicious"
    })
)

for feature in selected_features:

    plt.figure(figsize=(10, 6))

    temp = plot_data[
        [feature, "TrafficClass"]
    ].dropna().copy()

    # Log transformation for non-negative,
    # highly skewed features, visualization only.
    if not temp.empty and (temp[feature] >= 0).all():

        temp[feature] = np.log1p(temp[feature])
        xlabel = f"log(1 + {feature})"

    else:
        xlabel = feature

    sns.histplot(
        data=temp,
        x=feature,
        hue="TrafficClass",
        bins=60,
        stat="density",
        common_norm=False,
        element="step",
        fill=False
    )

    plt.title(f"Traffic Distribution: {feature}")
    plt.xlabel(xlabel)
    plt.ylabel("Density")
    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / f"distribution_{feature}.png",
        dpi=300
    )

    plt.close()

# ==========================================
# 10. FEATURE STATISTICS BY CLASS
# ==========================================

class_statistics = (
    df.groupby("label")[feature_columns]
    .agg(["mean", "median", "std"])
)

class_statistics.to_csv(
    REPORT_DIR / "feature_statistics_by_class.csv"
)

# ==========================================
# 11. DUPLICATE GROUP ANALYSIS
# ==========================================

group_sizes = df.groupby(
    "feature_group_id"
).size()

duplicate_groups = group_sizes[
    group_sizes > 1
]

print("\nIdentical feature groups:")
print("Total groups:", len(group_sizes))
print("Repeated groups:", len(duplicate_groups))
print("Rows in repeated groups:",
      duplicate_groups.sum())

# Identify groups containing conflicting labels
label_counts = df.groupby(
    "feature_group_id"
)["label"].nunique()

conflicting_groups = label_counts[
    label_counts > 1
]

print("Conflicting binary-label groups:",
      len(conflicting_groups))

tool_label_counts = df.groupby(
    "feature_group_id"
)["tool"].nunique()

mixed_tool_groups = tool_label_counts[
    tool_label_counts > 1
]

print("Mixed-tool groups:",
      len(mixed_tool_groups))

duplicate_report = pd.DataFrame({
    "Metric": [
        "Total feature groups",
        "Repeated feature groups",
        "Rows in repeated groups",
        "Conflicting binary-label groups",
        "Mixed-tool groups"
    ],
    "Value": [
        len(group_sizes),
        len(duplicate_groups),
        duplicate_groups.sum(),
        len(conflicting_groups),
        len(mixed_tool_groups)
    ]
})

duplicate_report.to_csv(
    REPORT_DIR / "duplicate_group_analysis.csv",
    index=False
)

# ==========================================
# 12. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Total records:", len(df))
print("Model features:", len(feature_columns))
print("Benign records:", (df["label"] == 0).sum())
print("Malicious records:", (df["label"] == 1).sum())

print("\nFigures saved to:", FIGURE_DIR)
print("Reports saved to:", REPORT_DIR)
