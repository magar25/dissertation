
from pathlib import Path
import pandas as pd

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets" / "raw"

FILES = [
    "l2-total-add.csv",
    "l3-total-add.csv"
]


def inspect_dataset(filename):

    file_path = DATA_DIR / filename

    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    print("\n" + "=" * 70)
    print(f"DATASET: {filename}")
    print("=" * 70)

    df = pd.read_csv(file_path)

    print("\n1. DATASET DIMENSIONS")
    print("Total rows:", df.shape[0])
    print("Total columns:", df.shape[1])

    print("\n2. COLUMN NAMES")
    for i, column in enumerate(df.columns, start=1):
        print(f"{i}. {column}")

    print("\n3. FIRST FIVE RECORDS")
    print(df.head().to_string())

    print("\n4. DATA TYPES")
    print(df.dtypes)

    print("\n5. MISSING VALUES")
    print(df.isnull().sum())

    print("\n6. DUPLICATE RECORDS")
    print(df.duplicated().sum())

    print("\n7. POSSIBLE LABEL COLUMNS")

    for column in df.columns:

        unique_count = df[column].nunique()

        if unique_count <= 20:
            print(f"\nColumn: {column}")
            print(df[column].value_counts(dropna=False))

    print("\n8. NUMERICAL STATISTICS")
    print(df.describe().to_string())

    print("\nInspection completed successfully.")


if __name__ == "__main__":

    for filename in FILES:
        inspect_dataset(filename)
