
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(
    BASE_DIR / "datasets" / "processed_training_data.csv"
)

# Select the 18 numerical URL features
feature_names = [
    column for column in data.columns
    if column not in ["URL", "label"]
]

print("\nDATASET FEATURE COLLISION ANALYSIS")
print("=" * 60)

# Group records that have identical feature values
grouped = data.groupby(
    feature_names,
    dropna=False
)["label"].agg(["size", "nunique"])

# Feature combinations associated with both labels
mixed_groups = grouped[grouped["nunique"] > 1]

# Count records belonging to these ambiguous groups
mixed_records = data.groupby(
    feature_names,
    dropna=False
)["label"].transform("nunique") > 1

print("Total dataset records:", len(data))
print("Unique feature combinations:", len(grouped))
print("Feature combinations with both labels:", len(mixed_groups))
print("Records in ambiguous combinations:", mixed_records.sum())

if len(mixed_groups) > 0:
    print("\nEXAMPLES OF AMBIGUOUS FEATURE COMBINATIONS:")

    for features, group in data.groupby(
        feature_names,
        dropna=False
    ):
        if group["label"].nunique() > 1:
            print("\nLabel distribution:")
            print(
                group["label"]
                .map({0: "Phishing", 1: "Legitimate"})
                .value_counts()
            )

            print("Example URLs:")
            print(group["URL"].head(5).to_list())

            if mixed_groups.index.get_loc(features) >= 9:
                break
else:
    print("\nNo conflicting labels for identical feature combinations.")
