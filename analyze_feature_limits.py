
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

data = pd.read_csv(
    BASE_DIR / "datasets" / "processed_training_data.csv"
)

feature_names = [
    column for column in data.columns
    if column not in ["URL", "label"]
]

# Count each label within identical feature combinations
grouped = data.groupby(feature_names)["label"].value_counts().unstack(fill_value=0)

# Ensure both label columns exist
grouped = grouped.reindex(columns=[0, 1], fill_value=0)

# Majority-class prediction for each feature combination
grouped["majority_count"] = grouped[[0, 1]].max(axis=1)
grouped["total_count"] = grouped[[0, 1]].sum(axis=1)

# Calculate theoretical training-set accuracy
correct_predictions = grouped["majority_count"].sum()
total_records = len(data)

accuracy_ceiling = correct_predictions / total_records * 100

print("\nFEATURE-BASED LIMIT ANALYSIS")
print("=" * 55)

print("Total records:", total_records)
print("Unique feature combinations:", len(grouped))

print(
    "Records correctly classified by majority-label rule:",
    correct_predictions
)

print(
    "Feature-based training accuracy ceiling:",
    round(accuracy_ceiling, 2),
    "%"
)

print(
    "Minimum unavoidable training errors:",
    total_records - correct_predictions
)

# Inspect example.com's feature combination
from url_analyzer.feature_extractor import extract_url_features

example_features = extract_url_features("https://example.com")

example_key = tuple(example_features[name] for name in feature_names)

print("\nEXAMPLE.COM FEATURE GROUP")
print("=" * 55)

print("Phishing records:", grouped.loc[example_key, 0])
print("Legitimate records:", grouped.loc[example_key, 1])
print("Total records:", grouped.loc[example_key, "total_count"])
