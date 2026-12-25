
import pandas as pd
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent

V1_PATH = PROJECT_FOLDER / "datasets" / "processed_training_data.csv"
V2_PATH = PROJECT_FOLDER / "datasets" / "processed_training_data_v2.csv"

print("=" * 70)
print("V1 VS V2 FEATURE EXTRACTION COMPARISON")
print("=" * 70)

# Load both datasets.
v1 = pd.read_csv(V1_PATH)
v2 = pd.read_csv(V2_PATH)

# Keep only URLs available in both datasets.
common = pd.merge(
    v1,
    v2,
    on="URL",
    how="inner",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

print("\nCommon URL records:", len(common))

# Identify feature names.
features = [
    column for column in v1.columns
    if column not in ["URL", "label"]
]

if features != [
    column for column in v2.columns
    if column not in ["URL", "label"]
]:
    raise ValueError("Feature names or order do not match.")

# Compare each feature.
results = []

for feature in features:

    old_values = common[f"{feature}_v1"]
    new_values = common[f"{feature}_v2"]

    differences = old_values != new_values

    absolute_difference = (
        old_values - new_values
    ).abs()

    results.append({
        "Feature": feature,
        "Changed Records": int(differences.sum()),
        "Unchanged Records": int((~differences).sum()),
        "Changed Percentage": round(
            differences.mean() * 100, 4
        ),
        "Mean Absolute Difference": round(
            absolute_difference.mean(), 6
        ),
        "Maximum Absolute Difference": round(
            absolute_difference.max(), 6
        )
    })

report = pd.DataFrame(results)

report = report.sort_values(
    by="Changed Records",
    ascending=False
)

# Save detailed report.
output_path = (
    PROJECT_FOLDER
    / "feature_extraction_comparison_v1_v2.csv"
)

report.to_csv(output_path, index=False)

# Overall summary.
total_changes = sum(
    result["Changed Records"] for result in results
)

print("\n" + "=" * 70)
print("OVERALL SUMMARY")
print("=" * 70)

print("Total common URLs:", len(common))
print("Total features compared:", len(features))

print(
    "Features with changed values:",
    int((report["Changed Records"] > 0).sum())
)

print("\nTotal feature-value differences across all features:",
      total_changes)

print("\n" + "=" * 70)
print("FEATURE-BY-FEATURE COMPARISON")
print("=" * 70)

print(report.to_string(index=False))

print("\nReport saved to:")
print(output_path)

print("\nFeature comparison completed!")
