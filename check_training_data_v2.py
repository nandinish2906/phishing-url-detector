
import pandas as pd
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent
DATASET_PATH = (
    PROJECT_FOLDER
    / "datasets"
    / "processed_training_data_v2.csv"
)

print("=" * 60)
print("V2 TRAINING DATA VALIDATION")
print("=" * 60)

df = pd.read_csv(DATASET_PATH)

print("\n1. DATASET DIMENSIONS")
print("Total records:", len(df))
print("Total columns:", len(df.columns))

print("\n2. MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "No missing values.")

print("\n3. DUPLICATE URLS")
print("Duplicate URLs:", df["URL"].duplicated().sum())

print("\n4. LABEL DISTRIBUTION")
print(df["label"].value_counts().sort_index())

print("\n5. INVALID LABELS")
print("Invalid labels:", sorted(set(df["label"].unique()) - {0, 1}))

print("\n6. NON-NUMERIC FEATURES")
feature_columns = [c for c in df.columns if c not in ["URL", "label"]]

non_numeric = [
    column for column in feature_columns
    if not pd.api.types.is_numeric_dtype(df[column])
]

print(non_numeric if non_numeric else "All features are numeric.")

print("\n7. CONSTANT FEATURES")
constant_features = [
    column for column in feature_columns
    if df[column].nunique() <= 1
]

print(constant_features if constant_features else "No constant features.")

print("\n8. FEATURE COLUMN COUNT")
print("Expected feature count: 18")
print("Actual feature count:", len(feature_columns))

print("\n9. FINAL VALIDATION")
checks = {
    "No missing values": not df.isnull().any().any(),
    "No duplicate URLs": not df["URL"].duplicated().any(),
    "Only valid labels": set(df["label"].unique()).issubset({0, 1}),
    "All features numeric": len(non_numeric) == 0,
    "No constant features": len(constant_features) == 0,
    "Exactly 18 features": len(feature_columns) == 18,
}

for name, passed in checks.items():
    print(f"{'PASS' if passed else 'FAIL'}: {name}")

print("\nValidation completed.")
