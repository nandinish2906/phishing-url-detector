
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Import our feature extraction function
project_folder = Path(__file__).parent
sys.path.insert(0, str(project_folder / "url_analyzer"))

from feature_extractor import extract_url_features


# Load the original dataset
dataset_path = (
    project_folder
    / "datasets"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

print("Loading phishing dataset...")
df = pd.read_csv(dataset_path)

# Features that our extractor currently calculates
feature_columns = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

# Check that all required columns exist
missing_columns = [
    column for column in feature_columns
    if column not in df.columns
]

if missing_columns:
    print("Missing dataset columns:", missing_columns)
    raise SystemExit

# Select a reproducible sample of 1,000 records
sample_size = min(1000, len(df))
sample = df.sample(n=sample_size, random_state=42).copy()

print(f"\nValidating {sample_size} dataset records...")
print("Please wait...\n")

# Extract features from each URL
extracted_rows = []
valid_indices = []

for index, row in sample.iterrows():
    try:
        extracted = extract_url_features(row["URL"])
        extracted_rows.append(extracted)
        valid_indices.append(index)
    except Exception:
        continue

if not extracted_rows:
    print("No URLs could be processed.")
    raise SystemExit

# Create a DataFrame containing our extracted values
extracted_df = pd.DataFrame(
    extracted_rows,
    index=valid_indices
)

# Compare extracted values with original dataset values
print("=" * 65)
print("FEATURE VALIDATION RESULTS")
print("=" * 65)

print(f"Records selected: {sample_size}")
print(f"Records successfully processed: {len(extracted_df)}")
print(f"Records skipped: {sample_size - len(extracted_df)}")

print("\nMISMATCHES BY FEATURE")
print("-" * 65)

for feature in feature_columns:
    original_values = pd.to_numeric(
        sample.loc[valid_indices, feature],
        errors="coerce"
    )

    extracted_values = pd.to_numeric(
        extracted_df[feature],
        errors="coerce"
    )

    matches = np.isclose(
        original_values.to_numpy(dtype=float),
        extracted_values.to_numpy(dtype=float),
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True
    )

    mismatch_count = int((~matches).sum())
    match_count = int(matches.sum())

    print(
        f"{feature:30} "
        f"Matches: {match_count:4} | "
        f"Mismatches: {mismatch_count:4}"
    )

print("\n" + "=" * 65)
print("FEATURE VALIDATION COMPLETED!")
print("=" * 65)



# Investigate mismatches using actual dataset examples

features_to_investigate = [
    "URLLength",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL"
]

print("\n\nDETAILED MISMATCH INVESTIGATION")
print("=" * 80)

for feature in features_to_investigate:

    original = pd.to_numeric(
        sample.loc[valid_indices, feature],
        errors="coerce"
    )

    extracted = pd.to_numeric(
        extracted_df[feature],
        errors="coerce"
    )

    matches = np.isclose(
        original.to_numpy(dtype=float),
        extracted.to_numpy(dtype=float),
        rtol=1e-5,
        atol=1e-8,
        equal_nan=True
    )

    mismatch_indices = original.index[~matches][:5]

    print(f"\nFEATURE: {feature}")
    print("-" * 80)

    for index in mismatch_indices:
        print("URL:", sample.loc[index, "URL"])
        print("Dataset value:", original.loc[index])
        print("Our extracted value:", extracted.loc[index])
        print()
