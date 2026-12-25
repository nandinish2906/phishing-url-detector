
import pandas as pd
from pathlib import Path
import sys

# --------------------------------------------------
# 1. Set project paths
# --------------------------------------------------

PROJECT_FOLDER = Path(__file__).resolve().parent

DATASET_PATH = (
    PROJECT_FOLDER
    / "datasets"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

OUTPUT_PATH = (
    PROJECT_FOLDER
    / "datasets"
    / "processed_training_data_v2.csv"
)

FAILED_PATH = (
    PROJECT_FOLDER
    / "datasets"
    / "failed_url_records_v2.csv"
)

# --------------------------------------------------
# 2. Import V2 feature extractor
# --------------------------------------------------

sys.path.insert(0, str(PROJECT_FOLDER))

from url_analyzer.feature_extractor_v2 import (
    extract_url_features_v2,
    FEATURE_NAMES
)

# --------------------------------------------------
# 3. Load original dataset
# --------------------------------------------------

print("Loading original phishing dataset...")

df = pd.read_csv(DATASET_PATH)

print(f"Original records: {len(df):,}")

# --------------------------------------------------
# 4. Check required columns
# --------------------------------------------------

required_columns = ["URL", "label"]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(f"Required column missing: {column}")

# --------------------------------------------------
# 5. Clean and validate labels
# --------------------------------------------------

df["label"] = pd.to_numeric(df["label"], errors="coerce")

if df["label"].isna().any():
    raise ValueError("Some records have missing or invalid labels.")

if not df["label"].isin([0, 1]).all():
    raise ValueError("Unexpected labels found. Expected only 0 and 1.")

df["label"] = df["label"].astype(int)

# --------------------------------------------------
# 6. Remove repeated URLs
# --------------------------------------------------

print("\nChecking repeated URLs...")

before_deduplication = len(df)

df = df.drop_duplicates(subset=["URL"], keep="first").copy()

duplicates_removed = before_deduplication - len(df)

print(f"Repeated URLs removed: {duplicates_removed:,}")
print(f"Records remaining: {len(df):,}")

# --------------------------------------------------
# 7. Extract V2 features
# --------------------------------------------------

print("\nExtracting V2 URL features...")
print("This may take a few minutes. Please wait.")

processed_records = []
failed_records = []

total_records = len(df)

for count, (_, row) in enumerate(df.iterrows(), start=1):

    url = row["URL"]
    label = int(row["label"])

    try:
        features = extract_url_features_v2(url)

        record = {
            "URL": url,
            **features,
            "label": label
        }

        processed_records.append(record)

    except Exception as error:

        failed_records.append({
            "URL": url,
            "label": label,
            "Error": str(error)
        })

    if count % 25000 == 0:
        print(f"Processed {count:,} / {total_records:,} records")

# --------------------------------------------------
# 8. Create processed DataFrame
# --------------------------------------------------

processed_df = pd.DataFrame(processed_records)

if processed_df.empty:
    raise ValueError("No records were successfully processed.")

expected_columns = ["URL"] + FEATURE_NAMES + ["label"]

if list(processed_df.columns) != expected_columns:
    raise ValueError("Unexpected V2 feature names or column order.")

# --------------------------------------------------
# 9. Validate extracted features
# --------------------------------------------------

feature_df = processed_df[FEATURE_NAMES]

if feature_df.isna().any().any():
    raise ValueError("Missing values found in extracted features.")

if not feature_df.apply(
    lambda column: pd.api.types.is_numeric_dtype(column)
).all():
    raise ValueError("Non-numeric feature values found.")

# --------------------------------------------------
# 10. Save V2 dataset and failed records
# --------------------------------------------------

processed_df.to_csv(OUTPUT_PATH, index=False)

failed_df = pd.DataFrame(
    failed_records,
    columns=["URL", "label", "Error"]
)

failed_df.to_csv(FAILED_PATH, index=False)

# --------------------------------------------------
# 11. Display preparation report
# --------------------------------------------------

print("\n" + "=" * 65)
print("V2 TRAINING DATASET PREPARATION REPORT")
print("=" * 65)

print(f"Original records: {before_deduplication:,}")
print(f"Repeated URLs removed: {duplicates_removed:,}")
print(f"Records after deduplication: {total_records:,}")
print(f"Successfully processed: {len(processed_df):,}")
print(f"Failed records: {len(failed_records):,}")

success_percentage = len(processed_df) / total_records * 100

print(f"Processing success rate: {success_percentage:.2f}%")

print("\nLABEL DISTRIBUTION - SUCCESSFULLY PROCESSED")

label_counts = processed_df["label"].value_counts().sort_index()

for label, count in label_counts.items():

    meaning = "Phishing" if label == 0 else "Legitimate"
    percentage = count / len(processed_df) * 100

    print(
        f"{meaning} (label {label}): "
        f"{count:,} ({percentage:.2f}%)"
    )

print("\nLABEL DISTRIBUTION - FAILED RECORDS")

if failed_df.empty:
    print("No failed records.")
else:
    failed_counts = failed_df["label"].value_counts().sort_index()

    for label, count in failed_counts.items():

        meaning = "Phishing" if label == 0 else "Legitimate"

        print(f"{meaning} (label {label}): {count:,}")

print("\nMOST COMMON FAILURE REASONS")

if failed_df.empty:
    print("No failures to report.")
else:
    print(failed_df["Error"].value_counts().head(10).to_string())

print("\nTotal columns:", len(processed_df.columns))

print("\nV2 dataset saved at:")
print(OUTPUT_PATH)

print("\nFailed records saved at:")
print(FAILED_PATH)

print("\n" + "=" * 65)
print("V2 DATASET PREPARATION COMPLETED!")
print("=" * 65)
