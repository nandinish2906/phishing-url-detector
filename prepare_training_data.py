
import pandas as pd
from pathlib import Path
import sys

# --------------------------------------------------
# 1. Set project paths
# --------------------------------------------------

project_folder = Path(__file__).parent

dataset_path = (
    project_folder
    / "datasets"
    / "PhiUSIIL_Phishing_URL_Dataset.csv"
)

output_path = (
    project_folder
    / "datasets"
    / "processed_training_data.csv"
)

# --------------------------------------------------
# 2. Import our URL feature extractor
# --------------------------------------------------

sys.path.insert(0, str(project_folder / "url_analyzer"))

from feature_extractor import extract_url_features

# --------------------------------------------------
# 3. Load the original dataset
# --------------------------------------------------

print("Loading original phishing dataset...")

df = pd.read_csv(dataset_path)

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
# 7. Extract features from every URL
# --------------------------------------------------

print("\nExtracting URL features...")
print("This may take a few minutes. Please wait.")

processed_records = []
failed_records = []

total_records = len(df)

for count, (_, row) in enumerate(df.iterrows(), start=1):

    url = row["URL"]

    try:
        features = extract_url_features(url)

        record = {
            "URL": url,
            **features,
            "label": int(row["label"])
        }

        processed_records.append(record)

    except Exception as error:
        failed_records.append({
            "URL": url,
            "Error": str(error)
        })

    if count % 25000 == 0:
        print(f"Processed {count:,} / {total_records:,} records")

# --------------------------------------------------
# 8. Convert results into a DataFrame
# --------------------------------------------------

processed_df = pd.DataFrame(processed_records)

if processed_df.empty:
    raise ValueError("No records were successfully processed.")

# --------------------------------------------------
# 9. Save the processed dataset
# --------------------------------------------------

processed_df.to_csv(output_path, index=False)

# Save failed records separately for investigation
if failed_records:
    failed_df = pd.DataFrame(failed_records)

    failed_path = (
        project_folder
        / "datasets"
        / "failed_url_records.csv"
    )

    failed_df.to_csv(failed_path, index=False)

# --------------------------------------------------
# 10. Display final report
# --------------------------------------------------

print("\n" + "=" * 60)
print("TRAINING DATASET PREPARATION REPORT")
print("=" * 60)

print(f"Original records: {before_deduplication:,}")
print(f"Repeated URLs removed: {duplicates_removed:,}")
print(f"Successfully processed: {len(processed_df):,}")
print(f"Failed records: {len(failed_records):,}")

print("\nFINAL LABEL DISTRIBUTION")

label_counts = processed_df["label"].value_counts().sort_index()

for label, count in label_counts.items():

    meaning = "Phishing" if label == 0 else "Legitimate"

    percentage = count / len(processed_df) * 100

    print(
        f"{meaning} (label {label}): "
        f"{count:,} ({percentage:.2f}%)"
    )

print("\nTotal columns:", len(processed_df.columns))

print("\nSaved processed dataset at:")
print(output_path)

print("\n" + "=" * 60)
print("DATASET PREPARATION COMPLETED!")
print("=" * 60)
