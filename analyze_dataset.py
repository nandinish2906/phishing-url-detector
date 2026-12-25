
import pandas as pd
from pathlib import Path

# 1. Locate the dataset
project_folder = Path(__file__).parent
dataset_path = project_folder / "datasets" / "PhiUSIIL_Phishing_URL_Dataset.csv"

print("Loading phishing dataset...")
df = pd.read_csv(dataset_path)

print("\n" + "=" * 60)
print("PHISHING DATASET - DEEP ANALYSIS")
print("=" * 60)

# 2. Check repeated URLs
print("\n1. REPEATED URL ANALYSIS")

total_urls = len(df)
unique_urls = df["URL"].nunique()
repeated_url_count = total_urls - unique_urls

print(f"Total records: {total_urls:,}")
print(f"Unique URLs: {unique_urls:,}")
print(f"Repeated URL records beyond first occurrence: {repeated_url_count:,}")

# 3. Check URLs with conflicting labels
print("\n2. CONFLICTING LABEL ANALYSIS")

labels_per_url = df.groupby("URL")["label"].nunique()

conflicting_urls = labels_per_url[labels_per_url > 1]

print(f"URLs with conflicting labels: {len(conflicting_urls):,}")

# 4. Check label distribution
print("\n3. LABEL DISTRIBUTION")

label_counts = df["label"].value_counts().sort_index()

for label, count in label_counts.items():
    percentage = (count / len(df)) * 100
    meaning = "Phishing" if label == 0 else "Legitimate" if label == 1 else "Unknown"

    print(f"{meaning} (label {label}): {count:,} ({percentage:.2f}%)")

# 5. Identify URL-only candidate features
print("\n4. URL-ONLY FEATURE CANDIDATES")

url_features = [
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

for feature in url_features:
    if feature in df.columns:
        print(f"- {feature}")

# 6. Save conflicting URLs for further inspection
if len(conflicting_urls) > 0:
    conflict_report = (
        df[df["URL"].isin(conflicting_urls.index)]
        .sort_values("URL")
    )

    conflict_report.to_csv(
        project_folder / "conflicting_urls.csv",
        index=False
    )

    print("\nConflicting URL details saved to conflicting_urls.csv")

print("\n" + "=" * 60)
print("DEEP DATASET ANALYSIS COMPLETED!")
print("=" * 60)
