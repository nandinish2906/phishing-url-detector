

import pandas as pd
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from url_analyzer.feature_extractor import extract_url_features

# Load dataset
data = pd.read_csv(
    BASE_DIR / "datasets" / "processed_training_data.csv"
)

# Extract example.com features
features = extract_url_features("https://example.com")
feature_names = list(features.keys())

# Find records with exactly matching feature values
matching_rows = data[
    (data[feature_names] == pd.Series(features)).all(axis=1)
]

print("\nEXACT FEATURE MATCH ANALYSIS")
print("=" * 55)

print("Total matching records:", len(matching_rows))

if len(matching_rows) > 0:

    print("\nLABEL DISTRIBUTION:")
    print(
        matching_rows["label"]
        .map({0: "Phishing", 1: "Legitimate"})
        .value_counts()
    )

    print("\nMATCHING URLS:")
    for _, row in matching_rows.head(20).iterrows():
        label = "Phishing" if row["label"] == 0 else "Legitimate"
        print(f"{row['URL']} | {label}")

else:
    print("No exact matching records found.")
