
import pandas as pd
import re
from pathlib import Path

PROJECT_FOLDER = Path(__file__).resolve().parent

FAILED_PATH = (
    PROJECT_FOLDER
    / "datasets"
    / "failed_url_records_v2.csv"
)

df = pd.read_csv(FAILED_PATH)

print("FAILED V2 RECORD INVESTIGATION")
print("=" * 60)

print("Total failed records:", len(df))

print("\nLabel distribution:")
print(df["label"].value_counts().sort_index())

print("\nFailure reasons:")
print(df["Error"].value_counts())

print("\nFailed URL examples (credentials redacted):")

for index, row in df.iterrows():

    url = str(row["URL"])

    # Hide embedded credentials before displaying the URL.
    safe_url = re.sub(
        r"(?i)(https?://)[^/@]+@",
        r"\1[REDACTED]@",
        url
    )

    print(f"\nRecord {index + 1}")
    print("URL:", safe_url)
    print("Label:", row["label"])
    print("Error:", row["Error"])

print("\nInvestigation completed.")
