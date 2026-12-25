
import pandas as pd
from urllib.parse import urlsplit

# Load external dataset
df = pd.read_csv("datasets/Dataset.csv")

# Extract URL-format characteristics from raw URLs
def inspect_url(url):
    try:
        parsed = urlsplit(str(url))
        hostname = (parsed.hostname or "").lower()

        return pd.Series({
            "Scheme": parsed.scheme.lower(),
            "UsesWWW": hostname.startswith("www."),
            "HasPath": parsed.path not in ("", "/"),
            "HasQuery": bool(parsed.query),
        })
    except Exception:
        return pd.Series({
            "Scheme": None,
            "UsesWWW": None,
            "HasPath": None,
            "HasQuery": None,
        })


features = df["url"].apply(inspect_url)
df = pd.concat([df, features], axis=1)

print("=" * 65)
print("EXTERNAL DATASET URL FORMAT BIAS INVESTIGATION")
print("=" * 65)

for column in ["Scheme", "UsesWWW", "HasPath", "HasQuery"]:

    print(f"\n{column.upper()} DISTRIBUTION BY LABEL")
    print("-" * 50)

    print(pd.crosstab(
        df["label"],
        df[column],
        margins=True
    ))

    print("\nPercentage within each label:")

    print(
        pd.crosstab(
            df["label"],
            df[column],
            normalize="index"
        ).mul(100).round(2)
    )

print("\n" + "=" * 65)
print("DUPLICATE INVESTIGATION")
print("=" * 65)

print("Total records:", len(df))
print("Duplicate URLs:", df["url"].duplicated().sum())
print("Unique URLs:", df["url"].nunique())
print("Unique domain values:", df["dom"].nunique())

print("\nMissing values in URL column:", df["url"].isna().sum())
print("\nInvestigation completed.")
