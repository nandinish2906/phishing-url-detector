import pandas as pd
from urllib.parse import urlsplit

DATASET_PATH = "datasets/processed_training_data_v2.csv"

df = pd.read_csv(DATASET_PATH)

print("=" * 65)
print("URL FORMAT BIAS INVESTIGATION")
print("=" * 65)

print("\nDataset records:", len(df))
print("Columns:", df.columns.tolist())

required_columns = {"URL", "label"}

if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Missing required columns: {required_columns - set(df.columns)}"
    )


def inspect_url(raw_url):
    raw_url = str(raw_url).strip()

    parsed = urlsplit(
        raw_url if "://" in raw_url else "//" + raw_url
    )

    hostname = (parsed.hostname or "").lower()

    return pd.Series({
        "Scheme": (
            urlsplit(raw_url).scheme.lower()
            if "://" in raw_url
            else "missing"
        ),
        "UsesWWW": hostname.startswith("www."),
        "HasPath": parsed.path not in ("", "/"),
        "HasQuery": bool(parsed.query),
    })


features = df["URL"].apply(inspect_url)

df = pd.concat([df, features], axis=1)

for column in ["Scheme", "UsesWWW", "HasPath", "HasQuery"]:

    print("\n" + "=" * 65)
    print(f"{column.upper()} DISTRIBUTION BY LABEL")
    print("=" * 65)

    print(pd.crosstab(
        df["label"],
        df[column],
        margins=True
    ))

    print("\nPercentage within each label:")

    print(
        df.groupby("label")[column]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

print("\nLabel mapping: 0 = Phishing, 1 = Legitimate")