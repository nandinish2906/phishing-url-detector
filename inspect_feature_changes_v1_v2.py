
import pandas as pd
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_FOLDER = Path(__file__).resolve().parent

v1 = pd.read_csv(
    PROJECT_FOLDER / "datasets" / "processed_training_data.csv"
)

v2 = pd.read_csv(
    PROJECT_FOLDER / "datasets" / "processed_training_data_v2.csv"
)

common = pd.merge(
    v1,
    v2,
    on="URL",
    how="inner",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)


def get_hostname(url):
    try:
        value = url if "://" in url else "https://" + url
        return urlsplit(value).hostname or "Could not parse"
    except ValueError:
        return "Could not parse"


common["Hostname"] = common["URL"].apply(get_hostname)

print("=" * 70)
print("INSPECTING V1 VS V2 DOMAIN FEATURE CHANGES")
print("=" * 70)

for feature in ["NoOfSubDomain", "TLDLength"]:

    old_col = f"{feature}_v1"
    new_col = f"{feature}_v2"

    changed = common[
        common[old_col] != common[new_col]
    ].copy()

    print("\n" + "=" * 70)
    print(f"FEATURE: {feature}")
    print("=" * 70)

    print("Changed records:", len(changed))

    print("\nMost common V1 -> V2 changes:")

    changes = (
        changed.groupby([old_col, new_col])
        .size()
        .reset_index(name="Records")
        .sort_values("Records", ascending=False)
    )

    print(changes.head(10).to_string(index=False))

    print("\nExample hostnames:")

    for _, row in changed.head(10).iterrows():
        print(
            f"{row['Hostname']} | "
            f"V1: {row[old_col]} -> "
            f"V2: {row[new_col]}"
        )

subdomain_changed = (
    common["NoOfSubDomain_v1"]
    != common["NoOfSubDomain_v2"]
)

tld_changed = (
    common["TLDLength_v1"]
    != common["TLDLength_v2"]
)

print("\n" + "=" * 70)
print("OVERLAP BETWEEN THE TWO FEATURE CHANGES")
print("=" * 70)

print("Both features changed:", int((subdomain_changed & tld_changed).sum()))
print("Only subdomain changed:", int((subdomain_changed & ~tld_changed).sum()))
print("Only TLD length changed:", int((~subdomain_changed & tld_changed).sum()))

print("\nInspection completed!")
