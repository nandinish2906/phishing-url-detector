
import pandas as pd
import tldextract

from url_analyzer.feature_extractor_v2 import (
    extract_url_features_v2
)

print("=" * 65)
print("EXTERNAL DATASET PREPARATION")
print("=" * 65)

# Load external dataset
df = pd.read_csv(
    "datasets/Dataset.csv",
    usecols=["url", "dom", "label"]
)

# Remove exact duplicate URLs, keeping the first occurrence
df = df.drop_duplicates(subset=["url"]).copy()

print("\nRecords after URL deduplication:", len(df))

# Load PhiUSIIL URLs
phiusiil = pd.read_csv(
    "datasets/PhiUSIIL_Phishing_URL_Dataset.csv",
    usecols=["URL"]
)

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=False
)

def get_registered_domain(url):
    try:
        result = extractor(url)
        return result.top_domain_under_public_suffix or None
    except Exception:
        return None

# Get PhiUSIIL registered domains
phiusiil_domains = set(
    phiusiil["URL"]
    .dropna()
    .apply(get_registered_domain)
    .dropna()
)

# Get external registered domains
df["registered_domain"] = df["url"].apply(
    get_registered_domain
)

# Keep only records with valid registered domains
df = df.dropna(subset=["registered_domain"]).copy()

# Separate unseen domains
unseen_df = df[
    ~df["registered_domain"].isin(phiusiil_domains)
].copy()

print("\nTotal valid external records:", len(df))
print("Unseen-domain records:", len(unseen_df))
print(
    "Overlapping-domain records:",
    len(df) - len(unseen_df)
)

print("\nExternal label distribution:")
print(df["label"].value_counts().sort_index())

print("\nUnseen-domain label distribution:")
print(unseen_df["label"].value_counts().sort_index())

# Verify the V2 feature extractor
print("\nTesting V2 feature extraction...")

valid_records = []
invalid_records = []

for index, row in unseen_df.iterrows():
    try:
        features = extract_url_features_v2(row["url"])

        valid_records.append({
            "url": row["url"],
            "label": row["label"],
            "registered_domain": row["registered_domain"],
            **features
        })

    except (ValueError, TypeError) as error:
        invalid_records.append({
            "url": row["url"],
            "label": row["label"],
            "error": str(error)
        })

# Save prepared data
valid_df = pd.DataFrame(valid_records)
invalid_df = pd.DataFrame(invalid_records)

valid_df.to_csv(
    "datasets/external_unseen_features_v2.csv",
    index=False
)

invalid_df.to_csv(
    "datasets/external_unseen_invalid_v2.csv",
    index=False
)

print("\n" + "=" * 65)
print("PREPARATION SUMMARY")
print("=" * 65)

print("Valid records:", len(valid_df))
print("Invalid records:", len(invalid_df))

if not valid_df.empty:
    print("\nValid label distribution:")
    print(valid_df["label"].value_counts().sort_index())

print("\nSaved:")
print("datasets/external_unseen_features_v2.csv")
print("datasets/external_unseen_invalid_v2.csv")

print("\nPreparation completed.")
