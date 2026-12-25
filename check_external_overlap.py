
import pandas as pd
import tldextract

print("=" * 65)
print("EXTERNAL DATASET OVERLAP INVESTIGATION")
print("=" * 65)

# Load external dataset
external = pd.read_csv(
    "datasets/Dataset.csv",
    usecols=["url", "dom", "label"]
)

# Load original PhiUSIIL dataset
phiusiil = pd.read_csv(
    "datasets/PhiUSIIL_Phishing_URL_Dataset.csv",
    usecols=["URL"]
)

# 1. Check duplicate URLs and conflicting labels
print("\n1. EXTERNAL DATASET DUPLICATE CHECK")

print("Total records:", len(external))
print("Duplicate URLs:", external["url"].duplicated().sum())
print("Unique URLs:", external["url"].nunique())

label_counts = external.groupby("url")["label"].nunique()
conflicting_urls = label_counts[label_counts > 1]

print("URLs with conflicting labels:", len(conflicting_urls))

# 2. Extract registered domains from PhiUSIIL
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

print("\n2. EXTRACTING PHIUSIIL DOMAINS")

phiusiil_domains = set(
    phiusiil["URL"]
    .dropna()
    .apply(get_registered_domain)
    .dropna()
)

external_domains = set(
    external["dom"]
    .dropna()
    .str.lower()
)

print("Unique PhiUSIIL domains:", len(phiusiil_domains))
print("Unique external domains:", len(external_domains))

# 3. Compare domain overlap
overlap = phiusiil_domains.intersection(external_domains)

print("\n3. DOMAIN OVERLAP")

print("Overlapping domains:", len(overlap))

if len(overlap) > 0:
    print("\nSample overlapping domains:")
    for domain in sorted(overlap)[:20]:
        print(domain)
else:
    print("No overlapping domains found.")

print("\nInvestigation completed.")
