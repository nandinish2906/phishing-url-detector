
import pandas as pd

# Load the saved misclassified records.
df = pd.read_csv("phishing_model_misclassified_records.csv")

print("=" * 65)
print("PHISHGUARD - ERROR ANALYSIS")
print("=" * 65)

# 1. Error distribution.
print("\n1. ERROR DISTRIBUTION")
print(df["error_type"].value_counts())

# 2. Probability distribution.
print("\n2. PHISHING PROBABILITY BY ERROR TYPE")

print(
    df.groupby("error_type")["phishing_probability"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(4)
)

# 3. HTTPS distribution.
print("\n3. HTTPS DISTRIBUTION BY ERROR TYPE")

print(
    pd.crosstab(
        df["error_type"],
        df["IsHTTPS"],
        margins=True
    )
)

# 4. Feature averages by error type.
features = [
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

print("\n4. AVERAGE FEATURE VALUES BY ERROR TYPE")

print(
    df.groupby("error_type")[features]
    .mean()
    .T
    .round(4)
)

# 5. Median feature values.
print("\n5. MEDIAN FEATURE VALUES BY ERROR TYPE")

print(
    df.groupby("error_type")[features]
    .median()
    .T
    .round(4)
)

# 6. Duplicate-domain concentration.
print("\n6. REGISTERED DOMAIN SUMMARY")

print(
    df.groupby("error_type")["registered_domain"]
    .nunique()
)

print("\nError analysis completed.")
