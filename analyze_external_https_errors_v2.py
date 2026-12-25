
import pandas as pd

df = pd.read_csv(
    "external_model_predictions_v2.csv"
)

# Identify URL scheme
df["IsHTTPS"] = (
    df["url"].str.lower().str.startswith("https://")
)

print("=" * 65)
print("EXTERNAL HTTPS ERROR ANALYSIS")
print("=" * 65)

# 1. Actual class and HTTPS distribution
print("\n1. ACTUAL CLASS BY HTTPS")
print("-" * 45)

print(
    pd.crosstab(
        df["actual_class"],
        df["IsHTTPS"],
        margins=True
    )
)

# 2. Prediction error counts by class and HTTPS
print("\n2. ERRORS BY ACTUAL CLASS AND HTTPS")
print("-" * 45)

df["is_error"] = ~df["correct"]

print(
    df.groupby(
        ["actual_class", "IsHTTPS"]
    ).agg(
        total=("correct", "size"),
        errors=("is_error", "sum"),
        error_rate=("is_error", "mean"),
        mean_phishing_probability=(
            "phishing_probability", "mean"
        )
    ).round(4)
)

# 3. Prediction distribution by HTTPS
print("\n3. PREDICTED CLASS BY HTTPS")
print("-" * 45)

print(
    pd.crosstab(
        df["IsHTTPS"],
        df["predicted_class"],
        normalize="index"
    ).round(4) * 100
)

# 4. Probability statistics by actual class and HTTPS
print("\n4. PHISHING PROBABILITY STATISTICS")
print("-" * 45)

print(
    df.groupby(
        ["actual_class", "IsHTTPS"]
    )["phishing_probability"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(4)
)

print("\nAnalysis completed.")
