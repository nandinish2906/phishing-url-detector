
import pandas as pd

df = pd.read_csv(
    "external_model_predictions_v2.csv"
)

print("=" * 65)
print("EXTERNAL MODEL PREDICTION INVESTIGATION")
print("=" * 65)

# 1. Prediction distribution
print("\n1. PREDICTION DISTRIBUTION")
print("-" * 45)

print(df["predicted_class"].value_counts())

# 2. Prediction distribution by actual class
print("\n2. ACTUAL CLASS VS PREDICTED CLASS")
print("-" * 45)

print(
    pd.crosstab(
        df["actual_class"],
        df["predicted_class"],
        margins=True
    )
)

# 3. Probability statistics
print("\n3. PHISHING PROBABILITY BY ACTUAL CLASS")
print("-" * 45)

print(
    df.groupby("actual_class")[
        "phishing_probability"
    ].describe(
        percentiles=[0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
    ).round(4)
)

# 4. Threshold distribution
print("\n4. PROBABILITY THRESHOLD ANALYSIS")
print("-" * 45)

for actual_class in ["Legitimate", "Phishing"]:

    subset = df[
        df["actual_class"] == actual_class
    ]

    print(f"\n{actual_class} URLs:")

    for threshold in [0.10, 0.20, 0.30, 0.40, 0.50, 0.70, 0.90]:

        percentage = (
            subset["phishing_probability"] >= threshold
        ).mean() * 100

        print(
            f"At {threshold:.2f}: "
            f"{percentage:.2f}% classified as phishing"
        )

# 5. HTTPS distribution by actual class
print("\n5. HTTPS DISTRIBUTION")
print("-" * 45)

df["IsHTTPS"] = df["url"].str.lower().str.startswith("https://")

print(
    pd.crosstab(
        df["actual_class"],
        df["IsHTTPS"],
        normalize="index"
    ).round(4) * 100
)

# 6. Error examples
print("\n6. FALSE POSITIVE EXAMPLES")
print("-" * 45)

false_positives = df[
    (df["actual_class"] == "Legitimate") &
    (df["predicted_class"] == "Phishing")
]

print(
    false_positives[
        ["url", "phishing_probability"]
    ].sort_values(
        "phishing_probability",
        ascending=False
    ).head(10).to_string(index=False)
)

print("\nInvestigation completed.")
