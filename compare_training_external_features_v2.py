
import pandas as pd
import joblib

print("=" * 70)
print("TRAINING VS EXTERNAL FEATURE DISTRIBUTION")
print("=" * 70)

# Load datasets
train = pd.read_csv(
    "datasets/processed_training_data_v2.csv"
)

external = pd.read_csv(
    "datasets/external_unseen_features_v2.csv"
)

bundle = joblib.load(
    "models/phishing_model_bundle_v2.joblib"
)

features = bundle["feature_names"]

# Verify feature compatibility
print("\n1. FEATURE CHECK")
print("-" * 45)

print("Training features missing:",
      [f for f in features if f not in train.columns])

print("External features missing:",
      [f for f in features if f not in external.columns])

if not all(f in train.columns for f in features):
    raise ValueError("Training dataset is missing model features.")

if not all(f in external.columns for f in features):
    raise ValueError("External dataset is missing model features.")

# 2. HTTPS feature validation
print("\n2. HTTPS FEATURE DISTRIBUTION")
print("-" * 45)

for name, data in [
    ("TRAINING", train),
    ("EXTERNAL", external)
]:
    print(f"\n{name}")

    print(
        data.groupby("label")["IsHTTPS"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

# 3. Compare feature statistics
print("\n3. OVERALL FEATURE STATISTICS")
print("-" * 45)

for feature in features:
    train_mean = train[feature].mean()
    external_mean = external[feature].mean()

    train_std = train[feature].std()
    external_std = external[feature].std()

    print(f"\n{feature}")
    print(f"  Training mean:  {train_mean:.4f}")
    print(f"  External mean:  {external_mean:.4f}")
    print(f"  Training std:   {train_std:.4f}")
    print(f"  External std:   {external_std:.4f}")


# 4. Compare feature statistics using aligned class names

print("\n4. FEATURE MEANS BY ACTUAL CLASS")
print("-" * 45)

# Convert training labels
train["actual_class"] = train["label"].map({
    0: "Phishing",
    1: "Legitimate"
})

# Convert external labels
external["actual_class"] = external["label"].map({
    0: "Legitimate",
    1: "Phishing"
})

for feature in features:
    print(f"\n{feature}")

    print("Training:")
    print(
        train.groupby("actual_class")[feature]
        .mean()
        .round(4)
        .to_dict()
    )

    print("External:")
    print(
        external.groupby("actual_class")[feature]
        .mean()
        .round(4)
        .to_dict()
    )

print("\nComparison completed.")
