
import pandas as pd
import joblib

from url_analyzer.feature_extractor_v2 import (
    extract_url_features_v2
)

print("=" * 65)
print("EXTERNAL DATASET MODEL COMPATIBILITY CHECK")
print("=" * 65)

# Load prepared external data
df = pd.read_csv(
    "datasets/external_unseen_features_v2.csv"
)

# Load existing model bundle
bundle = joblib.load(
    "models/phishing_model_bundle_v2.joblib"
)

model = bundle["model"]
feature_names = bundle["feature_names"]

# Verify feature names and order
sample_features = extract_url_features_v2(
    "https://www.google.com"
)

extractor_features = list(sample_features.keys())

dataset_features = [
    col for col in df.columns
    if col in feature_names
]

print("\n1. FEATURE COMPATIBILITY")

print("Model feature count:", len(feature_names))
print("Extractor feature count:", len(extractor_features))
print("Dataset feature count:", len(dataset_features))

print(
    "Extractor order matches model:",
    extractor_features == list(feature_names)
)

print(
    "All model features present in dataset:",
    all(name in df.columns for name in feature_names)
)

print("\nModel feature names:")
print(feature_names)

print("\n2. MODEL INFORMATION")

print("Model classes:", model.classes_)
print("Model threshold:", bundle["threshold"])
print("Label mapping:", bundle["label_mapping"])

print("\n3. EXTERNAL DATASET")

print("Records:", len(df))
print("External label distribution:")
print(df["label"].value_counts().sort_index())

print("\n4. FEATURE VALUE CHECK")

print("Missing feature values:")
print(df[feature_names].isnull().sum().sum())

print(
    "Non-numeric feature values:",
    sum(
        not pd.api.types.is_numeric_dtype(df[col])
        for col in feature_names
    )
)

print("\nCompatibility inspection completed.")
