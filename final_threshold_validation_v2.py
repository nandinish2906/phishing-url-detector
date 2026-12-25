
import os
import joblib
import pandas as pd
import tldextract

from urllib.parse import urlsplit
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from url_analyzer.feature_extractor_v2 import FEATURE_NAMES


# --------------------------------------------------
# 1. LOAD V2 DATASET
# --------------------------------------------------

print("=" * 65)
print("V2 FINAL DOMAIN-BASED MODEL VALIDATION")
print("=" * 65)

DATASET_PATH = "datasets/processed_training_data_v2.csv"

print("\nLoading V2 dataset...")

df = pd.read_csv(DATASET_PATH)

print("Total records:", len(df))


# --------------------------------------------------
# 2. EXTRACT REGISTERED DOMAINS
# --------------------------------------------------

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=False
)


def get_registered_domain(url):

    if not isinstance(url, str) or not url.strip():
        return None

    url = url.strip()

    if "://" not in url:
        url = "https://" + url

    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname

        if not hostname:
            return None

        hostname = hostname.lower().rstrip(".")

        extracted = extractor(hostname)

        return (
            extracted.top_domain_under_public_suffix
            or hostname
        ).lower()

    except ValueError:
        return None


print("\nExtracting registered domains...")

df["registered_domain"] = df["URL"].apply(
    get_registered_domain
)

invalid_domains = df["registered_domain"].isna().sum()

print("Records without valid domains:", invalid_domains)

df = df.dropna(subset=["registered_domain"]).copy()

print("Records with valid domains:", len(df))
print("Unique registered domains:", df["registered_domain"].nunique())


# --------------------------------------------------
# 3. PREPARE FEATURES, LABELS AND GROUPS
# --------------------------------------------------

X = df.drop(
    columns=["URL", "label", "registered_domain"]
)

y = df["label"]

groups = df["registered_domain"]

print("\nNumber of ML features:", X.shape[1])

if list(X.columns) != list(FEATURE_NAMES):
    raise ValueError(
        "Dataset feature columns do not match V2 extractor."
    )

if set(y.unique()) != {0, 1}:
    raise ValueError("Unexpected label values.")


# --------------------------------------------------
# 4. CREATE TRAINING + VALIDATION AND TEST SPLIT
# --------------------------------------------------

print("\nCreating outer domain split...")

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_validation_indices, test_indices = next(
    outer_splitter.split(X, y, groups)
)

X_train_validation = X.iloc[train_validation_indices]
y_train_validation = y.iloc[train_validation_indices]

groups_train_validation = groups.iloc[
    train_validation_indices
]


# --------------------------------------------------
# 5. SPLIT TRAINING AND VALIDATION DATA
# --------------------------------------------------

print("\nCreating inner domain split...")

inner_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=43
)

train_relative_indices, validation_relative_indices = next(
    inner_splitter.split(
        X_train_validation,
        y_train_validation,
        groups_train_validation
    )
)

train_indices = train_validation_indices[
    train_relative_indices
]

validation_indices = train_validation_indices[
    validation_relative_indices
]

X_train = X.iloc[train_indices]
X_validation = X.iloc[validation_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_validation = y.iloc[validation_indices]
y_test = y.iloc[test_indices]


# --------------------------------------------------
# 6. VERIFY DOMAIN SEPARATION
# --------------------------------------------------

train_domains = set(groups.iloc[train_indices])
validation_domains = set(groups.iloc[validation_indices])
test_domains = set(groups.iloc[test_indices])

train_validation_overlap = len(
    train_domains.intersection(validation_domains)
)

train_test_overlap = len(
    train_domains.intersection(test_domains)
)

validation_test_overlap = len(
    validation_domains.intersection(test_domains)
)

print("\n" + "=" * 65)
print("DOMAIN SPLIT VERIFICATION")
print("=" * 65)

print("\nTRAINING")
print("Records:", len(X_train))
print("Unique domains:", len(train_domains))

print("\nVALIDATION")
print("Records:", len(X_validation))
print("Unique domains:", len(validation_domains))

print("\nFINAL TEST")
print("Records:", len(X_test))
print("Unique domains:", len(test_domains))

print("\nDomain overlap:")
print("Training-validation:", train_validation_overlap)
print("Training-test:", train_test_overlap)
print("Validation-test:", validation_test_overlap)

if any([
    train_validation_overlap,
    train_test_overlap,
    validation_test_overlap
]):
    raise ValueError("Domain leakage detected. Stopping evaluation.")

print("\nPASS: All three domain groups are separate.")


# --------------------------------------------------
# 7. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining V2 Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model training completed.")


# --------------------------------------------------
# 8. GET VALIDATION PHISHING PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X_validation)

phishing_column = list(model.classes_).index(0)

validation_phishing_probabilities = probabilities[
    :, phishing_column
]


# --------------------------------------------------
# 9. SELECT THRESHOLD USING VALIDATION DATA ONLY
# --------------------------------------------------

thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

validation_results = []

print("\n" + "=" * 65)
print("V2 VALIDATION THRESHOLD COMPARISON")
print("=" * 65)

for threshold in thresholds:

    predictions = (
        validation_phishing_probabilities >= threshold
    ).astype(int)

    # Class 0 represents phishing.
    predictions = 1 - predictions

    precision = precision_score(
        y_validation,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_validation,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_validation,
        predictions,
        pos_label=0,
        zero_division=0
    )

    validation_results.append({
        "Threshold": threshold,
        "Precision": precision,
        "Recall": recall,
        "F1": f1
    })

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.4f} | "
        f"Recall: {recall:.4f} | "
        f"F1: {f1:.4f}"
    )


# Highest F1 wins.
# If F1 ties, prefer higher recall.

best_result = max(
    validation_results,
    key=lambda result: (
        result["F1"],
        result["Recall"]
    )
)

best_threshold = best_result["Threshold"]

print("\nSelected V2 threshold:", best_threshold)


# --------------------------------------------------
# 10. FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\n" + "=" * 65)
print("V2 FINAL UNTOUCHED TEST EVALUATION")
print("=" * 65)

test_probabilities = model.predict_proba(X_test)

test_phishing_probabilities = test_probabilities[
    :, phishing_column
]

test_predictions = (
    test_phishing_probabilities >= best_threshold
).astype(int)

test_predictions = 1 - test_predictions

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test,
    test_predictions,
    pos_label=0,
    zero_division=0
)

recall = recall_score(
    y_test,
    test_predictions,
    pos_label=0,
    zero_division=0
)

f1 = f1_score(
    y_test,
    test_predictions,
    pos_label=0,
    zero_division=0
)

matrix = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
)

print("\nFinal threshold:", best_threshold)

print("Accuracy:", round(accuracy, 4))
print("Phishing Precision:", round(precision, 4))
print("Phishing Recall:", round(recall, 4))
print("Phishing F1:", round(f1, 4))

print("\nConfusion Matrix:")
print(matrix)

print("\nFalse Negatives:", matrix[0][1])
print("False Positives:", matrix[1][0])


# --------------------------------------------------
# 11. SAVE V2 EVALUATION RESULTS
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

pd.DataFrame(validation_results).to_csv(
    "final_validation_thresholds_v2.csv",
    index=False
)

pd.DataFrame([{
    "Selected Threshold": best_threshold,
    "Accuracy": accuracy,
    "Phishing Precision": precision,
    "Phishing Recall": recall,
    "Phishing F1": f1,
    "False Negatives": matrix[0][1],
    "False Positives": matrix[1][0],
    "Training Records": len(X_train),
    "Validation Records": len(X_validation),
    "Test Records": len(X_test),
    "Training Domains": len(train_domains),
    "Validation Domains": len(validation_domains),
    "Test Domains": len(test_domains)
}]).to_csv(
    "final_unseen_domain_results_v2.csv",
    index=False
)


# --------------------------------------------------
# 12. SAVE SEPARATE V2 MODEL BUNDLE
# --------------------------------------------------

model_bundle = {
    "model": model,
    "threshold": best_threshold,
    "feature_names": list(X.columns),
    "label_mapping": {
        0: "Phishing",
        1: "Legitimate"
    }
}

joblib.dump(
    model_bundle,
    "models/phishing_model_bundle_v2.joblib"
)

print("\n" + "=" * 65)
print("V2 FILES SAVED SUCCESSFULLY")
print("=" * 65)

print("1. final_validation_thresholds_v2.csv")
print("2. final_unseen_domain_results_v2.csv")
print("3. models/phishing_model_bundle_v2.joblib")

print("\nV2 evaluation completed!")
