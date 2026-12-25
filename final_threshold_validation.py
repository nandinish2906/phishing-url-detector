import os
import joblib


import pandas as pd
import tldextract

from urllib.parse import urlparse

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

print("Loading dataset...")

df = pd.read_csv("datasets/processed_training_data.csv")

extractor = tldextract.TLDExtract(suffix_list_urls=())


# --------------------------------------------------
# 2. EXTRACT REGISTERED DOMAINS
# --------------------------------------------------

def get_registered_domain(url):

    url = str(url).strip()

    if "://" not in url:
        url = "https://" + url

    hostname = urlparse(url).hostname

    if not hostname:
        return None

    hostname = hostname.lower()

    extracted = extractor(hostname)

    return extracted.top_domain_under_public_suffix or hostname


df["registered_domain"] = df["URL"].apply(get_registered_domain)

df = df.dropna(subset=["registered_domain"]).copy()


# --------------------------------------------------
# 3. PREPARE FEATURES, LABELS AND GROUPS
# --------------------------------------------------

X = df.drop(columns=["URL", "label", "registered_domain"])

y = df["label"]

groups = df["registered_domain"]


# --------------------------------------------------
# 4. CREATE TRAINING + VALIDATION AND FINAL TEST SETS
# --------------------------------------------------

print("\nCreating separate domain groups...")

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

groups_train_validation = groups.iloc[train_validation_indices]


# --------------------------------------------------
# 5. SPLIT TRAINING AND VALIDATION DATA
# --------------------------------------------------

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

train_indices = train_validation_indices[train_relative_indices]

validation_indices = train_validation_indices[validation_relative_indices]


X_train = X.iloc[train_indices]
X_validation = X.iloc[validation_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_validation = y.iloc[validation_indices]
y_test = y.iloc[test_indices]


# --------------------------------------------------
# 6. CHECK DOMAIN SEPARATION
# --------------------------------------------------

train_domains = set(groups.iloc[train_indices])
validation_domains = set(groups.iloc[validation_indices])
test_domains = set(groups.iloc[test_indices])

print("\nDATASET SPLIT")

print("Training records:", len(X_train))
print("Training domains:", len(train_domains))

print("\nValidation records:", len(X_validation))
print("Validation domains:", len(validation_domains))

print("\nFinal test records:", len(X_test))
print("Final test domains:", len(test_domains))

print("\nTraining-validation overlap:",
      len(train_domains.intersection(validation_domains)))

print("Training-test overlap:",
      len(train_domains.intersection(test_domains)))

print("Validation-test overlap:",
      len(validation_domains.intersection(test_domains)))


# --------------------------------------------------
# 7. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# --------------------------------------------------
# 8. GET VALIDATION PHISHING PROBABILITIES
# --------------------------------------------------

probabilities = model.predict_proba(X_validation)

phishing_column = list(model.classes_).index(0)

validation_phishing_probabilities = probabilities[:, phishing_column]


# --------------------------------------------------
# 9. SELECT THRESHOLD USING VALIDATION DATA ONLY
# --------------------------------------------------

thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

validation_results = []

print("\n" + "=" * 65)
print("VALIDATION THRESHOLD COMPARISON")
print("=" * 65)

for threshold in thresholds:

    predictions = (
        validation_phishing_probabilities >= threshold
    ).astype(int)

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


# Select the threshold with highest F1.
# If F1 values tie, prefer higher recall.
best_result = max(
    validation_results,
    key=lambda result: (result["F1"], result["Recall"])
)

best_threshold = best_result["Threshold"]

print("\nSelected threshold:", best_threshold)


# --------------------------------------------------
# 10. FINAL EVALUATION ON UNTOUCHED TEST DATA
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL UNTOUCHED TEST EVALUATION")
print("=" * 65)

test_probabilities = model.predict_proba(X_test)

test_phishing_probabilities = test_probabilities[:, phishing_column]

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

print("\nFinal Confusion Matrix:")
print(matrix)

print("\nFalse Negatives:", matrix[0][1])
print("False Positives:", matrix[1][0])


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

pd.DataFrame(validation_results).to_csv(
    "final_validation_thresholds.csv",
    index=False
)

pd.DataFrame([{
    "Selected Threshold": best_threshold,
    "Accuracy": accuracy,
    "Phishing Precision": precision,
    "Phishing Recall": recall,
    "Phishing F1": f1,
    "False Negatives": matrix[0][1],
    "False Positives": matrix[1][0]
}]).to_csv(
    "final_unseen_domain_results.csv",
    index=False
)

print("\nSaved:")
print("1. final_validation_thresholds.csv")
print("2. final_unseen_domain_results.csv")

print("\nFinal evaluation completed!")
# --------------------------------------------------
# 12. SAVE FINAL EVALUATED MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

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
    "models/phishing_model_bundle.joblib"
)

print("\nFinal model bundle saved successfully!")
print("Location: models/phishing_model_bundle.joblib")
print("Selected threshold:", best_threshold)
print("Number of features:", len(X.columns))