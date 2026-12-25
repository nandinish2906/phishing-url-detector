
import os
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
    confusion_matrix,
    roc_auc_score
)


# --------------------------------------------------
# 1. LOAD BOTH DATASETS
# --------------------------------------------------

print("=" * 70)
print("CONTROLLED V1 VS V2 MODEL COMPARISON")
print("=" * 70)

print("\nLoading V1 dataset...")
v1 = pd.read_csv("datasets/processed_training_data.csv")

print("V1 records:", len(v1))

print("\nLoading V2 dataset...")
v2 = pd.read_csv("datasets/processed_training_data_v2.csv")

print("V2 records:", len(v2))


# --------------------------------------------------
# 2. IDENTIFY COMMON URLS
# --------------------------------------------------

print("\nIdentifying common URLs...")

common = pd.merge(
    v1,
    v2,
    on="URL",
    how="inner",
    suffixes=("_v1", "_v2"),
    validate="one_to_one"
)

print("Common URL records:", len(common))

if len(common) == 0:
    raise ValueError("No common URLs found.")

# Verify that labels match.
if not (common["label_v1"] == common["label_v2"]).all():
    raise ValueError("Label mismatch detected between V1 and V2.")

print("Label consistency: PASS")


# --------------------------------------------------
# 3. IDENTIFY FEATURE COLUMNS
# --------------------------------------------------

features_v1 = [
    column for column in v1.columns
    if column not in ["URL", "label"]
]

features_v2 = [
    column for column in v2.columns
    if column not in ["URL", "label"]
]

if features_v1 != features_v2:
    raise ValueError(
        "V1 and V2 feature names or order do not match."
    )

print("\nFeature count:", len(features_v1))
print("Feature names and order: MATCH")


# --------------------------------------------------
# 4. EXTRACT REGISTERED DOMAINS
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

common["registered_domain"] = common["URL"].apply(
    get_registered_domain
)

invalid_count = common["registered_domain"].isna().sum()

print("Records without valid domains:", invalid_count)

common = common.dropna(
    subset=["registered_domain"]
).copy()

print("Records retained:", len(common))
print(
    "Unique registered domains:",
    common["registered_domain"].nunique()
)


# --------------------------------------------------
# 5. PREPARE V1 AND V2 FEATURES
# --------------------------------------------------

X_v1 = common[
    [column + "_v1" for column in features_v1]
].copy()

X_v2 = common[
    [column + "_v2" for column in features_v2]
].copy()

# Keep original feature names.
X_v1.columns = features_v1
X_v2.columns = features_v2

y = common["label_v1"].copy()

groups = common["registered_domain"].copy()

print("\nV1 feature dimensions:", X_v1.shape)
print("V2 feature dimensions:", X_v2.shape)

if X_v1.isnull().any().any():
    raise ValueError("Missing values found in V1 features.")

if X_v2.isnull().any().any():
    raise ValueError("Missing values found in V2 features.")


# --------------------------------------------------
# 6. CREATE ONE SHARED DOMAIN-BASED SPLIT
# --------------------------------------------------

print("\nCreating shared domain-based splits...")

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_validation_indices, test_indices = next(
    outer_splitter.split(X_v1, y, groups)
)

y_train_validation = y.iloc[
    train_validation_indices
]

groups_train_validation = groups.iloc[
    train_validation_indices
]

inner_splitter = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=43
)

train_relative_indices, validation_relative_indices = next(
    inner_splitter.split(
        X_v1.iloc[train_validation_indices],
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


# Apply exactly the same indices to both versions.

X1_train = X_v1.iloc[train_indices]
X1_validation = X_v1.iloc[validation_indices]
X1_test = X_v1.iloc[test_indices]

X2_train = X_v2.iloc[train_indices]
X2_validation = X_v2.iloc[validation_indices]
X2_test = X_v2.iloc[test_indices]

y_train = y.iloc[train_indices]
y_validation = y.iloc[validation_indices]
y_test = y.iloc[test_indices]


# --------------------------------------------------
# 7. VERIFY SHARED DOMAIN SEPARATION
# --------------------------------------------------

train_domains = set(groups.iloc[train_indices])
validation_domains = set(groups.iloc[validation_indices])
test_domains = set(groups.iloc[test_indices])

print("\n" + "=" * 70)
print("SHARED SPLIT VERIFICATION")
print("=" * 70)

print("Training records:", len(train_indices))
print("Validation records:", len(validation_indices))
print("Final test records:", len(test_indices))

print("\nTraining domains:", len(train_domains))
print("Validation domains:", len(validation_domains))
print("Test domains:", len(test_domains))

print("\nTraining-validation overlap:",
      len(train_domains & validation_domains))

print("Training-test overlap:",
      len(train_domains & test_domains))

print("Validation-test overlap:",
      len(validation_domains & test_domains))

if (
    train_domains & validation_domains
    or train_domains & test_domains
    or validation_domains & test_domains
):
    raise ValueError("Domain leakage detected.")

print("\nPASS: Both models will use identical data splits.")


# --------------------------------------------------
# 8. DEFINE THRESHOLD SELECTION
# --------------------------------------------------

thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]


def select_threshold(model, X_validation, y_validation):

    probabilities = model.predict_proba(X_validation)

    phishing_column = list(model.classes_).index(0)

    phishing_probabilities = probabilities[
        :, phishing_column
    ]

    results = []

    for threshold in thresholds:

        predictions = (
            phishing_probabilities >= threshold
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

        results.append({
            "Threshold": threshold,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

    best = max(
        results,
        key=lambda result: (
            result["F1"],
            result["Recall"]
        )
    )

    return best["Threshold"], results


# --------------------------------------------------
# 9. TRAIN AND EVALUATE BOTH MODELS
# --------------------------------------------------

model_results = []
threshold_results = []

experiments = {
    "V1": (X1_train, X1_validation, X1_test),
    "V2": (X2_train, X2_validation, X2_test)
}

for version, datasets in experiments.items():

    X_train_current, X_validation_current, X_test_current = datasets

    print("\n" + "=" * 70)
    print("TRAINING", version)
    print("=" * 70)

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train_current, y_train)

    print("Training completed.")

    # Select threshold using validation data only.
    best_threshold, validation_table = select_threshold(
        model,
        X_validation_current,
        y_validation
    )

    print("\nValidation threshold results:")

    for result in validation_table:

        print(
            f"Threshold: {result['Threshold']:.2f} | "
            f"Precision: {result['Precision']:.4f} | "
            f"Recall: {result['Recall']:.4f} | "
            f"F1: {result['F1']:.4f}"
        )

        threshold_results.append({
            "Version": version,
            **result
        })

    print("\nSelected threshold:", best_threshold)

    # Final evaluation on untouched test data.
    probabilities = model.predict_proba(X_test_current)

    phishing_column = list(model.classes_).index(0)

    phishing_probabilities = probabilities[
        :, phishing_column
    ]

    predictions = (
        phishing_probabilities >= best_threshold
    ).astype(int)

    predictions = 1 - predictions

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        predictions,
        pos_label=0,
        zero_division=0
    )

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nFINAL", version, "TEST RESULTS")

    print("Accuracy:", round(accuracy, 4))
    print("Phishing Precision:", round(precision, 4))
    print("Phishing Recall:", round(recall, 4))
    print("Phishing F1:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    print("False Negatives:", matrix[0][1])
    print("False Positives:", matrix[1][0])

    model_results.append({
        "Version": version,
        "Threshold": best_threshold,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1,
        "ROC-AUC": auc,
        "False Negatives": matrix[0][1],
        "False Positives": matrix[1][0]
    })


# --------------------------------------------------
# 10. SAVE CONTROLLED COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(model_results)

thresholds_df = pd.DataFrame(threshold_results)

results_df.to_csv(
    "controlled_v1_v2_comparison.csv",
    index=False
)

thresholds_df.to_csv(
    "controlled_v1_v2_thresholds.csv",
    index=False
)

print("\n" + "=" * 70)
print("CONTROLLED V1 VS V2 FINAL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nSaved files:")
print("1. controlled_v1_v2_comparison.csv")
print("2. controlled_v1_v2_thresholds.csv")

print("\nControlled comparison completed!")
