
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
    roc_auc_score,
    confusion_matrix
)

from url_analyzer.feature_extractor_v2 import FEATURE_NAMES


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATASET_PATH = "datasets/processed_training_data_v2.csv"

THRESHOLDS = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

RANDOM_STATE = 42

print("=" * 65)
print("HTTPS FEATURE ABLATION EXPERIMENT")
print("=" * 65)


# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nLoading V2 dataset...")

df = pd.read_csv(DATASET_PATH)

print("Total records:", len(df))


# --------------------------------------------------
# 3. EXTRACT REGISTERED DOMAINS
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

df = df.dropna(subset=["registered_domain"]).copy()

print("Valid records:", len(df))
print("Unique domains:", df["registered_domain"].nunique())


# --------------------------------------------------
# 4. PREPARE FEATURES AND LABELS
# --------------------------------------------------

X_all = df.drop(
    columns=["URL", "label", "registered_domain"]
)

y = df["label"]

groups = df["registered_domain"]

if list(X_all.columns) != list(FEATURE_NAMES):
    raise ValueError("V2 feature columns do not match the extractor.")

if set(y.unique()) != {0, 1}:
    raise ValueError("Unexpected label values.")


X_without_https = X_all.drop(columns=["IsHTTPS"])

experiments = {
    "All 18 features": X_all,
    "Without IsHTTPS (17 features)": X_without_https
}


# --------------------------------------------------
# 5. CREATE DOMAIN-SEPARATED SPLITS
# --------------------------------------------------

print("\nCreating domain-separated splits...")

outer_splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_validation_indices, test_indices = next(
    outer_splitter.split(X_all, y, groups)
)

X_train_validation = X_all.iloc[train_validation_indices]
y_train_validation = y.iloc[train_validation_indices]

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
        X_train_validation,
        y_train_validation,
        groups_train_validation
    )
)

train_indices = train_validation_indices[train_relative_indices]
validation_indices = train_validation_indices[validation_relative_indices]

y_train = y.iloc[train_indices]
y_validation = y.iloc[validation_indices]
y_test = y.iloc[test_indices]

# Verify no domain overlap.

train_domains = set(groups.iloc[train_indices])
validation_domains = set(groups.iloc[validation_indices])
test_domains = set(groups.iloc[test_indices])

assert train_domains.isdisjoint(validation_domains)
assert train_domains.isdisjoint(test_domains)
assert validation_domains.isdisjoint(test_domains)

print("Training records:", len(train_indices))
print("Validation records:", len(validation_indices))
print("Test records:", len(test_indices))
print("Domain overlap: None")

# --------------------------------------------------
# CHECK HTTPS-LABEL DISTRIBUTION
# --------------------------------------------------

print("\n" + "=" * 65)
print("HTTPS AND LABEL DISTRIBUTION ACROSS ALL SPLITS")
print("=" * 65)

splits = {
    "TRAINING": train_indices,
    "VALIDATION": validation_indices,
    "TEST": test_indices
}

for split_name, indices in splits.items():

    split_df = df.iloc[indices]

    print(f"\n{split_name}")
    print("-" * 45)

    print(
        pd.crosstab(
            split_df["label"],
            split_df["IsHTTPS"],
            margins=True
        )
    )

    print("\nHTTPS percentage by actual label:")

    print(
        split_df.groupby("label")["IsHTTPS"]
        .mean()
        .mul(100)
        .round(2)
    )


# --------------------------------------------------
# 6. RUN BOTH EXPERIMENTS
# --------------------------------------------------

all_results = []

for experiment_name, X in experiments.items():

    print("\n" + "=" * 65)
    print(experiment_name)
    print("=" * 65)

    X_train = X.iloc[train_indices]
    X_validation = X.iloc[validation_indices]
    X_test = X.iloc[test_indices]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    print("Training model...")

    model.fit(X_train, y_train)

    phishing_column = list(model.classes_).index(0)

    # Validation probabilities.

    validation_probabilities = model.predict_proba(
        X_validation
    )[:, phishing_column]

    # Select threshold using validation data only.

    validation_results = []

    for threshold in THRESHOLDS:

        predictions = [
            0 if probability >= threshold else 1
            for probability in validation_probabilities
        ]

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

    best_result = max(
        validation_results,
        key=lambda result: (
            result["F1"],
            result["Recall"]
        )
    )

    best_threshold = best_result["Threshold"]

    print("Selected threshold:", best_threshold)

    # Final untouched test evaluation.

    test_probabilities = model.predict_proba(
        X_test
    )[:, phishing_column]

        # Additional comparison using the same threshold.

    fixed_threshold = 0.30

    fixed_predictions = [
        0 if probability >= fixed_threshold else 1
        for probability in test_probabilities
    ]

    fixed_matrix = confusion_matrix(
        y_test,
        fixed_predictions,
        labels=[0, 1]
    )

    print("\nFIXED THRESHOLD COMPARISON")
    print("Threshold:", fixed_threshold)

    print("Accuracy:", round(
        accuracy_score(y_test, fixed_predictions), 4
    ))

    print("Phishing Precision:", round(
        precision_score(
            y_test, fixed_predictions,
            pos_label=0, zero_division=0
        ), 4
    ))

    print("Phishing Recall:", round(
        recall_score(
            y_test, fixed_predictions,
            pos_label=0, zero_division=0
        ), 4
    ))

    print("Phishing F1:", round(
        f1_score(
            y_test, fixed_predictions,
            pos_label=0, zero_division=0
        ), 4
    ))

    print("Confusion Matrix:")
    print(fixed_matrix)

    print("False Negatives:", fixed_matrix[0][1])
    print("False Positives:", fixed_matrix[1][0])

    test_predictions = [
        0 if probability >= best_threshold else 1
        for probability in test_probabilities
    ]
        # Save misclassified records for error analysis.
    if experiment_name == "All 18 features":

        error_records = df.iloc[test_indices].copy()

        error_records = error_records.reset_index(drop=True)

        error_records["predicted_label"] = test_predictions

        error_records["phishing_probability"] = test_probabilities

        error_records["error_type"] = [
            "False Negative" if actual == 0 and predicted == 1
            else "False Positive"
            for actual, predicted in zip(
                y_test, test_predictions
            )
        ]

                # Save every test record, including correct predictions.
        error_records.to_csv(
            "phishing_model_test_predictions_v2.csv",
            index=False
        )

        error_records = error_records[
            error_records["label"] != error_records["predicted_label"]
        ]

        error_records.to_csv(
            "phishing_model_misclassified_records.csv",
            index=False
        )

        print(
            "\nMisclassified records saved:",
            len(error_records)
        )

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

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        test_probabilities
    )

    matrix = confusion_matrix(
        y_test,
        test_predictions,
        labels=[0, 1]
    )

    false_negatives = matrix[0][1]
    false_positives = matrix[1][0]

    print("\nFINAL TEST RESULTS")
    print("Threshold:", best_threshold)
    print("Accuracy:", round(accuracy, 4))
    print("Phishing Precision:", round(precision, 4))
    print("Phishing Recall:", round(recall, 4))
    print("Phishing F1:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    print("False Negatives:", false_negatives)
    print("False Positives:", false_positives)

    all_results.append({
        "Experiment": experiment_name,
        "Feature Count": X.shape[1],
        "Selected Threshold": best_threshold,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1,
        "ROC-AUC": auc,
        "False Negatives": false_negatives,
        "False Positives": false_positives
    })


# --------------------------------------------------
# 7. SAVE COMPARISON RESULTS
# --------------------------------------------------

comparison = pd.DataFrame(all_results)

comparison.to_csv(
    "https_feature_ablation_results_v2.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL HTTPS ABLATION COMPARISON")
print("=" * 65)

print(comparison.to_string(index=False))

print("\nResults saved to:")
print("https_feature_ablation_results_v2.csv")

print("\nExperiment completed successfully.")
