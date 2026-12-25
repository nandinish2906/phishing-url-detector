
import ipaddress
from urllib.parse import urlparse

import pandas as pd
import tldextract

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# --------------------------------------------------
# 1. LOAD PROCESSED DATASET
# --------------------------------------------------

DATASET_PATH = "datasets/processed_training_data.csv"

print("Loading processed dataset...")

df = pd.read_csv(DATASET_PATH)

print("Total records:", len(df))


# --------------------------------------------------
# 2. EXTRACT REGISTERED DOMAIN FROM EACH URL
# --------------------------------------------------

# Use the package's bundled public suffix list.
# This avoids downloading the list during evaluation.
extractor = tldextract.TLDExtract(suffix_list_urls=())


def get_registered_domain(url):

    if not isinstance(url, str) or not url.strip():
        return None

    url = url.strip()

    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url)
    hostname = parsed.hostname

    if not hostname:
        return None

    hostname = hostname.lower()

    # Handle IP addresses separately.
    try:
        ipaddress.ip_address(hostname)
        return hostname
    except ValueError:
        pass

    extracted = extractor(hostname)

    registered_domain = extracted.top_domain_under_public_suffix

    if registered_domain:
        return registered_domain.lower()

    return hostname


print("\nExtracting registered domains...")

df["registered_domain"] = df["URL"].apply(get_registered_domain)

# Remove records where a domain could not be extracted.
df = df.dropna(subset=["registered_domain"]).copy()

print("Records with valid domains:", len(df))
print("Unique registered domains:", df["registered_domain"].nunique())


# --------------------------------------------------
# 3. PREPARE FEATURES, LABELS AND DOMAIN GROUPS
# --------------------------------------------------

X = df.drop(columns=["URL", "label", "registered_domain"])

y = df["label"]

groups = df["registered_domain"]

print("\nNumber of ML features:", X.shape[1])


# --------------------------------------------------
# 4. SPLIT BY DOMAIN, NOT RANDOM URL
# --------------------------------------------------

print("\nCreating unseen-domain train/test split...")

splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_indices]
X_test = X.iloc[test_indices]

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]

train_domains = set(groups.iloc[train_indices])
test_domains = set(groups.iloc[test_indices])

print("\nTRAINING DATA")
print("Records:", len(X_train))
print("Unique domains:", len(train_domains))

print("\nTESTING DATA")
print("Records:", len(X_test))
print("Unique domains:", len(test_domains))

print("\nDomain overlap:", len(train_domains.intersection(test_domains)))

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ]),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 6. TRAIN AND EVALUATE MODELS
# --------------------------------------------------

results = []

print("\n" + "=" * 60)
print("UNSEEN-DOMAIN MODEL EVALUATION")
print("=" * 60)

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Class 0 represents phishing.
    probabilities = model.predict_proba(X_test)

    phishing_column = list(model.classes_).index(0)

    phishing_probabilities = probabilities[:, phishing_column]

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, pos_label=0, zero_division=0
    )

    auc = roc_auc_score(
        (y_test == 0).astype(int),
        phishing_probabilities
    )

    matrix = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Phishing Precision:", round(precision, 4))
    print("Phishing Recall:", round(recall, 4))
    print("Phishing F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1,
        "ROC-AUC": auc
    })


# --------------------------------------------------
# 7. SAVE COMPARISON RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="Phishing F1",
    ascending=False
)

results_df.to_csv(
    "domain_split_model_comparison.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL UNSEEN-DOMAIN COMPARISON")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nResults saved to domain_split_model_comparison.csv")

print("\nEvaluation completed!")
