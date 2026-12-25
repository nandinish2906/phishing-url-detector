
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
    roc_auc_score,
    confusion_matrix
)


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("datasets/processed_training_data.csv")

extractor = tldextract.TLDExtract(suffix_list_urls=())


# 2. Extract registered domains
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


# 3. Prepare labels and groups
y = df["label"]
groups = df["registered_domain"]

X_all = df.drop(
    columns=["URL", "label", "registered_domain"]
)


# 4. Create the same unseen-domain split
splitter = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

train_indices, test_indices = next(
    splitter.split(X_all, y, groups)
)

y_train = y.iloc[train_indices]
y_test = y.iloc[test_indices]


# 5. Create two feature sets
X_without_https = X_all.drop(columns=["IsHTTPS"])


experiments = {
    "All 18 features": X_all,
    "Without IsHTTPS (17 features)": X_without_https
}


# 6. Train and evaluate
results = []

print("\n" + "=" * 60)
print("HTTPS FEATURE ABLATION EXPERIMENT")
print("=" * 60)

for experiment_name, X in experiments.items():

    print("\nExperiment:", experiment_name)

    X_train = X.iloc[train_indices]
    X_test = X.iloc[test_indices]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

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

    print("Accuracy:", round(accuracy, 4))
    print("Phishing Precision:", round(precision, 4))
    print("Phishing Recall:", round(recall, 4))
    print("Phishing F1:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    print("\nConfusion Matrix:")
    print(matrix)

    results.append({
        "Experiment": experiment_name,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1,
        "ROC-AUC": auc,
        "False Negatives": int(matrix[0][1]),
        "False Positives": int(matrix[1][0])
    })


# 7. Compare results
comparison = pd.DataFrame(results)

print("\n" + "=" * 60)
print("FINAL EXPERIMENT COMPARISON")
print("=" * 60)

print(comparison.to_string(index=False))

comparison.to_csv(
    "https_feature_experiment.csv",
    index=False
)

print("\nSaved results to https_feature_experiment.csv")
print("Experiment completed!")
