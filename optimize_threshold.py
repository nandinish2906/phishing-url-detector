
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


# 3. Prepare features and labels
X = df.drop(columns=["URL", "label", "registered_domain"])
y = df["label"]

groups = df["registered_domain"]


# 4. Create the same unseen-domain split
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


# 5. Train Random Forest
print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# 6. Get phishing probabilities
probabilities = model.predict_proba(X_test)

phishing_column = list(model.classes_).index(0)

phishing_probabilities = probabilities[:, phishing_column]


# 7. Test different thresholds
thresholds = [0.20, 0.30, 0.40, 0.50, 0.60, 0.70]

results = []

print("\n" + "=" * 65)
print("PHISHING PREDICTION THRESHOLD EXPERIMENT")
print("=" * 65)

for threshold in thresholds:

    # Probability >= threshold means phishing (class 0)
    predictions = (
        phishing_probabilities >= threshold
    ).astype(int)

    # Convert to original label format:
    # 0 = phishing, 1 = legitimate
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

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    false_negatives = matrix[0][1]
    false_positives = matrix[1][0]

    print(f"\nTHRESHOLD: {threshold}")

    print("Accuracy:", round(accuracy, 4))
    print("Phishing Precision:", round(precision, 4))
    print("Phishing Recall:", round(recall, 4))
    print("Phishing F1:", round(f1, 4))

    print("False Negatives:", false_negatives)
    print("False Positives:", false_positives)

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Phishing Precision": precision,
        "Phishing Recall": recall,
        "Phishing F1": f1,
        "False Negatives": false_negatives,
        "False Positives": false_positives
    })


# 8. Save comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    "threshold_comparison.csv",
    index=False
)

print("\n" + "=" * 65)
print("FINAL THRESHOLD COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

print("\nResults saved to threshold_comparison.csv")
print("Experiment completed!")
