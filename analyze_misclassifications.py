
import pandas as pd
import tldextract

from urllib.parse import urlparse
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix


# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("datasets/processed_training_data.csv")


# 2. Extract registered domains
extractor = tldextract.TLDExtract(suffix_list_urls=())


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


# 4. Recreate exactly the same domain split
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


# 6. Generate predictions
predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

phishing_column = list(model.classes_).index(0)

phishing_probabilities = probabilities[:, phishing_column]


# 7. Create results table
test_results = df.iloc[test_indices][["URL", "label"]].copy()

test_results["predicted_label"] = predictions
test_results["phishing_probability"] = phishing_probabilities

test_results["error_type"] = "Correct"

# Actual phishing (0), predicted legitimate (1)
test_results.loc[
    (test_results["label"] == 0) &
    (test_results["predicted_label"] == 1),
    "error_type"
] = "False Negative"

# Actual legitimate (1), predicted phishing (0)
test_results.loc[
    (test_results["label"] == 1) &
    (test_results["predicted_label"] == 0),
    "error_type"
] = "False Positive"


# 8. Separate incorrect predictions
false_negatives = test_results[
    test_results["error_type"] == "False Negative"
].sort_values("phishing_probability", ascending=False)

false_positives = test_results[
    test_results["error_type"] == "False Positive"
].sort_values("phishing_probability", ascending=False)

all_errors = test_results[
    test_results["error_type"] != "Correct"
].sort_values("phishing_probability", ascending=False)


# 9. Display findings
print("\n" + "=" * 55)
print("MISCLASSIFICATION ANALYSIS")
print("=" * 55)

print("\nTotal testing records:", len(test_results))
print("False Negatives:", len(false_negatives))
print("False Positives:", len(false_positives))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions, labels=[0, 1]))

print("\nFirst 10 False Negatives:")
print(false_negatives.head(10).to_string(index=False))

print("\nFirst 10 False Positives:")
print(false_positives.head(10).to_string(index=False))


# 10. Save results
all_errors.to_csv(
    "misclassified_urls.csv",
    index=False
)

print("\nSaved all incorrect predictions to misclassified_urls.csv")
print("Analysis completed!")
