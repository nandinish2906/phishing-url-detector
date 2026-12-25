
import pandas as pd
import tldextract

from urllib.parse import urlparse
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import RandomForestClassifier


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


# 3. Prepare data
X = df.drop(columns=["URL", "label", "registered_domain"])
y = df["label"]
groups = df["registered_domain"]


# 4. Recreate the same unseen-domain split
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

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)

phishing_column = list(model.classes_).index(0)

phishing_probabilities = probabilities[:, phishing_column]


# 6. Calculate feature importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("\n" + "=" * 55)
print("TOP 18 FEATURE IMPORTANCES")
print("=" * 55)

print(importance_df.to_string(index=False))

importance_df.to_csv(
    "feature_importance.csv",
    index=False
)


# 7. Identify error types
results = df.iloc[test_indices][
    ["URL", "label", "registered_domain"]
].copy()

results["predicted_label"] = predictions
results["phishing_probability"] = phishing_probabilities

results["error_type"] = "Correct"

results.loc[
    (results["label"] == 0) &
    (results["predicted_label"] == 1),
    "error_type"
] = "False Negative"

results.loc[
    (results["label"] == 1) &
    (results["predicted_label"] == 0),
    "error_type"
] = "False Positive"


# 8. Compare feature values by prediction group
feature_data = X_test.reset_index(drop=True).copy()

feature_data["error_type"] = (
    results["error_type"].reset_index(drop=True)
)

summary = feature_data.groupby("error_type").mean(numeric_only=True).T

print("\n" + "=" * 55)
print("AVERAGE FEATURE VALUES BY PREDICTION GROUP")
print("=" * 55)

print(summary.to_string())

summary.to_csv("error_feature_summary.csv")


# 9. Find domains with the most missed phishing URLs
false_negatives = results[
    results["error_type"] == "False Negative"
]

domain_counts = (
    false_negatives.groupby("registered_domain")
    .size()
    .sort_values(ascending=False)
    .head(15)
)

print("\n" + "=" * 55)
print("DOMAINS WITH MOST MISSED PHISHING URLS")
print("=" * 55)

print(domain_counts.to_string())

domain_counts.to_csv("false_negative_domains.csv")


# 10. Save detailed error records with their features
error_details = results.reset_index(drop=True).join(
    X_test.reset_index(drop=True)
)

error_details[
    error_details["error_type"] != "Correct"
].to_csv(
    "misclassified_urls_detailed.csv",
    index=False
)


print("\nInvestigation files saved:")
print("1. feature_importance.csv")
print("2. error_feature_summary.csv")
print("3. false_negative_domains.csv")
print("4. misclassified_urls_detailed.csv")

print("\nFeature investigation completed!")
