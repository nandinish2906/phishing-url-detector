
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

print("=" * 70)
print("EXTERNAL DATASET EVALUATION - PHISHGUARD V2")
print("=" * 70)

# 1. Load external dataset
df = pd.read_csv(
    "datasets/external_unseen_features_v2.csv"
)

# 2. Load existing model
bundle = joblib.load(
    "models/phishing_model_bundle_v2.joblib"
)

model = bundle["model"]
feature_names = bundle["feature_names"]
threshold = bundle["threshold"]

# 3. Validate labels
if not set(df["label"].unique()).issubset({0, 1}):
    raise ValueError("Unexpected external dataset labels.")

# Official external mapping:
# 0 = Legitimate
# 1 = Phishing

# Model mapping:
# 0 = Phishing
# 1 = Legitimate

# Convert external labels so phishing is the positive class (1).
y_true = (df["label"] == 1).astype(int)

# 4. Prepare model features
X = df[feature_names]

# 5. Get phishing probabilities
phishing_class_index = list(model.classes_).index(0)

probabilities = model.predict_proba(X)

phishing_probabilities = probabilities[
    :, phishing_class_index
]

# 6. Apply the existing threshold
y_pred = (
    phishing_probabilities >= threshold
).astype(int)

# 7. Calculate metrics
accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_true, phishing_probabilities
)

pr_auc = average_precision_score(
    y_true, phishing_probabilities
)

balanced_accuracy = balanced_accuracy_score(
    y_true, y_pred
)

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

# 8. Display results
print("\nEXPERIMENT INFORMATION")
print("-" * 45)
print("Dataset:", "URL-Phish external unseen-domain subset")
print("Total records:", len(df))
print("Model:", "Existing V2 Random Forest")
print("Threshold:", threshold)
print("Model features:", len(feature_names))

print("\nCLASS DISTRIBUTION")
print("-" * 45)
print("Legitimate:", int((y_true == 0).sum()))
print("Phishing:", int((y_true == 1).sum()))

print("\nEXTERNAL EVALUATION METRICS")
print("-" * 45)
print(f"Accuracy:          {accuracy:.6f}")
print(f"Precision:         {precision:.6f}")
print(f"Recall:            {recall:.6f}")
print(f"F1 Score:          {f1:.6f}")
print(f"ROC-AUC:           {roc_auc:.6f}")
print(f"PR-AUC:            {pr_auc:.6f}")
print(f"Balanced Accuracy: {balanced_accuracy:.6f}")

print("\nCONFUSION MATRIX")
print("-" * 45)
print("Rows = Actual, Columns = Predicted")
print("Order: Legitimate (0), Phishing (1)")
print(cm)

tn, fp, fn, tp = cm.ravel()

print("\nERROR ANALYSIS")
print("-" * 45)
print("True Negatives:", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives:", tp)

print("\nCLASSIFICATION REPORT")
print("-" * 45)

print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        zero_division=0
    )
)

# 9. Save individual predictions
results = pd.DataFrame({
    "url": df["url"],
    "registered_domain": df["registered_domain"],
    "actual_label": y_true,
    "actual_class": [
        "Phishing" if value == 1 else "Legitimate"
        for value in y_true
    ],
    "phishing_probability": phishing_probabilities,
    "predicted_label": y_pred,
    "predicted_class": [
        "Phishing" if value == 1 else "Legitimate"
        for value in y_pred
    ],
    "correct": y_true.to_numpy() == y_pred
})

results.to_csv(
    "external_model_predictions_v2.csv",
    index=False
)

print("\nSaved predictions:")
print("external_model_predictions_v2.csv")

print("\nExternal evaluation completed.")
