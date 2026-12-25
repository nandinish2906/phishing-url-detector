
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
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
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. Set project paths
# --------------------------------------------------

project_folder = Path(__file__).parent

dataset_path = (
    project_folder
    / "datasets"
    / "processed_training_data.csv"
)

models_folder = project_folder / "models"
models_folder.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Load processed dataset
# --------------------------------------------------

print("Loading processed training dataset...")

df = pd.read_csv(dataset_path)

# URL is not used as a direct ML feature.
# Label is the answer the model must learn to predict.

X = df.drop(columns=["URL", "label"])
y = df["label"]

feature_names = X.columns.tolist()

print("Total records:", len(df))
print("Total features:", len(feature_names))


# --------------------------------------------------
# 3. Split training and testing data
# --------------------------------------------------

print("\nSplitting dataset...")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------------------------
# 4. Define machine learning models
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
# 5. Train and evaluate each model
# --------------------------------------------------

results = []

print("\nStarting model training...")

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    y_pred = model.predict(X_test)

    # Get probability of phishing (label 0)
    phishing_class_index = list(model.classes_).index(0)

    y_phishing_probability = model.predict_proba(X_test)[
        :, phishing_class_index
    ]

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        pos_label=0,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        (y_test == 0).astype(int),
        y_phishing_probability
    )

    # Display results
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Phishing", "Legitimate"],
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_test,
            y_pred,
            labels=[0, 1]
        )
    )

    # Store results
    results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision_Phishing": precision,
        "Recall_Phishing": recall,
        "F1_Phishing": f1,
        "ROC_AUC": roc_auc
    })

    # Save trained model
    model_filename = (
        model_name.lower().replace(" ", "_") + ".joblib"
    )

    joblib.dump(
        model,
        models_folder / model_filename
    )

    print(f"\nModel saved: {model_filename}")


# --------------------------------------------------
# 6. Compare all models
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1_Phishing",
    ascending=False
)

results_path = project_folder / "model_comparison.csv"

results_df.to_csv(results_path, index=False)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))

print("\nResults saved at:")
print(results_path)

print("\nAll trained models saved inside:")
print(models_folder)

print("\n" + "=" * 70)
print("MODEL TRAINING COMPLETED!")
print("=" * 70)
