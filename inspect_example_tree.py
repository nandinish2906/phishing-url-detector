
import sys
from pathlib import Path
import pandas as pd
import joblib

# Locate the main project folder
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from url_analyzer.feature_extractor import extract_url_features

# Load the trained model
bundle = joblib.load(
    BASE_DIR / "models" / "phishing_model_bundle.joblib"
)

model = bundle["model"]
feature_names = bundle["feature_names"]

# Analyze example.com
url = "https://example.com"
features = extract_url_features(url)

X = pd.DataFrame([features], columns=feature_names)

print("\nFEATURE VALUES")
for name, value in features.items():
    print(f"{name}: {value}")

# Inspect the first decision tree
tree_model = model.estimators_[0]
tree = tree_model.tree_

row = X.to_numpy()[0]

print("\nFIRST TREE DECISION PATH")

node = 0

while tree.children_left[node] != tree.children_right[node]:

    feature_index = tree.feature[node]
    threshold = tree.threshold[node]
    value = row[feature_index]

    direction = "LEFT" if value <= threshold else "RIGHT"

    print(
        f"{feature_names[feature_index]} = {value} "
        f"| threshold = {threshold:.4f} "
        f"| {direction}"
    )

    if value <= threshold:
        node = tree.children_left[node]
    else:
        node = tree.children_right[node]

print("\nLEAF CLASS COUNTS")
print(tree.value[node])

print(
    "First tree predicted class:",
    tree_model.predict(X.to_numpy())[0]
)

from collections import Counter

path_feature_counts = Counter()
phishing_votes = 0
legitimate_votes = 0

for tree_model in model.estimators_:

    tree = tree_model.tree_
    node = 0

    # Follow this tree's decision path
    while tree.children_left[node] != tree.children_right[node]:

        feature_index = tree.feature[node]
        path_feature_counts[feature_names[feature_index]] += 1

        threshold = tree.threshold[node]
        value = row[feature_index]

        if value <= threshold:
            node = tree.children_left[node]
        else:
            node = tree.children_right[node]

    # Record the final prediction
    prediction = int(tree_model.predict(X.to_numpy())[0])

    if prediction == 0:
        phishing_votes += 1
    else:
        legitimate_votes += 1

print("\n========== COMPLETE FOREST ANALYSIS ==========")

print("Total trees:", len(model.estimators_))
print("Phishing votes:", phishing_votes)
print("Legitimate votes:", legitimate_votes)

print("\nFEATURES USED IN DECISION PATHS:")

for feature, count in path_feature_counts.most_common():
    print(f"{feature}: {count} times")
