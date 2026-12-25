
import os
import sys
import joblib
import pandas as pd

# Find the main project directory
BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )
)

# Add the main project directory to Python's search path
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Import our URL feature extractor
from url_analyzer.feature_extractor_v2 import extract_url_features_v2 as extract_url_features

# Load the saved ML model
MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
   "phishing_model_bundle_v2.joblib"
)

model_bundle = joblib.load(MODEL_PATH)

model = model_bundle["model"]
THRESHOLD = model_bundle["threshold"]
FEATURE_NAMES = model_bundle["feature_names"]


def predict_url(url):
    """
    Extract URL features and predict phishing risk.
    """

    # Extract features from the submitted URL
    features = extract_url_features(url)

    # Arrange features in the exact order used during training
    feature_data = pd.DataFrame(
        [features],
        columns=FEATURE_NAMES
    )

    # Get phishing probability (class 0)
    probabilities = model.predict_proba(feature_data)[0]

    phishing_class_index = list(model.classes_).index(0)

    phishing_probability = probabilities[phishing_class_index]

    # Apply the selected threshold
    if phishing_probability >= THRESHOLD:
        prediction = "Phishing"
    else:
        prediction = "Legitimate"

    return {
        "prediction": prediction,
        "risk_score": round(phishing_probability * 100, 2),
        "threshold": THRESHOLD,
        "features": features
    }
