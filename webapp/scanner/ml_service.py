
import os
import sys
import joblib
import numpy as np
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

    # Validate the model's expected classes
    classes = list(model.classes_)

    if len(classes) != 2 or set(classes) != {0, 1}:
        raise ValueError(
            "The ML model must contain both expected classes: "
            "0 (Phishing) and 1 (Legitimate)."
        )

    # Obtain and validate the probability output
    try:
        probability_matrix = np.asarray(
            model.predict_proba(feature_data),
            dtype=float
        )
    except (TypeError, ValueError) as error:
        raise ValueError(
            "The ML model returned invalid probability data."
        ) from error

    # Require exactly one input row and two class probabilities
    if probability_matrix.shape != (1, len(classes)):
        raise ValueError(
            "The ML model returned an unexpected probability shape."
        )

    probabilities = probability_matrix[0]

    # Check for NaN and infinite values
    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            "The ML model returned non-finite probabilities."
        )

    # Check that probabilities are between 0 and 1
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError(
            "The ML model returned probabilities outside the 0 to 1 range."
        )

    # Probabilities for all classes must add up to 1
    if not np.isclose(
        np.sum(probabilities),
        1.0,
        rtol=1e-7,
        atol=1e-8
    ):
        raise ValueError(
            "The ML model returned probabilities that do not sum to 1."
        )

    # Get phishing probability (class 0)
    phishing_class_index = classes.index(0)
    phishing_probability = float(
        probabilities[phishing_class_index]
    )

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
