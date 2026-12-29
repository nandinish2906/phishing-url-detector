
import sys
import unittest
from pathlib import Path

import numpy as np

# Add the main project folder to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from webapp.scanner import ml_service


class FakeModel:

    def __init__(self, probabilities, classes=(0, 1), error=None):
        self.probabilities = probabilities
        self.classes_ = np.array(classes)
        self.error = error

    def predict_proba(self, features):
        if self.error is not None:
            raise self.error

        return self.probabilities


class MLServiceTests(unittest.TestCase):

    def setUp(self):
        self.original_model = ml_service.model
        self.original_threshold = ml_service.THRESHOLD

        ml_service.THRESHOLD = 0.3

    def tearDown(self):
        ml_service.model = self.original_model
        ml_service.THRESHOLD = self.original_threshold

    def set_model(self, probabilities, classes=(0, 1), error=None):
        ml_service.model = FakeModel(
            probabilities,
            classes=classes,
            error=error
        )

    def test_valid_phishing_prediction(self):
        self.set_model([[0.8, 0.2]])

        result = ml_service.predict_url("https://example.com")

        self.assertEqual(result["prediction"], "Phishing")
        self.assertEqual(result["risk_score"], 80.0)
        self.assertEqual(result["threshold"], 0.3)
        self.assertIsInstance(result["features"], dict)

    def test_valid_legitimate_prediction(self):
        self.set_model([[0.2, 0.8]])

        result = ml_service.predict_url("https://example.com")

        self.assertEqual(result["prediction"], "Legitimate")
        self.assertEqual(result["risk_score"], 20.0)

    def test_threshold_boundary_is_phishing(self):
        self.set_model([[0.3, 0.7]])

        result = ml_service.predict_url("https://example.com")

        self.assertEqual(result["prediction"], "Phishing")

    def test_probability_below_threshold_is_legitimate(self):
        self.set_model([[0.29, 0.71]])

        result = ml_service.predict_url("https://example.com")

        self.assertEqual(result["prediction"], "Legitimate")

    def test_probability_above_threshold_is_phishing(self):
        self.set_model([[0.31, 0.69]])

        result = ml_service.predict_url("https://example.com")

        self.assertEqual(result["prediction"], "Phishing")

    def test_rejects_url_with_credentials(self):
        with self.assertRaises(ValueError):
            ml_service.predict_url("https://user:pass@example.com")

    def test_rejects_invalid_port(self):
        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com:99999")

    def test_rejects_unsupported_scheme(self):
        with self.assertRaises(ValueError):
            ml_service.predict_url("javascript:alert(1)")

    def test_rejects_empty_probability_output(self):
        self.set_model([])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_one_probability(self):
        self.set_model([[0.8]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_too_many_probabilities(self):
        self.set_model([[0.3, 0.4, 0.3]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_multiple_prediction_rows(self):
        self.set_model([[0.8, 0.2], [0.7, 0.3]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_missing_phishing_class(self):
        self.set_model([[0.8]], classes=(1,))

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_unexpected_classes(self):
        self.set_model([[0.8, 0.2]], classes=(1, 2))

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_duplicate_classes(self):
        self.set_model([[0.8, 0.2]], classes=(0, 0))

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_nan_probability(self):
        self.set_model([[np.nan, 0.5]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_infinite_probability(self):
        self.set_model([[np.inf, 0.0]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_negative_probability(self):
        self.set_model([[-0.1, 1.1]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_probability_above_one(self):
        self.set_model([[1.1, -0.1]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_probabilities_not_summing_to_one(self):
        self.set_model([[0.4, 0.4]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_rejects_non_numeric_probability_output(self):
        self.set_model([["invalid", "data"]])

        with self.assertRaises(ValueError):
            ml_service.predict_url("https://example.com")

    def test_propagates_unexpected_model_errors(self):
        self.set_model(
            None,
            error=RuntimeError("Simulated model failure")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Simulated model failure"
        ):
            ml_service.predict_url("https://example.com")


if __name__ == "__main__":
    unittest.main()
