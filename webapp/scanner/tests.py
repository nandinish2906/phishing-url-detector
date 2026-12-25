from .ml_service import extract_url_features as extract_url_features_v2
from unittest.mock import patch
from decimal import Decimal

from django.test import TestCase
from django.urls import reverse

from .models import URLScan


class AnalyticsTests(TestCase):

    def test_empty_database_analytics(self):
        """Dashboard should display zero values when there are no scans."""

        response = self.client.get(reverse("home"))

        self.assertEqual(response.status_code, 200)

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 0)
        self.assertEqual(analytics["phishing_scans"], 0)
        self.assertEqual(analytics["legitimate_scans"], 0)
        self.assertEqual(analytics["average_risk_score"], 0)

    def test_analytics_with_scan_records(self):
        """Dashboard should calculate scan counts and average risk correctly."""

        URLScan.objects.create(
            submitted_url="https://example-phishing.test",
            prediction="Phishing",
            risk_score=Decimal("80.00"),
            threshold=Decimal("0.30"),
            features={}
        )

        URLScan.objects.create(
            submitted_url="https://www.google.com",
            prediction="Legitimate",
            risk_score=Decimal("0.23"),
            threshold=Decimal("0.30"),
            features={}
        )

        response = self.client.get(reverse("home"))

        self.assertEqual(response.status_code, 200)

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 2)
        self.assertEqual(analytics["phishing_scans"], 1)
        self.assertEqual(analytics["legitimate_scans"], 1)
        self.assertEqual(
            analytics["average_risk_score"],
            Decimal("40.115")
        )

    def test_duplicate_submissions_are_counted_separately(self):
        """Repeated submissions should be counted as separate scan events."""

        for _ in range(2):
            URLScan.objects.create(
                submitted_url="https://www.google.com",
                prediction="Legitimate",
                risk_score=Decimal("0.23"),
                threshold=Decimal("0.30"),
                features={}
            )

        response = self.client.get(reverse("home"))

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 2)
        self.assertEqual(analytics["legitimate_scans"], 2)


class ScannerWorkflowTests(TestCase):

    @patch("scanner.views.predict_url")
    def test_valid_url_submission(self, mock_predict):
        """A valid scan should be predicted and saved."""

        mock_predict.return_value = {
            "prediction": "Legitimate",
            "risk_score": Decimal("0.23"),
            "threshold": Decimal("0.30"),
            "features": {"URLLength": 19}
        }

        response = self.client.post(
            reverse("home"),
            {"url": "https://www.google.com"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 1)

        scan = URLScan.objects.first()

        self.assertEqual(scan.submitted_url, "https://www.google.com")
        self.assertEqual(scan.prediction, "Legitimate")
        self.assertEqual(scan.risk_score, Decimal("0.23"))

        mock_predict.assert_called_once_with(
            "https://www.google.com"
        )

    @patch("scanner.views.predict_url")
    def test_invalid_url_submission(self, mock_predict):
        """An invalid URL should display an error and not save a scan."""

        mock_predict.side_effect = ValueError("Invalid URL")

        response = self.client.post(
            reverse("home"),
            {"url": "invalid-url"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 0)
        self.assertEqual(response.context["error"], "Invalid URL")

    def test_empty_url_submission(self):
        """An empty submission should display an error."""

        response = self.client.post(
            reverse("home"),
            {"url": ""}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 0)
        self.assertEqual(
            response.context["error"],
            "Please enter a URL."
        )

    def test_scan_history_page(self):
        """The history page should display recorded scan events."""

        URLScan.objects.create(
            submitted_url="https://www.google.com",
            prediction="Legitimate",
            risk_score=Decimal("0.23"),
            threshold=Decimal("0.30"),
            features={}
        )

        response = self.client.get(reverse("scan_history"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["scans"]), 1)
        self.assertEqual(
            response.context["scans"][0].submitted_url,
            "https://www.google.com"
        )


class URLFeatureExtractorSecurityTests(TestCase):

    def test_accepts_valid_http_and_https_urls(self):
        """Both supported URL schemes should be accepted."""

        http_features = extract_url_features_v2(
            "http://example.com"
        )

        https_features = extract_url_features_v2(
            "https://example.com"
        )

        self.assertEqual(http_features["IsHTTPS"], 0)
        self.assertEqual(https_features["IsHTTPS"], 1)

    def test_accepts_single_trailing_dot_in_hostname(self):
        """A single trailing dot in a hostname should be accepted."""

        features = extract_url_features_v2(
            "https://example.com./login"
        )

        self.assertEqual(features["IsHTTPS"], 1)

    def test_rejects_multiple_trailing_dots_in_hostname(self):
        """Multiple trailing dots in a hostname should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com../login"
            )

    def test_rejects_unsupported_scheme(self):
        """Non-HTTP schemes should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2("javascript:alert(1)")

    def test_rejects_embedded_credentials(self):
        """URLs containing usernames or passwords should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://user:password@example.com"
            )

    def test_rejects_invalid_port(self):
        """Ports outside the valid range should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com:99999"
            )

    def test_rejects_invalid_percent_encoding(self):
        """Malformed percent encoding should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com/%ZZ"
            )

    def test_rejects_whitespace(self):
        """URLs containing whitespace should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com/my page"
            )

    def test_rejects_backslashes(self):
        """Backslashes should not be accepted in URLs."""

        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com\\login"
            )

    def test_rejects_empty_input(self):
        """Empty input should be rejected."""

        with self.assertRaises(ValueError):
            extract_url_features_v2("")


    def test_rejects_url_exceeding_maximum_length(self):
        """URLs longer than 2048 characters should be rejected."""

        long_url = "https://example.com/" + ("a" * 2048)

        with self.assertRaises(ValueError):
            extract_url_features_v2(long_url)

    def test_rejects_url_exceeding_maximum_length_with_surrounding_spaces(self):
        """The original input length should be checked before stripping."""

        long_url = " " + ("a" * 2048)

        with self.assertRaises(ValueError):
            extract_url_features_v2(long_url)



