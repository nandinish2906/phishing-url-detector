from unittest.mock import patch
from decimal import Decimal

from django.test import Client, TestCase
from django.urls import reverse

from .models import URLScan
from url_analyzer.feature_extractor_v2 import extract_url_features_v2


class AnalyticsTests(TestCase):

    def test_empty_database_analytics(self):
        """Dashboard should display zero values when there are no scans."""

        response = self.client.get(reverse("home"))

        self.assertEqual(response.status_code, 200)

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 0)
        self.assertEqual(analytics["indicator_scans"], 0)
        self.assertEqual(analytics["average_indicator_score"], 0)

    def test_analytics_with_indicator_records(self):
        """Analytics should count indicator categories correctly."""

        URLScan.objects.create(
            submitted_url="https://example.com",
            indicator_score=0,
            indicator_max_score=50,
            indicator_category="No configured structural warning indicators found",
            indicators=[],
            features={}
        )

        URLScan.objects.create(
            submitted_url="https://example.org",
            indicator_score=20,
            indicator_max_score=50,
            indicator_category="Several structural warning indicators found",
            indicators=[],
            features={}
        )

        response = self.client.get(reverse("home"))

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 2)
        self.assertEqual(analytics["indicator_scans"], 2)
        self.assertEqual(analytics["no_indicator_scans"], 1)
        self.assertEqual(analytics["several_indicator_scans"], 1)
        self.assertEqual(analytics["average_indicator_score"], 10)

    def test_historical_ml_records_are_excluded_from_indicator_analytics(self):
        """Old ML records should remain stored but not affect new analytics."""

        URLScan.objects.create(
            submitted_url="https://old-example.com",
            prediction="Phishing",
            risk_score=Decimal("80.00"),
            threshold=Decimal("0.30"),
            features={}
        )

        URLScan.objects.create(
            submitted_url="https://new-example.com",
            indicator_score=10,
            indicator_max_score=50,
            indicator_category="Limited structural warning indicators found",
            indicators=[],
            features={}
        )

        response = self.client.get(reverse("home"))

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 2)
        self.assertEqual(analytics["indicator_scans"], 1)
        self.assertEqual(analytics["limited_indicator_scans"], 1)
        self.assertEqual(analytics["average_indicator_score"], 10)

    def test_old_indicator_scoring_version_is_excluded_from_new_analytics(self):
        """Historical /75 scans should not affect current /50 analytics."""

        URLScan.objects.create(
            submitted_url="https://old-example.com",
            indicator_score=25,
            indicator_max_score=75,
            indicator_category="Several structural warning indicators found",
            indicators=[],
            features={}
        )

        URLScan.objects.create(
            submitted_url="https://new-example.com",
            indicator_score=10,
            indicator_max_score=50,
            indicator_category="Limited structural warning indicators found",
            indicators=[],
            features={}
        )

        response = self.client.get(reverse("home"))

        analytics = response.context["analytics"]

        self.assertEqual(analytics["total_scans"], 2)
        self.assertEqual(analytics["indicator_scans"], 1)
        self.assertEqual(analytics["limited_indicator_scans"], 1)
        self.assertEqual(analytics["several_indicator_scans"], 0)
        self.assertEqual(analytics["average_indicator_score"], 10)


class ScannerWorkflowTests(TestCase):

    def test_post_without_csrf_token_is_rejected(self):
        """POST requests without a CSRF token should be rejected."""

        csrf_client = Client(enforce_csrf_checks=True)

        response = csrf_client.post(
            reverse("home"),
            {"url": "https://example.com"}
        )

        self.assertEqual(response.status_code, 403)
        self.assertEqual(URLScan.objects.count(), 0)

    def test_valid_url_submission(self):
        """A valid URL should be analyzed and saved using static indicators."""

        response = self.client.post(
            reverse("home"),
            {"url": "https://www.google.com"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 1)

        scan = URLScan.objects.first()

        self.assertEqual(
            scan.submitted_url,
            "https://www.google.com"
        )

        self.assertEqual(scan.indicator_score, 0)

        self.assertEqual(
            scan.indicator_category,
            "No configured structural warning indicators found"
        )

        self.assertIsInstance(scan.features, dict)
        self.assertIsInstance(scan.indicators, list)

        self.assertIsNotNone(response.context["result"])
        self.assertIsNone(response.context["error"])

    def test_invalid_url_submission(self):
        """An invalid URL should display an error and not save a scan."""

        response = self.client.post(
            reverse("home"),
            {"url": "invalid-url"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 0)
        self.assertIsNotNone(response.context["error"])

    @patch(
        "scanner.views.analyze_url_indicators",
        side_effect=ValueError("Analysis failed.")
    )
    def test_failed_indicator_analysis_does_not_save_scan(self, mock_analyzer):
        """A failed indicator analysis should not create a database record."""

        response = self.client.post(
            reverse("home"),
            {"url": "https://example.com"}
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(URLScan.objects.count(), 0)
        self.assertEqual(response.context["error"], "Analysis failed.")
        mock_analyzer.assert_called_once()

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
        """History should display indicator-based scan records."""

        URLScan.objects.create(
            submitted_url="https://www.google.com",
            indicator_score=0,
            indicator_category="No configured structural warning indicators found",
            indicators=[],
            features={}
        )

        response = self.client.get(reverse("scan_history"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["scans"]), 1)

        self.assertEqual(
            response.context["scans"][0].submitted_url,
            "https://www.google.com"
        )

    def test_scan_history_preserves_historical_ml_records(self):
        """Old ML records should remain visible in scan history."""

        URLScan.objects.create(
            submitted_url="https://old-example.com",
            prediction="Phishing",
            risk_score=Decimal("80.00"),
            threshold=Decimal("0.30"),
            features={}
        )

        response = self.client.get(reverse("scan_history"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["scans"]), 1)

    def test_scan_history_escapes_html_in_submitted_url(self):
        """HTML in a submitted URL should be escaped in scan history."""

        malicious_url = "https://example.com/<script>alert(1)</script>"

        URLScan.objects.create(
            submitted_url=malicious_url,
            indicator_score=0,
            indicator_max_score=50,
            indicator_category="No configured structural warning indicators found",
            indicators=[],
            features={}
        )

        response = self.client.get(reverse("scan_history"))

        self.assertEqual(response.status_code, 200)

        self.assertIn(
            b"&lt;script&gt;alert(1)&lt;/script&gt;",
            response.content
        )

        self.assertNotIn(
            b"<script>alert(1)</script>",
            response.content
        )

    def test_scan_history_displays_at_most_50_records(self):
        """Scan history should display no more than 50 records."""

        for index in range(55):
            URLScan.objects.create(
                submitted_url=f"https://example.com/test-{index}",
                features={}
            )

        response = self.client.get(reverse("scan_history"))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.context["scans"]), 50)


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
        """Multiple trailing dots should be rejected."""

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
        """Original input length should be checked before stripping."""

        long_url = " " + ("a" * 2048)

        with self.assertRaises(ValueError):
            extract_url_features_v2(long_url)
