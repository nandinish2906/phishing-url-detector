
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from url_analyzer.feature_extractor_v2 import extract_url_features_v2


class TestFeatureExtractorV2(unittest.TestCase):

    # Test 1: Normal HTTPS URL
    def test_normal_https(self):
        result = extract_url_features_v2("https://www.google.com")

        self.assertEqual(result["IsHTTPS"], 1)
        self.assertEqual(result["IsDomainIP"], 0)
        self.assertEqual(result["NoOfSubDomain"], 1)

    # Test 2: Normal HTTP URL
    def test_normal_http(self):
        result = extract_url_features_v2("http://example.com")

        self.assertEqual(result["IsHTTPS"], 0)

    # Test 3: URL without scheme
    def test_missing_scheme(self):
        result = extract_url_features_v2("example.com")

        self.assertEqual(result["IsHTTPS"], 1)

    # Test 4: Domain with multiple subdomains
    def test_multiple_subdomains(self):
        result = extract_url_features_v2(
            "https://sub.login.example.co.uk"
        )

        self.assertEqual(result["NoOfSubDomain"], 2)
        self.assertEqual(result["TLDLength"], 5)

    # Test 5: IPv4 address
    def test_ipv4_address(self):
        result = extract_url_features_v2(
            "https://192.168.1.1/login"
        )

        self.assertEqual(result["IsDomainIP"], 1)
        self.assertEqual(result["NoOfSubDomain"], 0)

    # Test 6: IPv6 address
    def test_ipv6_address(self):
        result = extract_url_features_v2(
            "https://[2001:db8::1]/login"
        )

        self.assertEqual(result["IsDomainIP"], 1)

    # Test 7: Internationalized domain
    def test_unicode_domain(self):
        result = extract_url_features_v2("https://пример.рф")

        self.assertEqual(result["IsDomainIP"], 0)
        self.assertGreater(result["DomainLength"], 0)

    # Test 8: Reject unsupported schemes
    def test_reject_ftp(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("ftp://example.com")

    # Test 9: Reject JavaScript URL
    def test_reject_javascript(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("javascript:alert(1)")

    # Test 10: Reject invalid port
    def test_reject_invalid_port(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("https://example.com:99999")

    # Test 11: Reject port zero
    def test_reject_zero_port(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("https://example.com:0")

    # Test 12: Reject URL with a port but no hostname
    def test_reject_missing_hostname_with_port(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("https://:80/")

    # Test 13: Reject embedded credentials
    def test_reject_credentials(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://user:password@example.com"
            )

    # Test 14: Reject invalid percent encoding
    def test_reject_invalid_percent_encoding(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("https://example.com/%ZZ")

    # Test 15: Reject whitespace
    def test_reject_whitespace(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2(
                "https://example.com/path with space"
            )

    # Test 16: Reject localhost
    def test_reject_localhost(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("http://localhost")

    # Test 17: Reject unrecognized public suffix
    def test_reject_unrecognized_suffix(self):
        with self.assertRaises(ValueError):
            extract_url_features_v2("https://例え.テスト")


if __name__ == "__main__":
    unittest.main(verbosity=2)
