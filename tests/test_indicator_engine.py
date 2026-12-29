
import math
import unittest

from url_analyzer.indicator_engine import analyze_url_indicators


class IndicatorEngineTests(unittest.TestCase):

    def setUp(self):
        self.base_features = {
            "URLLength": 22,
            "IsDomainIP": 0,
            "NoOfSubDomain": 1,
            "HasObfuscation": 0,
            "NoOfObfuscatedChar": 0,
            "NoOfQMarkInURL": 0,
            "NoOfEqualsInURL": 0,
            "NoOfOtherSpecialCharsInURL": 5,
            "SpacialCharRatioInURL": 0.22,
        }

    def analyze(self, changes=None):
        features = self.base_features.copy()

        if changes:
            features.update(changes)

        return analyze_url_indicators(features)

    def test_normal_url_has_zero_score(self):
        result = self.analyze()

        self.assertEqual(result["score"], 0)
        self.assertEqual(len(result["indicators"]), 0)

    def test_ip_hostname_rule(self):
        result = self.analyze({"IsDomainIP": 1})

        self.assertEqual(result["score"], 20)

    def test_long_url_rule(self):
        result = self.analyze({"URLLength": 150})

        self.assertEqual(result["score"], 10)

    def test_very_long_url_rule(self):
        result = self.analyze({"URLLength": 250})

        self.assertEqual(result["score"], 15)

    def test_many_subdomains_rule(self):
        result = self.analyze({"NoOfSubDomain": 3})

        self.assertEqual(result["score"], 10)

    def test_percent_encoding_does_not_add_points(self):
        result = self.analyze({
            "HasObfuscation": 1,
            "NoOfObfuscatedChar": 1,
        })

        self.assertEqual(result["score"], 0)
        self.assertEqual(len(result["indicators"]), 0)

    def test_multiple_percent_encoded_characters_do_not_add_points(self):
        result = self.analyze({
            "HasObfuscation": 1,
            "NoOfObfuscatedChar": 5,
        })

        self.assertEqual(result["score"], 0)
        self.assertEqual(len(result["indicators"]), 0)

    def test_complex_query_rule(self):
        result = self.analyze({
            "NoOfQMarkInURL": 1,
            "NoOfEqualsInURL": 5,
        })

        self.assertEqual(result["score"], 5)

    def test_special_character_count_does_not_add_points(self):
        result = self.analyze({
            "NoOfOtherSpecialCharsInURL": 100,
            "SpacialCharRatioInURL": 0.95,
        })

        self.assertEqual(result["score"], 0)
        self.assertEqual(len(result["indicators"]), 0)

    def test_special_character_features_are_not_required(self):
        features = self.base_features.copy()

        features.pop("NoOfOtherSpecialCharsInURL")
        features.pop("SpacialCharRatioInURL")

        result = analyze_url_indicators(features)

        self.assertEqual(result["score"], 0)

    def test_maximum_score(self):
        result = self.analyze({
            "IsDomainIP": 1,
            "URLLength": 250,
            "NoOfSubDomain": 3,
            "NoOfQMarkInURL": 1,
            "NoOfEqualsInURL": 5,
        })

        self.assertEqual(result["score"], 50)
        self.assertEqual(result["max_score"], 50)

    def test_category_boundaries(self):
        cases = [
            (0, "No configured structural warning indicators found"),
            (10, "Limited structural warning indicators found"),
            (20, "Several structural warning indicators found"),
            (40, "Multiple structural warning indicators found"),
        ]

        for expected_score, expected_category in cases:

            if expected_score == 0:
                result = self.analyze()

            elif expected_score == 10:
                result = self.analyze({"URLLength": 150})

            elif expected_score == 20:
                result = self.analyze({"IsDomainIP": 1})

            else:
                result = self.analyze({
                    "IsDomainIP": 1,
                    "URLLength": 150,
                    "NoOfSubDomain": 3,
                })

            self.assertEqual(result["score"], expected_score)
            self.assertEqual(result["category"], expected_category)

    def test_missing_feature_is_rejected(self):
        features = self.base_features.copy()
        del features["URLLength"]

        with self.assertRaises(ValueError):
            analyze_url_indicators(features)

    def test_negative_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"URLLength": -1})

    def test_invalid_binary_feature_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"IsDomainIP": 2})

    def test_fractional_integer_feature_is_rejected(self):
        """Count-based features must contain whole numbers."""

        features = self.base_features.copy()
        features["NoOfSubDomain"] = 2.5

        with self.assertRaisesRegex(
            ValueError,
            "NoOfSubDomain must be a whole number."
        ):
            analyze_url_indicators(features)

    def test_nan_value_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"URLLength": math.nan})

    def test_positive_infinity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"URLLength": math.inf})

    def test_negative_infinity_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"URLLength": -math.inf})

    def test_boolean_url_length_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"URLLength": True})

    def test_boolean_subdomain_count_is_rejected(self):
        with self.assertRaises(ValueError):
            self.analyze({"NoOfSubDomain": True})

    def test_very_large_integer_is_rejected_cleanly(self):
        with self.assertRaisesRegex(
            ValueError,
            "Required feature values must be numeric."
        ):
            self.analyze({"URLLength": 10**10000})


    def test_non_dictionary_input_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Features must be provided as a dictionary."
        ):
            analyze_url_indicators(["https://example.com"])

    def test_each_required_feature_is_checked(self):
        required_features = [
            "URLLength",
            "IsDomainIP",
            "NoOfSubDomain",
            "HasObfuscation",
            "NoOfObfuscatedChar",
            "NoOfQMarkInURL",
            "NoOfEqualsInURL",
        ]

        for feature_name in required_features:
            with self.subTest(feature=feature_name):
                features = self.base_features.copy()
                del features[feature_name]

                with self.assertRaisesRegex(
                    ValueError,
                    "Missing required features:"
                ):
                    analyze_url_indicators(features)

    def test_invalid_obfuscation_binary_feature_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "HasObfuscation must be either 0 or 1."
        ):
            self.analyze({"HasObfuscation": 2})

    def test_fractional_obfuscation_flag_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "HasObfuscation must be a whole number."
        ):
            self.analyze({"HasObfuscation": 0.5})

    def test_extra_feature_is_accepted(self):
        features = self.base_features.copy()
        features["UnexpectedFeature"] = 123

        result = analyze_url_indicators(features)

        self.assertEqual(result["score"], 0)

    def test_category_transition_boundaries(self):
        cases = [
            (
                {"URLLength": 250},
                15,
                "Limited structural warning indicators found",
            ),
            (
                {"IsDomainIP": 1},
                20,
                "Several structural warning indicators found",
            ),
            (
                {"IsDomainIP": 1, "URLLength": 250},
                35,
                "Several structural warning indicators found",
            ),
            (
                {
                    "IsDomainIP": 1,
                    "URLLength": 150,
                    "NoOfSubDomain": 3,
                },
                40,
                "Multiple structural warning indicators found",
            ),
        ]

        for changes, expected_score, expected_category in cases:
            with self.subTest(score=expected_score):
                result = self.analyze(changes)

                self.assertEqual(result["score"], expected_score)
                self.assertEqual(result["category"], expected_category)

    def test_inconsistent_obfuscation_features_are_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Obfuscation features are inconsistent."
        ):
            self.analyze({
                "HasObfuscation": 0,
                "NoOfObfuscatedChar": 5,
            })


if __name__ == "__main__":
    unittest.main()
