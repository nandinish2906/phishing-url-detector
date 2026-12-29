
import math

"""
Explainable static URL indicator engine.

This module evaluates URL features without visiting the submitted URL.
Its score represents structural warning indicators, not phishing probability.
"""


def analyze_url_indicators(features):

    if not isinstance(features, dict):
        raise ValueError("Features must be provided as a dictionary.")

    required_features = [
        "URLLength",
        "IsDomainIP",
        "NoOfSubDomain",
        "HasObfuscation",
        "NoOfObfuscatedChar",
        "NoOfQMarkInURL",
        "NoOfEqualsInURL",
    ]

    missing = [
        name for name in required_features
        if name not in features
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {', '.join(missing)}"
        )

    if any(
        isinstance(features[name], bool)
        for name in required_features
    ):
        raise ValueError(
            "Required feature values must be numeric, not boolean."
        )

    try:
        values = {
            name: float(features[name])
            for name in required_features
        }
    except (TypeError, ValueError, OverflowError):
        raise ValueError("Required feature values must be numeric.")

    if not all(math.isfinite(value) for value in values.values()):
        raise ValueError("Feature values must be finite numbers.")

    if any(value < 0 for value in values.values()):
        raise ValueError("Feature values cannot be negative.")

    integer_features = [
        "URLLength",
        "IsDomainIP",
        "NoOfSubDomain",
        "HasObfuscation",
        "NoOfObfuscatedChar",
        "NoOfQMarkInURL",
        "NoOfEqualsInURL",
    ]

    for name in integer_features:
        if not values[name].is_integer():
            raise ValueError(
                f"{name} must be a whole number."
            )

    if values["IsDomainIP"] not in (0, 1):
        raise ValueError("IsDomainIP must be either 0 or 1.")

    if values["HasObfuscation"] not in (0, 1):
        raise ValueError("HasObfuscation must be either 0 or 1.")

    if (
        values["HasObfuscation"] == 0
        and values["NoOfObfuscatedChar"] > 0
    ) or (
        values["HasObfuscation"] == 1
        and values["NoOfObfuscatedChar"] == 0
    ):
        raise ValueError("Obfuscation features are inconsistent.")

    indicators = []
    score = 0

    def add_indicator(code, title, explanation, points):
        nonlocal score

        indicators.append({
            "code": code,
            "title": title,
            "explanation": explanation,
            "points": points,
            "severity": "warning",
        })

        score += points

    # GROUP 1: Hostname structure (maximum 20 points)
    if values["IsDomainIP"] == 1:
        add_indicator(
            "IP_HOSTNAME",
            "IP address used as hostname",
            "The URL uses an IP address instead of a conventional domain name.",
            20,
        )

    # GROUP 2: URL length (maximum 15 points)
    if values["URLLength"] > 200:
        add_indicator(
            "VERY_LONG_URL",
            "Very long URL",
            "The URL exceeds 200 characters.",
            15,
        )
    elif values["URLLength"] > 100:
        add_indicator(
            "LONG_URL",
            "Long URL",
            "The URL exceeds 100 characters.",
            10,
        )

    # GROUP 3: Subdomain structure (maximum 10 points)
    if values["NoOfSubDomain"] >= 3:
        add_indicator(
            "MANY_SUBDOMAINS",
            "Multiple subdomains",
            "The hostname contains three or more subdomains.",
            10,
        )

    # GROUP 4: Percent encoding is recorded but not independently scored.
    # Percent encoding is a normal URL mechanism and is not proof of obfuscation.

    # GROUP 5: Query complexity (maximum 5 points)
    if (
        values["NoOfQMarkInURL"] > 0
        and values["NoOfEqualsInURL"] >= 5
    ):
        add_indicator(
            "COMPLEX_QUERY",
            "Complex query parameters",
            "The URL contains a query string with five or more equals signs.",
            5,
        )

    # Maximum possible score = 50 points.
    max_score = 50

    if score == 0:
        category = "No configured structural warning indicators found"
    elif score < 20:
        category = "Limited structural warning indicators found"
    elif score < 40:
        category = "Several structural warning indicators found"
    else:
        category = "Multiple structural warning indicators found"

    return {
        "score": score,
        "max_score": max_score,
        "category": category,
        "indicators": indicators,
        "disclaimer": (
            "This score represents structural URL warning indicators. "
            "It is not a probability or confirmation of phishing. "
            "A URL without detected indicators is not guaranteed to be safe. "
            "The scoring rules are heuristic and are not calibrated "
            "to represent real-world phishing risk."
        ),
    }
