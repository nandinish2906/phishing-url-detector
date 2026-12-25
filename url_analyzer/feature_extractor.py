
import re
import ipaddress
from urllib.parse import urlparse


def extract_url_features(url):
    """
    Extract basic security-related features from a URL.
    This function does not visit or connect to the website.
    """

    if not isinstance(url, str) or not url.strip():
        raise ValueError("Please enter a valid URL.")

    url = url.strip()

    # Add a temporary scheme if the user has not provided one.
    if "://" not in url:
        url_to_parse = "https://" + url
    else:
        url_to_parse = url

    parsed_url = urlparse(url_to_parse)

    domain = parsed_url.hostname

    if not domain:
        raise ValueError("The URL does not contain a valid domain.")

    domain = domain.lower().rstrip(".")
    full_url = url.strip()

    # 1. URL length
    url_length = len(full_url)

    # 2. Domain length
    domain_length = len(domain)

    # 3. Check whether the domain is an IP address
    try:
        ipaddress.ip_address(domain)
        is_domain_ip = 1
    except ValueError:
        is_domain_ip = 0

    # 4. Count subdomains
    domain_parts = domain.split(".")
    no_of_subdomain = max(len(domain_parts) - 2, 0)

    # 5. TLD length (basic last-part approximation)
    tld = domain_parts[-1] if len(domain_parts) > 1 else ""
    tld_length = len(tld)

    # 6. Check HTTPS
    is_https = 1 if parsed_url.scheme.lower() == "https" else 0

    # 7. Count letters and digits
    no_of_letters = sum(char.isalpha() for char in full_url)
    no_of_digits = sum(char.isdigit() for char in full_url)

    letter_ratio = no_of_letters / url_length
    digit_ratio = no_of_digits / url_length

    # 8. Count URL special characters
    no_of_equals = full_url.count("=")
    no_of_question_marks = full_url.count("?")
    no_of_ampersands = full_url.count("&")

    # 9. Count other special characters
    special_characters = re.findall(r"[^a-zA-Z0-9]", full_url)
    no_of_other_special_chars = len(special_characters)

    special_char_ratio = no_of_other_special_chars / url_length

    # 10. Check for obfuscation indicators
    no_of_obfuscated_chars = full_url.lower().count("%")
    has_obfuscation = 1 if no_of_obfuscated_chars > 0 else 0

    obfuscation_ratio = no_of_obfuscated_chars / url_length

    # Return extracted features
    features = {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "TLDLength": tld_length,
        "NoOfSubDomain": no_of_subdomain,
        "HasObfuscation": has_obfuscation,
        "NoOfObfuscatedChar": no_of_obfuscated_chars,
        "ObfuscationRatio": obfuscation_ratio,
        "NoOfLettersInURL": no_of_letters,
        "LetterRatioInURL": letter_ratio,
        "NoOfDegitsInURL": no_of_digits,
        "DegitRatioInURL": digit_ratio,
        "NoOfEqualsInURL": no_of_equals,
        "NoOfQMarkInURL": no_of_question_marks,
        "NoOfAmpersandInURL": no_of_ampersands,
        "NoOfOtherSpecialCharsInURL": no_of_other_special_chars,
        "SpacialCharRatioInURL": special_char_ratio,
        "IsHTTPS": is_https
    }

    return features


# Test the feature extractor when this file is run directly.
if __name__ == "__main__":

    test_url = "https://www.example.com/login?user=test"

    print("\nURL FEATURE EXTRACTION TEST")
    print("=" * 45)
    print("Input URL:", test_url)

    extracted_features = extract_url_features(test_url)

    for feature, value in extracted_features.items():
        print(f"{feature}: {value}")

    print("=" * 45)
    print("Feature extraction completed successfully!")
