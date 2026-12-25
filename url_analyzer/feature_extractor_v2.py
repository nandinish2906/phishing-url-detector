
import re
import ipaddress
from urllib.parse import urlsplit

import tldextract


# Use the bundled Public Suffix List.
# Do not download or refresh suffix data during URL analysis.
TLD_EXTRACTOR = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=False
)

FEATURE_NAMES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]


def extract_url_features_v2(url):
    """
    Extract 18 URL features using improved URL validation.

    This function:
    - Does not visit or connect to the submitted URL.
    - Accepts HTTP and HTTPS URLs only.
    - Validates ports and percent encoding.
    - Normalizes internationalized domain names.
    - Uses Public Suffix List-based domain parsing.

    V2 features must only be used with a model
    trained using this same V2 extractor.
    """

        # 1. Basic input validation.
    if not isinstance(url, str):
        raise ValueError("Please enter a valid URL.")

    # Enforce maximum URL length before normalization.
    if len(url) > 2048:
        raise ValueError(
            "URL exceeds the maximum allowed length of 2048 characters."
        )

    original_url = url.strip()

    if not original_url:
        raise ValueError("Please enter a valid URL.")

    # Reject whitespace, control characters and backslashes.
    if any(
        char.isspace() or ord(char) < 32 or ord(char) == 127
        for char in original_url
    ):
        raise ValueError(
            "URL must not contain whitespace or control characters."
        )

    if "\\" in original_url:
        raise ValueError("Backslashes are not allowed in URLs.")
    
    # 2. Validate percent encoding.
    if re.search(r"%(?![0-9A-Fa-f]{2})", original_url):
        raise ValueError("URL contains invalid percent encoding.")

    # 3. Identify explicit URL schemes.
    if "://" in original_url:
        url_to_parse = original_url

    else:
        # Allow domain:port inputs such as example.com:443/login.
        host_port_match = re.match(
            r"^[^:/?#]+:\d+(?:/|$)",
            original_url
        )

        if host_port_match:
            url_to_parse = "https://" + original_url

        elif re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", original_url):
            raise ValueError(
                "Only HTTP and HTTPS URLs are supported. "
                "Use :// after the scheme."
            )

        else:
            # Assume HTTPS if no scheme or port is provided.
            url_to_parse = "https://" + original_url

    
    # 4. Parse URL.
    try:
        parsed = urlsplit(url_to_parse)

        if parsed.scheme.lower() not in ("http", "https"):
            raise ValueError("Only HTTP and HTTPS URLs are supported.")

        if not parsed.netloc:
            raise ValueError("URL must contain a hostname.")

        # Accessing .port validates its numeric range.
        port = parsed.port

        if port is not None and not (1 <= port <= 65535):
            raise ValueError("Port must be between 1 and 65535.")

        if parsed.username is not None or parsed.password is not None:
            raise ValueError(
                "URLs containing embedded credentials are not allowed."
            )

        hostname = parsed.hostname

    except ValueError as error:
        raise ValueError(f"Invalid URL: {error}") from error

    

        if not hostname:
          raise ValueError("URL must contain a valid hostname.")

    # Normalize hostname.
    if hostname.endswith("."):
        hostname = hostname[:-1]

    hostname = hostname.lower()

    if not hostname:
        raise ValueError("URL must contain a valid hostname.")

    # 5. Identify and validate IP addresses.
    try:
        ip_address = ipaddress.ip_address(hostname)
        is_domain_ip = 1
        normalized_host = str(ip_address)
        no_of_subdomain = 0
        tld_length = 0

    except ValueError:
        is_domain_ip = 0

        # Convert internationalized domains to ASCII IDNA form.
        try:
            normalized_host = hostname.encode("idna").decode("ascii").lower()
        except UnicodeError as error:
            raise ValueError("Invalid internationalized domain name.") from error

        # Validate hostname length.
        if len(normalized_host) > 253:
            raise ValueError("Hostname is too long.")

        labels = normalized_host.split(".")

        if any(not label for label in labels):
            raise ValueError("Hostname contains an empty label.")

        # Validate each hostname label.
        for label in labels:
            if len(label) > 63:
                raise ValueError("Hostname label is too long.")

            if not re.fullmatch(r"[a-z0-9-]+", label):
                raise ValueError("Hostname contains invalid characters.")

            if label.startswith("-") or label.endswith("-"):
                raise ValueError("Hostname labels cannot start or end with a hyphen.")

        # 6. Parse registered domain and subdomains.
        extracted = TLD_EXTRACTOR(normalized_host)

        if not extracted.domain or not extracted.suffix:
            raise ValueError(
                "A publicly registered domain with a recognized suffix is required."
            )

        no_of_subdomain = (
            len(extracted.subdomain.split("."))
            if extracted.subdomain
            else 0
        )

        # For V2, TLDLength means the complete public suffix length.
        tld_length = len(extracted.suffix)

    # 7. Domain length uses the normalized ASCII hostname.
    domain_length = len(normalized_host)

    # 8. HTTPS indicator.
    is_https = 1 if parsed.scheme.lower() == "https" else 0

    # 9. Character-based features use the original submitted URL.
    url_length = len(original_url)

    no_of_letters = sum(char.isalpha() for char in original_url)
    no_of_digits = sum(char.isdigit() for char in original_url)

    letter_ratio = no_of_letters / url_length
    digit_ratio = no_of_digits / url_length

    no_of_equals = original_url.count("=")
    no_of_question_marks = original_url.count("?")
    no_of_ampersands = original_url.count("&")

    special_characters = re.findall(
        r"[^a-zA-Z0-9]",
        original_url
    )

    no_of_other_special_chars = len(special_characters)
    special_char_ratio = no_of_other_special_chars / url_length

    # 10. Percent-encoding indicators.
    no_of_obfuscated_chars = original_url.count("%")
    has_obfuscation = 1 if no_of_obfuscated_chars > 0 else 0
    obfuscation_ratio = no_of_obfuscated_chars / url_length

    # 11. Return features in a stable order.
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


if __name__ == "__main__":
    test_url = "https://www.example.com/login?user=test"

    print("FEATURE EXTRACTOR V2 TEST")
    print("=" * 45)

    result = extract_url_features_v2(test_url)

    for feature, value in result.items():
        print(f"{feature}: {value}")

    print("\nFeature extraction completed.")
