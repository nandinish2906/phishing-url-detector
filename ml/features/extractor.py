"""
URL feature extraction for phishing detection.

IMPORTANT DESIGN RULES
1. Pure string analysis. This module NEVER opens, resolves or fetches a URL.
2. The same code is used for training and for the web app, so the model sees
   identical features in both places (prevents training/serving skew).
3. Every feature is numeric, so models can use it directly.

Public API
    normalize_url(raw)            -> str   (validates, may raise InvalidURLError)
    extract_features(url)         -> dict[str, float]
    features_to_vector(features)  -> list[float]  (always in FEATURE_NAMES order)
    extract_features_df(urls)     -> (DataFrame, list_of_invalid_urls)
    FEATURE_NAMES, FEATURE_GROUPS, FEATURE_DESCRIPTIONS
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from urllib.parse import parse_qsl, unquote, urlsplit

import tldextract

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

MAX_URL_LENGTH = 2048
MAX_HOST_LENGTH = 253

# suffix_list_urls=() -> use the bundled public-suffix snapshot, no network calls.
_TLD_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=())

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "verify", "update", "secure", "account", "banking",
    "confirm", "password", "wallet", "webscr", "invoice", "suspend",
    "unlock", "authenticate", "billing", "support", "recover",
)

# Frequently impersonated brands (lowercase). Extend as you like.
BRAND_NAMES = (
    "paypal", "apple", "google", "microsoft", "amazon", "netflix", "facebook",
    "instagram", "whatsapp", "linkedin", "dropbox", "adobe", "dhl", "fedex",
    "paytm", "phonepe", "hdfc", "icici", "sbi", "axisbank", "binance",
    "coinbase", "metamask",
)

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly",
    "rebrand.ly", "cutt.ly", "shorturl.at", "tiny.cc",
}

# TLDs often abused in phishing campaigns. NOTE: this reflects dataset bias as
# much as reality; we will test the model with and without it.
SUSPICIOUS_TLDS = {
    "zip", "mov", "top", "xyz", "tk", "ml", "ga", "cf", "gq", "click",
    "country", "work", "support", "icu", "buzz", "cyou", "rest", "monster",
    "cam", "sbs",
}

_DANGEROUS_SCHEME_RE = re.compile(
    r"^(javascript|data|file|vbscript|mailto|ftp|blob|about):", re.IGNORECASE
)
_HAS_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.\-]*://")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")


class InvalidURLError(ValueError):
    """Raised when a submitted URL fails validation. Safe to show to users."""


# --------------------------------------------------------------------------
# Validation / normalisation
# --------------------------------------------------------------------------

def normalize_url(raw: str) -> str:
    """
    Validate untrusted input and return a clean URL string.

    - Strips surrounding whitespace.
    - Rejects empty, over-long, or whitespace/control-character-containing input.
    - Rejects non-http(s) schemes (javascript:, data:, file:, ftp: ...).
    - If no scheme is given, 'http://' is assumed (we cannot know the real one).
    """
    if not isinstance(raw, str):
        raise InvalidURLError("URL must be text.")

    url = raw.strip()
    if not url:
        raise InvalidURLError("URL is empty.")
    if len(url) > MAX_URL_LENGTH:
        raise InvalidURLError(f"URL is longer than {MAX_URL_LENGTH} characters.")
    if _CONTROL_OR_SPACE_RE.search(url):
        raise InvalidURLError("URL contains spaces or control characters.")
    if _DANGEROUS_SCHEME_RE.match(url):
        raise InvalidURLError("Only http and https URLs are supported.")

    if url.startswith("//"):
        url = "http:" + url
    elif not _HAS_SCHEME_RE.match(url):
        url = "http://" + url

    try:
        parts = urlsplit(url)
        _ = parts.port  # raises ValueError if the port is invalid
    except ValueError:
        raise InvalidURLError("URL is malformed.") from None

    if parts.scheme.lower() not in ("http", "https"):
        raise InvalidURLError("Only http and https URLs are supported.")
    if not parts.hostname:
        raise InvalidURLError("URL has no hostname.")
    if len(parts.hostname) > MAX_HOST_LENGTH:
        raise InvalidURLError("Hostname is too long.")

    return url


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _entropy(text: str) -> float:
    """Shannon entropy in bits per character (random-looking strings score high)."""
    if not text:
        return 0.0
    counts = Counter(text)
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def _digit_ratio(text: str) -> float:
    return sum(ch.isdigit() for ch in text) / len(text) if text else 0.0


def _is_ip_host(host: str) -> bool:
    """True for IPv4/IPv6, and for integer/hex disguised IPs like 3232235777 or 0xC0A80101."""
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    return bool(re.fullmatch(r"\d{8,10}", host) or re.fullmatch(r"0x[0-9a-f]+", host))


# --------------------------------------------------------------------------
# Feature groups
# --------------------------------------------------------------------------

def _url_features(url: str) -> dict:
    return {
        "url_length": len(url),
        "url_num_dots": url.count("."),
        "url_num_hyphens": url.count("-"),
        "url_num_underscores": url.count("_"),
        "url_num_at": url.count("@"),
        "url_num_percent": url.count("%"),
        "url_num_digits": sum(ch.isdigit() for ch in url),
        "url_digit_ratio": _digit_ratio(url),
        "url_special_chars": sum(not ch.isalnum() for ch in url),
        "url_entropy": _entropy(url),
    }


def _host_features(host: str, ext, is_ip: bool, port) -> dict:
    subdomain = "" if is_ip else ext.subdomain.lower()
    sub_labels = [s for s in subdomain.split(".") if s and s != "www"]
    suffix = "" if is_ip else ext.suffix.lower()
    domain_label = host if is_ip else ext.domain.lower()
    registered = "" if is_ip else ext.registered_domain.lower()

    return {
        "host_length": len(host),
        "host_num_dots": host.count("."),
        "host_num_hyphens": host.count("-"),
        "host_num_digits": sum(ch.isdigit() for ch in host),
        "host_digit_ratio": _digit_ratio(host),
        "host_entropy": _entropy(host),
        "has_ip_host": int(is_ip),
        "num_subdomains": len(sub_labels),
        "subdomain_length": len(subdomain),
        "domain_length": len(domain_label),
        "tld_length": len(suffix),
        "suspicious_tld": int(suffix.split(".")[-1] in SUSPICIOUS_TLDS) if suffix else 0,
        "has_punycode": int("xn--" in host),
        "has_non_ascii_host": int(not host.isascii()),
        "has_custom_port": int(port not in (None, 80, 443)),
        "is_shortener": int(registered in URL_SHORTENERS),
    }


def _path_features(path: str, query: str, fragment: str) -> dict:
    decoded = unquote(path + "?" + query).lower()
    return {
        "path_length": len(path),
        "path_depth": len([p for p in path.split("/") if p]),
        "query_length": len(query),
        "num_query_params": len(parse_qsl(query, keep_blank_values=True)),
        "fragment_length": len(fragment),
        "has_double_slash_in_path": int("//" in path),
        "has_embedded_url": int(bool(re.search(r"https?://", decoded))),
    }


def _semantic_features(url: str, scheme: str, host: str, ext, is_ip: bool,
                       path: str, query: str) -> dict:
    decoded_url = unquote(url).lower()
    reg_label = "" if is_ip else ext.domain.lower()
    outside_domain = ("" if is_ip else ext.subdomain.lower()) + "/" + unquote(path + "?" + query).lower()

    return {
        "uses_https": int(scheme == "https"),
        "suspicious_keyword_count": sum(kw in decoded_url for kw in SUSPICIOUS_KEYWORDS),
        "host_keyword_count": sum(kw in host for kw in SUSPICIOUS_KEYWORDS),
        # A brand name appears in the subdomain/path but is NOT the real registered domain,
        # e.g. paypal.secure-check.example.top  (classic impersonation pattern).
        "brand_in_subdomain_or_path": int(
            any(b in outside_domain and b not in reg_label for b in BRAND_NAMES)
        ),
    }


def _compute_groups(url: str) -> dict:
    """Return {group_name: {feature: value}} for an already-normalised URL."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower()
    is_ip = _is_ip_host(host)
    ext = None if is_ip else _TLD_EXTRACTOR(host)

    try:
        port = parts.port
    except ValueError:
        port = None

    return {
        "url": _url_features(url),
        "host": _host_features(host, ext, is_ip, port),
        "path": _path_features(parts.path, parts.query, parts.fragment),
        "semantic": _semantic_features(
            url, parts.scheme.lower(), host, ext, is_ip, parts.path, parts.query
        ),
    }


# --------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------

# Built once from a sample so names/order can never drift from the code above.
_SAMPLE_GROUPS = _compute_groups("http://www.example.com/a?b=1")
FEATURE_GROUPS = {g: list(f.keys()) for g, f in _SAMPLE_GROUPS.items()}
FEATURE_NAMES = [name for names in FEATURE_GROUPS.values() for name in names]


def extract_features(url: str, validate: bool = True) -> dict:
    """
    Convert a URL string into {feature_name: numeric_value}.

    validate=True (default) runs normalize_url first and may raise InvalidURLError.
    """
    clean = normalize_url(url) if validate else url
    groups = _compute_groups(clean)
    features = {}
    for group_features in groups.values():
        features.update(group_features)
    return {name: float(features[name]) for name in FEATURE_NAMES}


def features_to_vector(features: dict) -> list:
    """Order feature values exactly as FEATURE_NAMES (the order the model expects)."""
    return [float(features[name]) for name in FEATURE_NAMES]


def extract_features_df(urls):
    """
    Batch extraction for training. Returns (DataFrame, invalid_urls).
    The DataFrame has a 'url' column plus one column per feature.
    Invalid URLs are skipped and reported, never silently lost.
    """
    import pandas as pd  # imported here so the web app doesn't need pandas at import time

    rows, invalid = [], []
    for raw in urls:
        try:
            clean = normalize_url(raw)
            row = extract_features(clean, validate=False)
            row["url"] = clean
            rows.append(row)
        except InvalidURLError:
            invalid.append(raw)
    df = pd.DataFrame(rows, columns=["url"] + FEATURE_NAMES)
    return df, invalid


# Human-readable text for the explanation service (Phase 5).
FEATURE_DESCRIPTIONS = {
    "url_length": "Total URL length",
    "url_num_dots": "Number of dots in the URL",
    "url_num_hyphens": "Number of hyphens in the URL",
    "url_num_underscores": "Number of underscores in the URL",
    "url_num_at": "Contains '@' (can hide the real destination)",
    "url_num_percent": "Amount of percent-encoding (can hide characters)",
    "url_num_digits": "Number of digits in the URL",
    "url_digit_ratio": "Share of the URL made of digits",
    "url_special_chars": "Number of special characters",
    "url_entropy": "Randomness of the URL text",
    "host_length": "Length of the hostname",
    "host_num_dots": "Number of dots in the hostname",
    "host_num_hyphens": "Number of hyphens in the hostname",
    "host_num_digits": "Number of digits in the hostname",
    "host_digit_ratio": "Share of the hostname made of digits",
    "host_entropy": "Randomness of the hostname",
    "has_ip_host": "Uses a raw IP address instead of a domain name",
    "num_subdomains": "Number of subdomain levels",
    "subdomain_length": "Length of the subdomain part",
    "domain_length": "Length of the main domain name",
    "tld_length": "Length of the domain ending (TLD)",
    "suspicious_tld": "Domain ending is commonly abused",
    "has_punycode": "Uses punycode (possible look-alike characters)",
    "has_non_ascii_host": "Hostname contains non-ASCII characters",
    "has_custom_port": "Uses an unusual port number",
    "is_shortener": "Is a known URL-shortening service",
    "path_length": "Length of the path",
    "path_depth": "Number of folders in the path",
    "query_length": "Length of the query string",
    "num_query_params": "Number of query parameters",
    "fragment_length": "Length of the fragment (#...) part",
    "has_double_slash_in_path": "Contains '//' inside the path",
    "has_embedded_url": "Contains another URL inside the path or query",
    "uses_https": "Uses HTTPS (HTTPS alone does not mean a site is safe)",
    "suspicious_keyword_count": "Number of words like login/verify/secure",
    "host_keyword_count": "Suspicious words inside the hostname",
    "brand_in_subdomain_or_path": "Brand name appears outside the real domain",
}


if __name__ == "__main__":
    # Quick demo:  python -m ml.features.extractor
    # These strings are only ANALYSED as text. Nothing is ever visited.
    samples = [
        "https://www.python.org/downloads/",
        "http://paypal.secure-check.example.top/webscr?cmd=login&verify=1",
        "http://192.168.10.5/login.php",
    ]
    for s in samples:
        f = extract_features(s)
        print(s)
        for key in ("url_length", "has_ip_host", "suspicious_keyword_count",
                    "brand_in_subdomain_or_path", "uses_https", "url_entropy"):
            print(f"   {key:28s} {f[key]:.3f}")
        print()
    print("Total features:", len(FEATURE_NAMES))