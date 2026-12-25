
from url_analyzer.feature_extractor import extract_url_features

test_cases = [
    ("Normal HTTPS", "https://www.google.com"),
    ("Normal HTTP", "http://example.com"),
    ("No scheme", "example.com"),
    ("FTP scheme", "ftp://example.com"),
    ("JavaScript scheme", "javascript://example.com"),
    ("IP address", "https://192.168.1.1/login"),
    ("IPv6 address", "https://[2001:db8::1]/login"),
    ("Invalid port", "https://example.com:99999"),
    ("Invalid IPv6", "https://[2001:db8::zz]/"),
    ("Credentials in URL", "https://user:password@example.com"),
    ("Unicode domain", "https://пример.рф"),
    ("Trailing dot", "https://example.com."),
    ("Percent encoding", "https://example.com/%2F%3F"),
    ("Invalid percent encoding", "https://example.com/%ZZ"),
    ("Empty input", ""),
    ("Whitespace input", "   "),
    ("Missing domain", "https:///login"),
]

print("\nFEATURE EXTRACTOR BASELINE AUDIT")
print("=" * 65)

for name, url in test_cases:
    print(f"\nTEST: {name}")
    print("INPUT:", repr(url))

    try:
        result = extract_url_features(url)

        print("RESULT: ACCEPTED")
        print("Domain length:", result["DomainLength"])
        print("Subdomains:", result["NoOfSubDomain"])
        print("HTTPS indicator:", result["IsHTTPS"])
        print("Obfuscation indicator:", result["HasObfuscation"])

    except Exception as error:
        print("RESULT: REJECTED")
        print("ERROR:", type(error).__name__, str(error))

print("\nAUDIT COMPLETED")
