import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


from url_analyzer.feature_extractor_v2 import extract_url_features_v2

test_urls = [
    "javascript:alert(1)",
    "example.com:443/login",
    "https://example.com:0",
    "https://-example.com",
    "https://example..com",
    "https://example.com/path with space",
    "https://例え.テスト",
    "https://sub.login.example.co.uk",
]

print("ADDITIONAL V2 VALIDATION")
print("=" * 50)

for url in test_urls:
    print("\nINPUT:", url)

    try:
        result = extract_url_features_v2(url)
        print("RESULT: ACCEPTED")
        print("Domain length:", result["DomainLength"])
        print("Subdomains:", result["NoOfSubDomain"])
        print("TLD length:", result["TLDLength"])

    except ValueError as error:
        print("RESULT: REJECTED")
        print("Reason:", error)
