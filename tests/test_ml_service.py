

import sys
from pathlib import Path

# Add the main project folder to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from webapp.scanner.ml_service import predict_url

test_urls = [
    "https://user:pass@example.com",
    "https://example.com:99999",
    "javascript:alert(1)"
]

for url in test_urls:
    try:
        result = predict_url(url)
        print("UNEXPECTED ACCEPT:", url, result)

    except ValueError as error:
        print("CORRECTLY REJECTED:", str(error))
