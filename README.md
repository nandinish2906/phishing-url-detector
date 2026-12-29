# PhishGuard - Explainable Phishing URL Analysis

PhishGuard is a web-based cybersecurity project designed to analyse submitted URLs and identify potentially suspicious structural characteristics.

The project combines explainable, rule-based URL indicator analysis with a separately developed machine-learning prediction service. Its goal is to make URL analysis more understandable by showing which structural characteristics contributed to a warning.

> **Important:** The current web scanner uses structural indicator analysis. The separate machine-learning service is not currently integrated into the homepage scanning workflow. PhishGuard is an educational analysis tool, not a guarantee that a URL is safe or malicious.

## Features

- **URL feature extraction:** Extracts structural characteristics from submitted URLs using the V2 feature extractor.

- **Explainable indicator analysis:** Identifies configured structural warning indicators and explains the findings.

- **Indicator scoring:** Assigns a structural warning score out of 50.

- **Scan history:** Stores scan results and displays previous scans.

- **Dashboard analytics:** Displays scan statistics and indicator categories.

- **Machine-learning experiments:** Includes Logistic Regression, Decision Tree and Random Forest training experiments.

- **V2 machine-learning model:** Includes a separately developed Random Forest model bundle and prediction service.

- **Automated testing:** Includes tests for feature extraction, indicator analysis, and the ML service.

## How It Works

### Current web application workflow

1. A user submits a URL through the scanner interface.

2. The application validates and extracts URL features.

3. The V2 feature extractor generates structural characteristics.

4. The indicator engine evaluates the extracted features.

5. The application calculates a structural warning score and category.

6. The scan result is saved in the database.

7. The dashboard displays the analysis and scan statistics.

The scanner analyses the submitted URL's structure. It does not visit the submitted website or verify its actual content.

### Structural indicator analysis

The indicator engine evaluates configured characteristics, including:

- IP-address-based hostnames.

- Unusually long URLs.

- Multiple subdomains.

- Complex query-string patterns.

The maximum configured indicator score is 50.

The resulting score represents configured structural warnings, not a calibrated phishing probability.

A URL with no configured warning indicators is not necessarily safe.

### Separate machine-learning workflow

The project also contains a Random Forest machine-learning model and a Django ML prediction service.

The service:

- Loads the V2 model bundle.

- Extracts the 18 V2 model features.

- Generates class probabilities.

- Applies the selected classification threshold.

- Returns a prediction and model score.

**This service is separate from the current homepage indicator-analysis workflow.**


For a detailed explanation of the application architecture, components, data flow, validation, and testing limitations, see [Architecture Documentation](docs/architecture.md).

## Technology Stack

| Area | Technologies |
|---|---|
| Backend | Python, Django |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn |
| Model serialization | Joblib |
| URL analysis | Python, tldextract |
| Testing | Django Test Framework, unittest |

## Project Structure

```text
PhishGuard/
|
|-- docs/
|   `-- architecture.md
|
|-- models/
|   `-- phishing_model_bundle_v2.joblib
|
|-- url_analyzer/
|   |-- feature_extractor.py
|   |-- feature_extractor_v2.py
|   `-- indicator_engine.py
|
|-- webapp/
|   |-- config/
|   |   |-- settings.py
|   |   |-- urls.py
|   |   |-- asgi.py
|   |   `-- wsgi.py
|   |
|   |-- scanner/
|   |   |-- migrations/
|   |   |-- templates/
|   |   |   `-- scanner/
|   |   |       |-- home.html
|   |   |       `-- history.html
|   |   |-- ml_service.py
|   |   |-- models.py
|   |   |-- views.py
|   |   |-- urls.py
|   |   `-- tests.py
|   |
|   `-- manage.py
|
|-- tests/
|   |-- test_feature_extractor_v2.py
|   |-- test_feature_extractor_v2_unit.py
|   |-- test_indicator_engine.py
|   `-- test_ml_service.py
|
|-- train_models.py
|-- final_threshold_validation_v2.py
|-- evaluate_external_model_v2.py
|-- requirements.txt
|-- .env.example
`-- README.md
```

The repository also contains supporting scripts for dataset preparation, feature validation, model comparison, threshold experiments, and error analysis. Dataset files and generated experiment outputs are not included in the tracked repository.

## Installation and Setup

### Prerequisites

- Python 3.13.12 (the version used in the verified development environment).

- pip.

- Git.

### 1. Clone the repository

```bash
git clone https://github.com/nandinish2906/phishing-url-detector
cd phishing-url-detector
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file from the example:

```powershell
Copy-Item .env.example .env
```

Generate a new Django secret key:

```powershell
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

Place the generated value in `.env`:

```dotenv
SECRET_KEY=your-generated-secret-key
DEBUG=True
ALLOWED_HOSTS=127.0.0.1,localhost
```

Never commit the real `.env` file or share its secret key.

### 5. Apply database migrations

```powershell
python .\webapp\manage.py migrate
```

The application uses SQLite by default. Running migrations creates the local database file automatically. Existing scan history is specific to each local database and is not included in a fresh clone.

### 6. Run the development server

```powershell
python .\webapp\manage.py runserver
```

Open the local application at:

http://127.0.0.1:8000/

## Running Tests

### Django application tests

```powershell
python .\webapp\manage.py test scanner -v 2
```

### Python unit tests

```powershell
python -m unittest discover -s tests -v
```

In the latest verified local test run, 25 Django application tests and 68 Python unit tests passed, for a total of 93 passing tests.

## Machine-Learning Development

The repository contains two distinct stages of model development.

**Original training pipeline - `train_models.py`**

- Loads the processed original training dataset.

- Trains Logistic Regression, Decision Tree and Random Forest.

- Uses a stratified 80:20 train-test split.

- Evaluates classification metrics.

- Saves trained model artifacts and a comparison report.

**V2 training and threshold validation - `final_threshold_validation_v2.py`**

- Uses the V2 processed feature dataset.

- Uses domain-grouped training, validation and test splits.

- Trains a Random Forest classifier.

- Selects a classification threshold using validation data.

- Evaluates the selected model on a separate test split.

- Saves the V2 model bundle.

The V2 model bundle contains the trained model, threshold, feature names and label mapping.

### Model evaluation limitations

External evaluation revealed substantial performance differences between the internal test results and the external dataset.

On the external evaluation dataset, the V2 model achieved:

| Metric | Result |
|---|---:|
| Accuracy | 13.53% |
| Phishing precision | 7.38% |
| Phishing recall | 98.45% |
| Phishing F1-score | 13.73% |
| ROC-AUC | 0.5712 |

These results indicate significant dataset-shift and false-positive problems. The model should not be considered reliable for real-world phishing classification without further investigation and validation.

The internal evaluation results should not be interpreted as evidence of real-world performance.

## Data and Reproducibility

### Dataset Attribution

The V2 machine-learning training dataset is derived from the PhiUSIIL Phishing URL (Website) dataset.

- **Authors:** Arvind Prasad and Shalini Chandra.
- **Source:** [UCI Machine Learning Repository - PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset).
- **Licence:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).

**Dataset citation:**

Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website) [Dataset].* UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545.

PhishGuard uses a processed version of this dataset for V2 feature extraction and model development. The original and processed dataset files are not included in this repository.

### External Evaluation Dataset Attribution

The external evaluation dataset is derived from URL-Phish: A Feature-Engineered Dataset for Phishing Detection (Version 2).

- **Authors:** Linh Dam Minh and Hung Tran Cong.
- **Source:** [Mendeley Data - URL-Phish, Version 2](https://data.mendeley.com/datasets/65z9twcx3r/2).
- **Publication date:** 9 March 2026.
- **Licence:** Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)).
- **DOI:** https://doi.org/10.17632/65z9twcx3r.2.

**Dataset citation:**

Dam Minh, L. & Tran Cong, H. (2026). *URL-Phish: A Feature-Engineered Dataset for Phishing Detection (Version 2).* Mendeley Data. https://doi.org/10.17632/65z9twcx3r.2.

PhishGuard uses Dataset.csv from this dataset for external model evaluation. The preparation script removes duplicate URLs and excludes records whose registered domains overlap with the PhiUSIIL training dataset before extracting V2 features. The original external dataset is not included in this repository.

The repository does not include the original training datasets, external evaluation datasets, or generated prediction reports.

Consequently:

- A fresh clone cannot reproduce the original model-training and evaluation workflows without obtaining the required datasets separately.

- Dataset redistribution rights and licences must be verified before sharing datasets.

- The exact historical feature-generation process for the processed training data cannot be independently established from the available repository history.

- Model evaluation results depend on the datasets and evaluation procedures used.

## Security and Responsible Use

- The application analyses URL structure and does not visit submitted websites.

- Structural indicators are warnings, not proof of malicious activity.

- A low indicator score does not establish that a URL is legitimate.

- Do not submit URLs containing private credentials, session tokens, or other sensitive information.

- Keep `.env` and all real secrets out of version control.

- Treat serialized Joblib model files as trusted artifacts only; loading untrusted serialized files can execute malicious code.

- `DEBUG=True` is intended for local development, not production deployment.

- The included machine-learning model has documented external evaluation limitations.

## Current Project Status

PhishGuard currently includes:

- A Django-based URL scanner.

- V2 structural feature extraction.

- Explainable structural indicator scoring.

- Scan history and dashboard analytics.

- Original and V2 machine-learning development pipelines.

- A separate V2 ML prediction service.

- Automated application and unit tests.

Further work includes investigating machine-learning model reliability, completing final security and integration reviews, and validating the public release.

## Disclaimer

PhishGuard is an educational cybersecurity project intended for research, learning, and demonstration purposes. It does not guarantee the detection of all phishing URLs and should not be used as the sole basis for security decisions.

## Application Screenshots

The following screenshots demonstrate the PhishGuard application workflow, from URL submission to analysis results and dashboard monitoring.

### 1. Homepage
![PhishGuard Homepage](docs/screenshots/01-homepage.png)

### 2. URL Submission
![URL Submission](docs/screenshots/02-url-submission.png)

### 3. URL Analysis Result
![URL Analysis Result](docs/screenshots/03-analysis-result.png)

### 4. Analytics Dashboard
![Analytics Dashboard](docs/screenshots/04-analytics-dashboard.png)

### 5. Scan History
![Scan History](docs/screenshots/05-scan-history.png)
