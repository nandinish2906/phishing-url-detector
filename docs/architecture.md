

# PhishGuard — System Architecture



## 1. Project Overview



PhishGuard is a web-based phishing URL analysis project built using Python and Django.



The application accepts a URL submitted by a user and performs static structural analysis. It extracts URL features, evaluates configured warning indicators, and displays an explainable analysis result.



The project also contains a separate machine-learning pipeline that prepares datasets, trains a Random Forest classifier, evaluates its performance, and saves a model bundle for URL prediction.



**Important architectural distinction:** The current Django homepage uses the static indicator engine. The separate machine-learning prediction service exists in the repository but is not currently integrated into the homepage scanning workflow.



### 1.1 Main Objectives



- Analyze submitted URLs without visiting or connecting to the destination website.

- Extract structural URL features.

- Identify configured structural warning indicators.

- Store scan results for historical reference.

- Display scan history and indicator-based analytics.

- Experiment with machine-learning-based phishing classification separately.



### 1.2 Technology Stack



| Component | Technology |
|---|---|
| Programming language | Python |
| Web framework | Django |
| Database | SQLite (configured database) |
| URL parsing | Python URL parsing and validation |
| Domain extraction | tldextract |
| Machine learning | scikit-learn |
| Model serialization | joblib |
| Data processing | pandas |
| Frontend | HTML, CSS, JavaScript |
| Charts | Chart.js |
| Automated testing | Django TestCase and unittest |



## 2. High-Level System Architecture



PhishGuard contains three main logical layers:



1\. **Web application layer:** Handles user requests, scan results, history, and analytics.

2\. **URL analysis layer:** Extracts URL features and calculates explainable structural warning scores.

3\. **Machine-learning research layer:** Prepares datasets, trains models, evaluates performance, and provides a separate prediction service.



These layers have distinct responsibilities. The research and ML components are not automatically executed during a normal homepage scan.



### 2.1 Main Components



| Component | Responsibility |
|---|---|
| Django views | Handle incoming requests and coordinate the scanner workflow |
| URL feature extractor V2 | Validate URLs and extract 18 structural features |
| Indicator engine | Calculate structural warning scores and explanations |
| URLScan model | Store submitted URLs, analysis results, and timestamps |
| Dashboard template | Display scanner results and analytics |
| History template | Display previously stored scans |
| ML service | Load the V2 model and perform separate ML predictions |
| Model bundle | Store the trained model, threshold, feature names, and label mapping |
| Training scripts | Prepare data, train models, and evaluate performance |
| Test suites | Verify URL validation, indicator analysis, and Django workflows |





## 3. Current Web Application Workflow



The current homepage scanner follows a static-analysis workflow.



### 3.1 Request Processing



1\. The user opens the PhishGuard homepage.

2\. The user submits a URL through the scanner form.

3\. Django receives the POST request in `scanner.views.home()`.

4\. The submitted URL is retrieved and stripped of surrounding whitespace.

5\. Empty input is rejected with an appropriate error message.

6\. The V2 feature extractor validates the URL and extracts its structural features.

7\. The indicator engine evaluates the extracted features.

8\. Django stores the submitted URL, extracted features, indicator score, category, and triggered indicators in the database.

9\. The result is passed to the homepage template.

10\. The user sees the analysis result and updated dashboard analytics.

The homepage dashboard presents the analytics through four summary cards, a doughnut chart showing indicator category distribution, and a bar chart showing the indicator scan overview. A recent scan activity table displays up to the five latest scan records. Historical ML records are identified separately from current indicator-based results.



### 3.2 Scanner Workflow Diagram



```mermaid

flowchart TD

    A["User opens PhishGuard"] --> B["Submits URL"]

    B --> C["Django home view"]

    C --> D{"Input empty?"}

    D -->|Yes| E["Display input error"]

    D -->|No| F["V2 URL Feature Extractor"]

    F --> G{"URL valid?"}

    G -->|No| H["Display validation error"]

    G -->|Yes| I["Extract 18 URL features"]

    I --> J["Static Indicator Engine"]

    J --> K["Calculate score and indicators"]

    K --> L["Save scan in URLScan database"]

    L --> M["Render analysis result"]

    M --> N["Update dashboard analytics"]

```



### 3.3 Important Security Property



The current scanner performs static URL analysis.



It does not open the submitted URL, visit the destination website, download its page, or execute its content.



The analysis is based on the URL string and its extracted structural characteristics.



This reduces exposure to malicious destination content during the scanning process. However, structural analysis alone cannot establish whether a website is safe.



## 4. URL Feature Extraction



The current scanner uses:



`url_analyzer/feature_extractor_v2.py`



The function responsible for extraction is:



`extract_url_features_v2(url)`



### 4.1 Validation Responsibilities



The V2 extractor performs the following checks:



- Requires a string input.

- Rejects empty URLs.

- Enforces a maximum URL length of 2048 characters.

- Supports HTTP and HTTPS schemes.

- Allows a bare domain to be interpreted using HTTPS.

- Rejects unsupported URL schemes.

- Rejects whitespace and backslashes.

- Validates percent encoding.

- Rejects embedded usernames and passwords.

- Validates port numbers.

- Normalizes internationalized domain names.

- Validates hostname labels and hostname length.

- Uses Public Suffix List-based domain extraction.



### 4.2 Extracted Features



The extractor produces 18 features in a stable order.



| No. | Feature |
|---:|---|
| 1 | URLLength |
| 2 | DomainLength |
| 3 | IsDomainIP |
| 4 | TLDLength |
| 5 | NoOfSubDomain |
| 6 | HasObfuscation |
| 7 | NoOfObfuscatedChar |
| 8 | ObfuscationRatio |
| 9 | NoOfLettersInURL |
| 10 | LetterRatioInURL |
| 11 | NoOfDegitsInURL |
| 12 | DegitRatioInURL |
| 13 | NoOfEqualsInURL |
| 14 | NoOfQMarkInURL |
| 15 | NoOfAmpersandInURL |
| 16 | NoOfOtherSpecialCharsInURL |
| 17 | SpacialCharRatioInURL |
| 18 | IsHTTPS |



The feature names above preserve the actual identifiers used in the project.



### 4.3 Feature Consistency



The V2 feature extractor is shared by the current indicator-based scanner and the separate V2 ML prediction service.



The machine-learning model expects the same feature definitions and ordering used during its training process.

### 4.4 Feature Calculation and Domain Parsing

The extractor uses the bundled Public Suffix List through `tldextract`. Automatic suffix-list downloads are disabled during URL analysis, avoiding a network dependency during feature extraction.

Domain-related features are calculated using the normalized hostname. Internationalized domain names are converted to ASCII using IDNA before hostname validation and domain-length calculation.

Character-based features, including URL length, letter and digit counts, special-character counts, and their ratios, are calculated from the original submitted URL after surrounding whitespace has been removed.

For IP-address hostnames, the extractor identifies the address directly and sets the subdomain count and TLD length to zero. For domain hostnames, the Public Suffix List is used to identify the registered domain, public suffix, and subdomain count. The `TLDLength` feature represents the complete public suffix length.



The older `feature_extractor.py` implementation is retained separately and should not be confused with the V2 extractor.





## 5. Static Indicator Engine



The current scanner uses:



`url_analyzer/indicator_engine.py`



The main function is:



`analyze_url_indicators(features)`



It evaluates selected URL features and generates an explainable structural warning score.



### 5.1 Scoring Rules



The current indicator engine has a maximum possible score of 50.



| Structural condition | Points |
|---|---:|
| Hostname is an IP address | 20 |
| URL length greater than 200 characters | 15 |
| URL length greater than 100 characters and up to 200 | 10 |
| Three or more subdomains | 10 |
| At least one question mark and five or more equals signs | 5 |



The URL-length conditions are mutually exclusive.



Percent encoding is recorded as a feature but is not independently assigned points by the current scoring engine.



### 5.2 Score Categories



| Score | Category |
|---:|---|
| 0 | No configured structural warning indicators found |
| 1–19 | Limited structural warning indicators found |
| 20–39 | Several structural warning indicators found |
| 40–50 | Multiple structural warning indicators found |



### 5.3 Indicator Output



The indicator engine returns:



- Structural warning score.

- Maximum possible score.

- Score category.

- Triggered indicator details.

- Indicator explanations and severity information.

- A disclaimer explaining the limitations of heuristic analysis.



### 5.4 Interpretation and Limitations



The structural warning score is not a phishing probability.



A score of zero does not guarantee that a URL is legitimate. Similarly, a high score does not independently prove that a URL is malicious.



The engine evaluates configured structural characteristics rather than website reputation, page content, or real-time threat intelligence.

### 5.5 Input Validation

Before evaluating scoring rules, the indicator engine validates its input.

The engine requires the following seven features:

- `URLLength`
- `IsDomainIP`
- `NoOfSubDomain`
- `HasObfuscation`
- `NoOfObfuscatedChar`
- `NoOfQMarkInURL`
- `NoOfEqualsInURL`

Input validation includes:

- The input must be a dictionary.
- All required features must be present.
- Boolean values are rejected, even though Python treats booleans as integers.
- Required feature values must be convertible to numeric values.
- Non-finite values, including NaN and infinity, are rejected.
- Negative values are rejected.
- All seven required features must contain whole-number values.
- `IsDomainIP` and `HasObfuscation` must each be either 0 or 1.

Invalid input raises a `ValueError` with an explanatory message. Optional features not used by the scoring rules are not required by the indicator engine.

## 6. Database Architecture



The Django application uses the `URLScan` model defined in:



`webapp/scanner/models.py`



The model stores submitted URLs, historical ML prediction fields, current indicator-analysis results, and scan timestamps.



### 6.1 URLScan Model Fields



| Field | Purpose |
|---|---|
| submitted_url | Stores the submitted URL |
| prediction | Historical ML prediction label |
| risk_score | Historical ML risk percentage |
| threshold | Historical ML classification threshold |
| indicator_score | Current structural warning score |
| indicator_max_score | Maximum possible indicator score |
| indicator_category | Structural warning category |
| indicators | JSON list of triggered indicators |
| features | JSON object containing extracted URL features |
| scanned_at | Automatically records scan creation time |



The historical ML fields are nullable or optional so older ML records can coexist with newer indicator-based records.



### 6.2 Database Relationships



Each scan is stored as an individual `URLScan` record.



The model does not define a user-to-scan foreign-key relationship.



The records are ordered by scan time, newest first.



### 6.3 Analytics Processing



The dashboard calculates:



- Total scan events.

- Indicator-based scan count.

- Scans in each indicator category.

- Average indicator score.

- Recent scan activity.



Current indicator analytics include records with `indicator_max_score = 50`.



Historical ML records and records from the older `/75` indicator-scoring version are excluded from the current `/50` indicator statistics.



However, these historical records remain stored and can still appear in scan history.



### 6.4 Scan History



The history page is implemented through:



`scanner.views.scan_history()`



It retrieves the latest 50 scan records and displays them in descending timestamp order.



The history template distinguishes historical ML records from current indicator-based records.



## 7. Django Application Structure



The Django application is located inside `webapp/`.



### 7.1 Important Files



| File | Responsibility |
|---|---|
| `webapp/manage.py` | Django management entry point |
| `webapp/config/settings.py` | Application settings |
| `webapp/config/urls.py` | Main URL routing |
| `webapp/config/wsgi.py` | WSGI application entry point |
| `webapp/config/asgi.py` | ASGI application entry point |
| `webapp/scanner/views.py` | Scanner, analytics, and history views |
| `webapp/scanner/urls.py` | Scanner URL routing |
| `webapp/scanner/models.py` | Database model |
| `webapp/scanner/ml_service.py` | Separate ML prediction service |
| `webapp/scanner/tests.py` | Django application tests |
| `webapp/scanner/templates/scanner/home.html` | Scanner dashboard |
| `webapp/scanner/templates/scanner/history.html` | Scan history page |



The main routes are:



| Route | Function |
|---|---|
| `/` | Scanner homepage and dashboard |
| `/history/` | Scan history |
| `/admin/` | Django administration site |



The configured database is SQLite, located at `webapp/db.sqlite3` in the local project setup.





## 8. Machine-Learning Architecture



PhishGuard contains a separate machine-learning pipeline for phishing URL classification.



The ML pipeline uses the V2 URL feature extractor and a trained Random Forest classifier.



**Important:** The ML prediction service is implemented but is not currently called by the Django homepage scanner. The homepage uses the static indicator engine instead.



### 8.1 ML Prediction Service



The service is implemented in:



`webapp/scanner/ml_service.py`



The main prediction function is:



`predict_url(url)`



### 8.2 Prediction Workflow



1\. The ML service loads the saved V2 model bundle when the module is imported.

2\. The submitted URL is passed to the V2 feature extractor.

3\. The extractor produces the 18 structural features.

4\. The features are arranged in the exact order stored in the model bundle.

5\. The Random Forest model calculates class probabilities.

6\. The service retrieves the probability associated with class `0`, representing Phishing.

7\. The probability is compared with the stored classification threshold.

8\. The service returns the prediction, risk percentage, threshold, and extracted features.



### 8.3 ML Prediction Diagram



```mermaid

flowchart TD

    A["URL Input"] --> B["ML Prediction Service"]

    B --> C["V2 Feature Extractor"]

    C --> D["Extract 18 Features"]

    D --> E["Arrange Features in Model Order"]

    E --> F["Random Forest Model"]

    F --> G["Calculate Class Probabilities"]

    G --> H["Retrieve Phishing Probability"]

    H --> I{"Probability >= Threshold?"}

    I -->|Yes| J["Phishing"]

    I -->|No| K["Legitimate"]

    J --> L["Return Prediction and Risk Score"]

    K --> L

```



### 8.4 Model Bundle



The saved model file is:



`models/phishing_model_bundle_v2.joblib`



The bundle contains:



| Key | Description |
|---|---|
| model | Trained Random Forest classifier |
| threshold | Selected phishing probability threshold |
| feature_names | Ordered list of model input features |
| label_mapping | Mapping of numeric classes to prediction labels |



The label mapping is:



- `0` = Phishing

- `1` = Legitimate



The model uses 18 V2 features.



The bundle is loaded through `joblib.load()` when `ml_service.py` is imported.



### 8.5 ML Prediction Output



The `predict_url()` function returns a dictionary containing:



- `prediction`: Phishing or Legitimate.

- `risk_score`: Phishing probability expressed as a percentage.

- `threshold`: Classification threshold used.

- `features`: Extracted URL features.



The returned risk score is a model probability expressed as a percentage. It should not be interpreted as a guaranteed real-world probability of malicious activity.



## 9. Dataset Preparation and Model Training



The research and model-development scripts are maintained separately from the Django request-handling workflow.



### 9.1 Dataset Preparation



The V2 dataset preparation script is:



`prepare_training_data_v2.py`



It uses:



`datasets/PhiUSIIL_Phishing_URL_Dataset.csv`



The script performs the following operations:



1\. Loads the source dataset.

2\. Checks the required URL and label columns.

3\. Validates the binary label values.

4\. Removes duplicate URLs.

5\. Extracts V2 URL features for each record.

6\. Records URLs that fail feature extraction separately.

7\. Validates the processed feature dataset.

8\. Saves the processed dataset and failed-record report.



The main generated files are:



- `datasets/processed_training_data_v2.csv`

- `datasets/failed_url_records_v2.csv`



### 9.2 Domain-Based Training and Validation



The V2 final model-generation script is:



`final_threshold_validation_v2.py`



It performs domain-based data separation using `StratifiedGroupKFold`.



The registered domain is used as the grouping variable.



The process creates three separate partitions:



- Training data.

- Validation data.

- Final test data.



The script checks for overlap between the registered domains in these partitions. If any overlap is detected, the evaluation stops.



This approach is intended to reduce the risk of the same registered domains appearing across training, validation, and test partitions.



### 9.3 Model Training



The V2 model uses:



`RandomForestClassifier`



Configuration:



- Number of estimators: 100.

- Random state: 42.

- Parallel processing: enabled using `n_jobs=-1`.



The classifier is trained using the training partition.



### 9.4 Threshold Selection



The model calculates phishing probabilities on the validation partition.



The script evaluates these thresholds:



- 0.20

- 0.30

- 0.40

- 0.50

- 0.60

- 0.70



It selects the threshold with the highest phishing F1-score. If multiple thresholds have the same F1-score, the one with higher phishing recall is preferred.



The final test partition is not used for threshold selection.



### 9.5 Final Model Evaluation



After selecting the threshold, the script evaluates the model on the untouched test partition.



The evaluation includes:



- Accuracy.

- Phishing precision.

- Phishing recall.

- Phishing F1-score.

- Confusion matrix.

- False negatives.

- False positives.



The evaluation outputs are saved separately from the model bundle.



### 9.6 Training Pipeline Diagram



```mermaid

flowchart TD

    A["Source PhiUSIIL Dataset"] --> B["V2 Dataset Preparation"]

    B --> C["URL Feature Extraction"]

    C --> D["Processed V2 Dataset"]

    D --> E["Registered Domain Grouping"]

    E --> F["Training Partition"]

    E --> G["Validation Partition"]

    E --> H["Untouched Test Partition"]

    F --> I["Train Random Forest"]

    I --> J["Validation Predictions"]

    G --> J

    J --> K["Select Classification Threshold"]

    K --> L["Evaluate on Test Partition"]

    H --> L

    L --> M["Save Evaluation Results"]

    K --> N["Save V2 Model Bundle"]

    I --> N

```



The diagram represents the logical workflow. The training script constructs the domain-separated partitions before fitting and evaluation.





## 10. Security Architecture and Trust Boundaries



PhishGuard applies several security controls to protect the web application and handle submitted URLs safely.



### 10.1 URL input validation



The V2 feature extractor validates submitted URLs before analysis.



Important checks include:



- Only HTTP and HTTPS URLs are accepted.

- Bare domains are normalized using HTTPS.

- Empty inputs and inputs exceeding the maximum length are rejected.

- Whitespace, control characters, and backslashes are rejected.

- Invalid percent encoding is rejected.

- Embedded username and password credentials are rejected.

- Invalid ports and malformed hostnames are rejected.

- Internationalized domain names are normalized before hostname validation.



These checks reduce malformed input and ensure that feature extraction receives a validated URL.



### 10.2 No outbound URL requests



The current scanning workflow performs static analysis of the submitted URL string.



PhishGuard does not:

- Open the submitted website.

- Send HTTP or HTTPS requests to the submitted domain.

- Download website content.

- Execute scripts or other content from the submitted URL.



This design avoids the need for the scanner to access potentially malicious external websites during normal URL analysis.



### 10.3 Django application protections



The application uses Django's security features:



- CSRF middleware protects POST requests against cross-site request forgery.

- The scanner form includes a CSRF token.

- Django template auto-escaping helps prevent submitted content from being interpreted as executable HTML.

- Tests verify that HTML-like input is safely escaped in rendered output.

- Django's standard security middleware is enabled.



### 10.4 Configuration and secret handling



Sensitive configuration is read through environment variables.



- `SECRET_KEY` is loaded from the environment.

- `.env` is excluded from Git through `.gitignore`.

- `.env.example` provides a template without containing the actual secret.

- `DEBUG` and `ALLOWED_HOSTS` are configurable through environment variables.



The current default configuration is intended for local development. Production deployment requires explicit configuration of a secure secret key, `DEBUG=False`, appropriate allowed hosts, and other deployment security settings.



### 10.5 Data storage and trust boundaries



Scan records are stored in the Django database using the `URLScan` model.



The application stores submitted URLs, extracted features, indicator results, and optional historical machine-learning fields.



The current scanner does not require users to authenticate before submitting a URL. Scan records are therefore not associated with individual user accounts.



The machine-learning bundle is loaded locally by the separate ML service using Joblib. Model files should be treated as trusted application artifacts; untrusted Joblib or pickle files must not be loaded.



### 10.6 Security limitations



The current implementation is not a complete production security solution.



Before production deployment, additional work is required, including:

- Production-specific Django settings.

- Secure HTTPS deployment.

- Review of database access and backup procedures.

- Appropriate logging, monitoring, and operational controls.

- Formal validation of the machine-learning model bundle before loading.



The current project focuses on safe static URL analysis and application-level input handling rather than website crawling or live reputation checks.





## 11. Testing Architecture and Coverage



PhishGuard uses Django's testing framework and Python's `unittest` framework to verify application behavior, URL validation, indicator calculations, and feature extraction.



### 11.1 Test organization



| Test file | Purpose |
|---|---|
| `webapp/scanner/tests.py` | Django scanner workflow, analytics, history, and URL validation tests |
| `tests/test_feature_extractor_v2.py` | V2 feature extraction tests |
| `tests/test_feature_extractor_v2_unit.py` | Focused unit tests for V2 feature extraction |
| `tests/test_indicator_engine.py` | Indicator scoring and validation tests |
| `tests/test_ml_service.py` | Manual invalid-input smoke checks for the ML service |



### 11.2 Django application tests



The Django test suite covers:



- Empty database and analytics behavior.

- Indicator category counts.

- Exclusion of historical ML records from current indicator analytics.

- Exclusion of older records using a different maximum score.

- Valid and invalid URL submissions.

- CSRF protection.

- Handling of analyzer errors without saving incomplete scan records.

- Empty URL submissions.

- Scan history display and ordering.

- Historical scan records in the history page.

- HTML escaping of submitted content.

- Limiting history results to the latest 50 records.

- URL validation, including schemes, credentials, ports, percent encoding, whitespace, backslashes, and input length.



### 11.3 Python unit tests



The Python test suite covers the V2 feature extractor and indicator engine, including:



- Feature extraction behavior.

- URL normalization and validation.

- Feature values and expected output.

- Invalid input handling.

- Indicator scoring.

- Indicator input validation.

- Risk category assignment.



### 11.4 Verified test results



During the Day 11 verification, the following commands completed successfully:



| Test command | Result |
|---|---:|
| `python .\\webapp\\manage.py test scanner -v 2` | 25 tests passed |
| `python -m unittest discover -s tests -v` | 39 tests passed |
| **Total formal tests** | **64 tests passed** |



Additional checks also completed successfully:



- `python .\\webapp\\manage.py check`

- `python -m pip check`

- `python -m pip_audit`



These checks reported no Django system issues, broken installed dependencies, or known vulnerabilities in the audited environment at the time of verification.



### 11.5 Testing gaps



The current ML service test file contains manual invalid-input smoke checks rather than a complete formal automated test suite.



Further testing is required for:



- Successful ML predictions.

- Model bundle loading and compatibility.

- Feature ordering.

- Threshold application.

- Prediction output types and values.

- Missing or corrupted model bundles.

The indicator engine also has some validation cases that are implemented but not explicitly covered by its current automated tests:

- Rejection of non-dictionary input.
- Rejection when multiple required features are missing.
- Rejection of invalid binary values for `HasObfuscation`.

The 64-test total does not include these manual ML service smoke checks.

### 11.6 Testing approach



The project uses layered testing:



1\. Unit tests verify individual feature extraction and indicator functions.

2\. Django tests verify web application behavior and database interactions.

3\. Security-oriented tests verify rejection of malformed inputs and safe rendering.

4\. Dependency audits identify known vulnerabilities in installed packages.



Further integration and end-to-end testing is planned as part of the final project validation.





## 12. Known Limitations and Future Work



PhishGuard currently provides static URL analysis through an explainable indicator engine, supported by a separately developed machine-learning service and research pipeline.



The following limitations are documented to make the project's current capabilities and future development requirements clear.



### 12.1 Current limitations



**1. Machine-learning service is not integrated into the scanner workflow**



The Django homepage currently uses the V2 feature extractor and static indicator engine. The separate ML service is not called during normal URL scanning.



**2. Indicator scores are heuristic scores**



The indicator engine uses predefined rules and weights. Its score is not a phishing probability and does not establish whether a website is safe or malicious.



**3. Machine-learning external evaluation is weak**



The documented external evaluation produced the following results:



| Metric | Result |
|---|---:|
| Accuracy | 13.53% |
| Phishing precision | 7.38% |
| Phishing recall | 98.45% |
| Phishing F1-score | 13.73% |
| ROC-AUC | 0.5712 |



These results indicate substantial false-positive problems and weak generalization on the external dataset. The current model should not be presented as a reliable real-world phishing classifier.



**4. Dataset availability**



The CSV datasets are excluded from the public Git repository. The trained V2 model bundle is tracked, but reproducing the complete training pipeline requires obtaining the appropriate source datasets and following their usage terms.



**5. Limited ML service testing**



The ML service currently has manual invalid-input checks, but lacks a comprehensive formal test suite for successful predictions, bundle compatibility, threshold behavior, and failure handling.



**6. Model bundle validation**



The ML service loads its Joblib bundle during module import. Explicit validation of the bundle's schema, feature names, and compatibility is not yet implemented.



**7. Static analysis only**



PhishGuard analyzes URL strings and their extracted characteristics. It does not currently inspect website content, follow redirects, check live domain reputation, or analyze page behavior.



**8. Production deployment configuration**



The repository does not currently contain a verified production deployment configuration. Production-specific Django settings, hosting configuration, and operational security controls require further work.



### 12.2 Planned improvements



Future development can focus on:



- Creating formal automated tests for the ML service.

- Adding model bundle schema and feature compatibility validation.

- Investigating dataset bias and improving external evaluation performance.

- Evaluating additional datasets and testing generalization across unseen domains.

- Integrating machine-learning predictions only after reliability and validation requirements are satisfied.

- Improving logging, monitoring, and error handling.

- Preparing secure production deployment settings.

- Evaluating additional URL reputation and website-analysis capabilities with appropriate security controls.

- Improving documentation and reproducibility of the training pipeline.



### 12.3 Current project status



The current implementation provides a Django-based URL scanning application, validated V2 feature extraction, an explainable indicator engine, scan history, analytics, and a separately maintained machine-learning research pipeline.



The project has completed its initial development and dependency-audit stages. Further integration, end-to-end validation, and final security review remain part of the project roadmap.


## 13. Repository Structure

The public PhishGuard repository separates the Django web application, URL analysis components, machine-learning artifacts, research scripts, documentation, and automated tests.

The following structure represents the files tracked in the Git repository. Local-only datasets, generated outputs, environment files, databases, and temporary files are not included.

```text
PhishGuard/
│
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
│
├── docs/
│   └── architecture.md
│
├── models/
│   └── phishing_model_bundle_v2.joblib
│
├── url_analyzer/
│   ├── feature_extractor.py
│   ├── feature_extractor_v2.py
│   └── indicator_engine.py
│
├── webapp/
│   ├── manage.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── settings.py
│   │   ├── urls.py
│   │   ├── asgi.py
│   │   └── wsgi.py
│   │
│   └── scanner/
│       ├── migrations/
│       │   ├── __init__.py
│       │   ├── 0001_initial.py
│       │   ├── 0002_urlscan_indicator_category_urlscan_indicator_score_and_more.py
│       │   └── 0003_urlscan_indicator_max_score.py
│       │
│       ├── templates/
│       │   └── scanner/
│       │       ├── home.html
│       │       └── history.html
│       │
│       ├── __init__.py
│       ├── admin.py
│       ├── apps.py
│       ├── ml_service.py
│       ├── models.py
│       ├── tests.py
│       ├── urls.py
│       └── views.py
│
├── tests/
│   ├── __init__.py
│   ├── test_feature_extractor_v2.py
│   ├── test_feature_extractor_v2_unit.py
│   ├── test_indicator_engine.py
│   └── test_ml_service.py
│
├── analyze_dataset.py
├── analyze_errors_v2.py
├── analyze_external_https_errors_v2.py
├── analyze_feature_limits.py
├── analyze_misclassifications.py
├── audit_feature_extractor.py
├── audit_feature_extractor_v2.py
├── check_external_overlap.py
├── check_feature_collisions.py
├── check_training_data.py
├── check_training_data_v2.py
├── compare_feature_extraction_v1_v2.py
├── compare_https_feature.py
├── compare_https_feature_v2.py
├── compare_training_external_features_v2.py
├── compare_v1_v2_controlled.py
├── evaluate_external_model_v2.py
├── evaluate_unseen_domains.py
├── final_threshold_validation.py
├── final_threshold_validation_v2.py
├── find_similar_urls.py
├── inspect_dataset.py
├── inspect_example_tree.py
├── inspect_external_bias.py
├── inspect_external_predictions_v2.py
├── inspect_failed_v2.py
├── inspect_feature_changes_v1_v2.py
├── inspect_url_pattern_bias.py
├── investigate_model_features.py
├── optimize_threshold.py
├── prepare_external_dataset_v2.py
├── prepare_training_data.py
├── prepare_training_data_v2.py
├── train_models.py
├── validate_features.py
└── verify_external_model_compatibility.py
```

### 13.1 Main directory responsibilities

| Directory or file | Responsibility |
|---|---|
| `webapp/` | Django application and project configuration |
| `webapp/config/` | Django settings, URL configuration, and application server entry points |
| `webapp/scanner/` | URL scanning views, database model, templates, migrations, and separate ML service |
| `url_analyzer/` | URL feature extraction and static indicator analysis |
| `models/` | Trained V2 machine-learning model bundle |
| `tests/` | Python unit tests and ML service smoke-test file |
| `docs/` | Project architecture documentation |
| Root research scripts | Dataset preparation, feature audits, comparisons, model training, threshold validation, external evaluation, and error analysis |
| `requirements.txt` | Pinned Python dependencies |
| `.env.example` | Example environment configuration |
| `README.md` | Project overview, setup instructions, evaluation results, and usage documentation |

### 13.2 Repository notes

- The Django management entry point is `webapp/manage.py`.
- The current web application uses SQLite by default. The local SQLite database is not tracked in Git.
- The trained V2 model bundle is stored in `models/` and tracked in the public repository.
- Dataset CSV files and generated research outputs are excluded from the public repository.
- Research and training scripts are maintained individually at the repository root rather than in a dedicated source-code directory.
- The research scripts cover dataset inspection, feature extraction audits, V1/V2 comparisons, model training, threshold selection, external evaluation, and error analysis.
- The repository includes earlier feature extraction and model-training code for comparison and research purposes.
- Local environment files, virtual environments, generated bytecode, and temporary backup files are not part of the tracked project structure.
