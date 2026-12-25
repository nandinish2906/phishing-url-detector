
import pandas as pd
from pathlib import Path

# Locate processed dataset
project_folder = Path(__file__).parent

dataset_path = (
    project_folder
    / "datasets"
    / "processed_training_data.csv"
)

print("Loading processed training dataset...")

df = pd.read_csv(dataset_path)

# Separate features and target
X = df.drop(columns=["URL", "label"])
y = df["label"]

print("\n" + "=" * 60)
print("TRAINING DATA QUALITY REPORT")
print("=" * 60)

# 1. Dataset dimensions
print("\n1. DATASET SIZE")
print("Total records:", len(df))
print("Total columns:", len(df.columns))
print("Total ML features:", len(X.columns))

# 2. Missing values
print("\n2. MISSING VALUES")
print("Total missing values:", df.isnull().sum().sum())

# 3. Duplicate records
print("\n3. DUPLICATE CHECK")
print("Duplicate URLs:", df["URL"].duplicated().sum())
print("Duplicate complete rows:", df.duplicated().sum())

# 4. Target labels
print("\n4. TARGET LABEL CHECK")
print("Unique labels:", sorted(y.unique()))
print("\nLabel distribution:")
print(y.value_counts())

# 5. Data types
print("\n5. FEATURE DATA TYPES")
print(X.dtypes)

# 6. Constant features
print("\n6. CONSTANT FEATURE CHECK")

constant_features = [
    column for column in X.columns
    if X[column].nunique() <= 1
]

if constant_features:
    print("Features with only one unique value:")
    print(constant_features)
else:
    print("No constant features found.")

# 7. Check for non-numeric features
print("\n7. NON-NUMERIC FEATURE CHECK")

non_numeric = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

if non_numeric:
    print("Non-numeric features found:", non_numeric)
else:
    print("All ML features are numeric.")

# 8. Final report
print("\n" + "=" * 60)
print("DATA QUALITY CHECK COMPLETED!")
print("=" * 60)
