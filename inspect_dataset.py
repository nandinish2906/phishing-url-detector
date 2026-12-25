
import pandas as pd
from pathlib import Path

# 1. Locate the project and dataset folders
project_folder = Path(__file__).parent
dataset_folder = project_folder / "datasets"

# 2. Find the CSV dataset
csv_files = list(dataset_folder.glob("*.csv"))

if not csv_files:
    print("ERROR: No CSV file found inside the datasets folder.")
    raise SystemExit

# 3. Read the dataset
file_path = csv_files[0]

print("Reading dataset... Please wait.")

df = pd.read_csv(file_path)

# 4. Create the automatic summary
summary = []

summary.append("=" * 60)
summary.append("PHISHING INTELLIGENCE SYSTEM")
summary.append("AUTOMATIC DATASET SUMMARY REPORT")
summary.append("=" * 60)

summary.append(f"\nDataset Name: {file_path.name}")
summary.append(f"Total Records: {df.shape[0]:,}")
summary.append(f"Total Features/Columns: {df.shape[1]}")

# 5. Display all column names
summary.append("\n\n1. COLUMN NAMES")

for column in df.columns:
    summary.append(f"- {column}")

# 6. Display data types
summary.append("\n\n2. DATA TYPES")
summary.append(str(df.dtypes))

# 7. Check missing values
summary.append("\n\n3. MISSING VALUES")
summary.append(str(df.isnull().sum()))

# 8. Check duplicate records
summary.append("\n\n4. DUPLICATE RECORDS")
summary.append(f"Total duplicate rows: {df.duplicated().sum():,}")

# 9. Statistical summary
summary.append("\n\n5. STATISTICAL SUMMARY")
summary.append(str(df.describe(include="all").T))

# 10. Identify the target/label column
possible_labels = [
    "label",
    "status",
    "class",
    "target",
    "phishing"
]

label_column = next(
    (
        column for column in df.columns
        if column.lower() in possible_labels
    ),
    None
)

summary.append("\n\n6. TARGET LABEL DISTRIBUTION")

if label_column:
    summary.append(f"Target column: {label_column}")
    summary.append(str(df[label_column].value_counts(dropna=False)))
else:
    summary.append("No commonly named target column detected.")
    summary.append("Target column needs to be identified manually.")

# 11. Save the report
report = "\n".join(summary)

output_file = project_folder / "dataset_summary.txt"

output_file.write_text(report, encoding="utf-8")

# 12. Print report in terminal
print(report)

print("\n" + "=" * 60)
print("DATASET SUMMARY GENERATED SUCCESSFULLY!")
print(f"Report saved at: {output_file}")
print("=" * 60)
