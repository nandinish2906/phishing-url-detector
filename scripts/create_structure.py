from pathlib import Path

DIRS = [
    "data/raw", "data/processed",
    "ml/features", "ml/training", "ml/models", "ml/notebooks",
    "backend/app/routes", "backend/app/services", "backend/app/db",
    "frontend/templates", "frontend/static/css", "frontend/static/js", "frontend/static/img",
    "tests", "docs/screenshots", "scripts",
]

# Folders that must be importable as Python packages
PACKAGES = [
    "ml", "ml/features", "ml/training",
    "backend", "backend/app", "backend/app/routes",
    "backend/app/services", "backend/app/db", "tests",
]

root = Path(".")
for d in DIRS:
    (root / d).mkdir(parents=True, exist_ok=True)
for p in PACKAGES:
    (root / p / "__init__.py").touch()

# .gitkeep so Git tracks otherwise-empty folders
for d in ["data/raw", "data/processed", "ml/models", "docs/screenshots"]:
    (root / d / ".gitkeep").touch()

print("Project structure created.")