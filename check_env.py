"""Check that the environment is ready for the project.

Run from the project folder, with the virtual environment active:
    python check_env.py
"""
import importlib
import platform
import sys

REQUIRED = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scikit-learn", "sklearn"),
    ("imbalanced-learn", "imblearn"),
    ("joblib", "joblib"),
    ("shap", "shap"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("streamlit", "streamlit"),
    ("ipykernel", "ipykernel"),
    ("pytest", "pytest"),
]

problems = []

print(f"Python   {platform.python_version()} on {platform.system()} {platform.machine()}")
if sys.version_info[:2] != (3, 12):
    problems.append("Python should be 3.12 (create the venv with python3.12).")
if platform.system() == "Darwin" and platform.machine() != "arm64":
    problems.append("Python is running under Rosetta (x86_64), not natively on Apple Silicon.")

for package, module in REQUIRED:
    try:
        mod = importlib.import_module(module)
        print(f"  ok     {package:<17} {getattr(mod, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001 - report any import failure
        print(f"  FAIL   {package:<17} {exc}")
        problems.append(f"{package} did not import.")

# Train two tiny models to prove the libraries really work, not just import.
try:
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression

    X, y = make_classification(n_samples=200, random_state=0)
    LogisticRegression(max_iter=500).fit(X, y)
    RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y)
    print("  ok     test training run (scikit-learn)")
except Exception as exc:  # noqa: BLE001
    print(f"  FAIL   test training run: {exc}")
    problems.append("Test training failed; reinstall with: pip install -r requirements.txt")

print()
if problems:
    print("Not ready yet:")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)
print("Environment ready.")
