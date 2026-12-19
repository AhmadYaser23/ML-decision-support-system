"""Settings shared by every notebook, script and the app.

Keeping the random seed and split sizes in one place is what makes the
experiments controlled: every model sees exactly the same data splits.
"""
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"

# Experimental settings
RANDOM_STATE = 42   # seed used for every split, model and search
TEST_SIZE = 0.20    # share of data held out as the final test set
CV_FOLDS = 5        # folds for stratified cross-validation
