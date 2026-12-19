"""Save and load the final model and its model card (Steps 10 and 12).

The final pipeline is saved with joblib, next to a small JSON "model card"
with everything the app needs to use it correctly: the decision threshold,
the cost ratio it was chosen for, the test results and the library versions.
A pickled scikit-learn model must be loaded with the same scikit-learn
version it was saved with, so load_model checks that first.
"""
import json
from pathlib import Path

import joblib
import sklearn

from src.config import MODELS_DIR

MODEL_FILE = "late_delivery_model.joblib"
CARD_FILE = "model_card.json"


def save_model(pipeline, card: dict, directory: Path = MODELS_DIR) -> None:
    """Write the fitted pipeline and its model card (the scikit-learn version is added)."""
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, directory / MODEL_FILE, compress=3)
    card = {**card, "scikit_learn_version": sklearn.__version__}
    (directory / CARD_FILE).write_text(json.dumps(card, indent=1, ensure_ascii=False))


def load_model(directory: Path = MODELS_DIR):
    """Return (pipeline, model card). Refuses a model saved with another scikit-learn version."""
    card = json.loads((directory / CARD_FILE).read_text())
    if card["scikit_learn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"The model was saved with scikit-learn {card['scikit_learn_version']}, but "
            f"{sklearn.__version__} is installed. Install the versions in requirements.txt."
        )
    return joblib.load(directory / MODEL_FILE), card
