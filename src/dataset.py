"""Ready-to-model data: the order table split into training and test sets.

Use load_train() everywhere. The test set is reserved for the final
evaluation (Step 10), so load_test() refuses to run unless asked explicitly.
"""
import pandas as pd

from src.data import TARGET, load_all, load_split
from src.features import build_order_table

ID_COLUMNS = ["order_id", "order_purchase_timestamp"]


def load_order_table() -> pd.DataFrame:
    """Every labelled order with its features, target and split ("train"/"test")."""
    table = build_order_table(load_all())
    return table.merge(load_split(), on="order_id", how="inner", validate="one_to_one")


def _features_and_target(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    part = part.reset_index(drop=True)
    X = part.drop(columns=[TARGET, "split"])
    return X, part[TARGET]


def load_train() -> tuple[pd.DataFrame, pd.Series]:
    """Training set: X (features plus order id and purchase time) and y (is_late)."""
    table = load_order_table()
    return _features_and_target(table[table["split"] == "train"])


def load_test(*, final: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Test set, for the final evaluation only. Pass final=True to confirm."""
    if not final:
        raise RuntimeError(
            "The test set is reserved for the final evaluation (Step 10). "
            "Call load_test(final=True) only there."
        )
    table = load_order_table()
    return _features_and_target(table[table["split"] == "test"])
