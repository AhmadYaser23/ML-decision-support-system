"""Tests for the order-level feature helpers and the train/test split."""
import numpy as np
import pandas as pd
import pytest

from src.data import TARGET, make_split
from src.features import _sum_or_nan, haversine_km


def test_haversine_sao_paulo_to_rio_is_about_360_km():
    # City centres: São Paulo (-23.55, -46.63), Rio de Janeiro (-22.91, -43.17)
    assert haversine_km(-23.55, -46.63, -22.91, -43.17) == pytest.approx(360, abs=10)


def test_haversine_same_point_is_zero():
    assert haversine_km(-10.0, -50.0, -10.0, -50.0) == pytest.approx(0)


def test_sum_or_nan_is_nan_when_any_item_is_missing():
    values = pd.Series([1.0, 2.0, np.nan, 4.0])
    groups = pd.Series(["a", "a", "b", "b"])
    result = _sum_or_nan(values, groups)
    assert result["a"] == 3.0
    assert np.isnan(result["b"])


def test_split_is_stratified_and_reproducible():
    rng = np.random.default_rng(0)
    labelled = pd.DataFrame({"order_id": [f"o{i:05d}" for i in range(10_000)],
                             TARGET: (rng.random(10_000) < 0.07).astype(int)})
    split = make_split(labelled)
    rates = split.merge(labelled).groupby("split")[TARGET].mean()
    assert (split["split"] == "test").mean() == pytest.approx(0.2, abs=0.001)
    assert rates["train"] == pytest.approx(rates["test"], abs=0.002)
    shuffled = make_split(labelled.sample(frac=1, random_state=1))
    assert split.equals(shuffled)
