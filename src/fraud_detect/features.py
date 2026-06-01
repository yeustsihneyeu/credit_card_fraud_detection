"""Feature engineering helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def add_no_features(data: pd.DataFrame) -> pd.DataFrame:
    """Return data unchanged for baseline feature experiments."""
    return data


def add_time_cyclic_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add cyclic elapsed-hour features derived from the Time column."""
    hour = (data["Time"] // 3600) % 24
    data["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    return data


def add_time_features(data: pd.DataFrame) -> pd.DataFrame:
    """Notebook-compatible alias for add_time_cyclic_features."""
    return add_time_cyclic_features(data)


def add_time_of_day_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add a night-time flag using the mapped hour convention from error analysis."""
    hour_of_day = ((data["Time"] // 3600).astype(int) + 22) % 24
    data["time_of_day_night"] = hour_of_day.isin([22, 23, 0, 1, 2, 3, 4, 5]).astype(int)
    return data


def add_log_amount(data: pd.DataFrame) -> pd.DataFrame:
    """Replace Amount with log1p(Amount), matching the notebook 06 experiment."""
    data["Amount"] = np.log1p(data["Amount"])
    return data


def add_amount_flags(data: pd.DataFrame) -> pd.DataFrame:
    """Add simple amount threshold flags from the error-analysis experiments."""
    data["amount_eq_0"] = (data["Amount"] == 0).astype(int)
    data["amount_lt_1"] = (data["Amount"] < 1).astype(int)
    data["amount_lt_5"] = (data["Amount"] < 5).astype(int)
    data["amount_gt_500"] = (data["Amount"] > 500).astype(int)
    data["amount_gt_1000"] = (data["Amount"] > 1000).astype(int)
    return data
