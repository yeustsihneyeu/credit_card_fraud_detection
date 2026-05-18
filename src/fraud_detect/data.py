"""Dataset loading and split helpers."""

from __future__ import annotations

from pathlib import Path

import kagglehub
import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detect.config import DATASET_FILENAME, KAGGLE_DATASET, SEED, SPLIT_SIZE, TARGET_COLUMN


def load_creditcard_dataset(
    dataset: str = KAGGLE_DATASET,
    filename: str = DATASET_FILENAME,
) -> pd.DataFrame:
    """Download and load the Kaggle credit card fraud dataset."""
    dataset_path = Path(kagglehub.dataset_download(dataset))
    return pd.read_csv(dataset_path / filename)


def split_features_target(
    df: pd.DataFrame,
    target_column: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into feature matrix and target series."""
    if target_column not in df.columns:
        raise ValueError(f"Target column '{target_column}' is missing from dataframe.")

    y = df[target_column]
    X = df.drop(columns=[target_column])
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = SPLIT_SIZE,
    random_state: int = SEED,
):
    """Create a stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
