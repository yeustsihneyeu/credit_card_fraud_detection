"""Helpers for detecting and removing exact duplicate leakage."""

from __future__ import annotations

import pandas as pd


def _validate_same_columns(X_left: pd.DataFrame, X_right: pd.DataFrame) -> None:
    if list(X_left.columns) != list(X_right.columns):
        raise ValueError("Feature dataframes must have the same columns in the same order.")


def count_duplicate_leakage(X_train: pd.DataFrame, X_test: pd.DataFrame) -> int:
    """Count exact duplicate feature rows that appear in both train and test sets."""
    _validate_same_columns(X_train, X_test)

    duplicate_pairs = X_train.merge(
        X_test,
        on=X_train.columns.tolist(),
        how="inner",
    )
    return len(duplicate_pairs)


def find_train_rows_duplicated_in_test(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> pd.Index:
    """Return train indices whose feature rows exactly duplicate at least one test row."""
    _validate_same_columns(X_train, X_test)

    feature_columns = X_train.columns.tolist()
    leaked_train_indices = (
        X_train.reset_index(names="_train_index")
        .merge(X_test.drop_duplicates(), on=feature_columns, how="inner")["_train_index"]
        .unique()
    )

    return pd.Index(leaked_train_indices)


def remove_train_rows_duplicated_in_test(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Remove train rows that have exact feature duplicates in the test set."""
    leaked_train_indices = find_train_rows_duplicated_in_test(X_train, X_test)

    X_train_clean = X_train.drop(index=leaked_train_indices)
    y_train_clean = y_train.drop(index=leaked_train_indices)

    return X_train_clean, y_train_clean, len(leaked_train_indices)

