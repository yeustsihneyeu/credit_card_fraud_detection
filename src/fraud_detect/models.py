"""Model and preprocessing factories."""

from __future__ import annotations

from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from fraud_detect.config import SEED


def make_scaled_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Create a StandardScaler preprocessor for all feature columns."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), feature_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_preprocessors(feature_columns: list[str]) -> dict[str, Any]:
    """Return preprocessors used by scale-sensitive and tree-based models."""
    return {
        "scaled": make_scaled_preprocessor(feature_columns),
        "tree": "passthrough",
    }


def compute_scale_pos_weight(y: pd.Series) -> float:
    """Compute negative/positive class ratio for boosted tree imbalance handling."""
    positive_count = int((y == 1).sum())
    if positive_count == 0:
        raise ValueError("Cannot compute scale_pos_weight because y has no positive class.")

    negative_count = int((y == 0).sum())
    return negative_count / positive_count


def make_logistic_regression_pipeline(
    feature_columns: list[str],
    random_state: int = SEED,
    **model_kwargs: Any,
) -> Pipeline:
    params = {
        "class_weight": "balanced",
        "max_iter": 100,
        "random_state": random_state,
    }
    params.update(model_kwargs)
    return Pipeline(
        [
            ("preprocess", make_scaled_preprocessor(feature_columns)),
            ("model", LogisticRegression(**params)),
        ]
    )


def make_random_forest_pipeline(random_state: int = SEED, **model_kwargs: Any) -> Pipeline:
    params = {
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(model_kwargs)
    return Pipeline(
        [
            ("preprocess", "passthrough"),
            ("model", RandomForestClassifier(**params)),
        ]
    )


def make_lightgbm_pipeline(random_state: int = SEED, **model_kwargs: Any) -> Pipeline:
    params = {
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": random_state,
        "verbose": -1,
    }
    params.update(model_kwargs)
    return Pipeline(
        [
            ("preprocess", "passthrough"),
            ("model", LGBMClassifier(**params)),
        ]
    )


def make_xgboost_pipeline(
    y_train: pd.Series,
    random_state: int = SEED,
    **model_kwargs: Any,
) -> Pipeline:
    params = {
        "scale_pos_weight": compute_scale_pos_weight(y_train),
        "eval_metric": "logloss",
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(model_kwargs)
    return Pipeline(
        [
            ("preprocess", "passthrough"),
            ("model", XGBClassifier(**params)),
        ]
    )


def make_model_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = SEED,
) -> dict[str, Pipeline]:
    """Create the baseline model candidate set."""
    feature_columns = X_train.columns.tolist()
    return {
        "logistic_regression": make_logistic_regression_pipeline(
            feature_columns=feature_columns,
            random_state=random_state,
        ),
        "random_forest": make_random_forest_pipeline(random_state=random_state),
        "lightgbm": make_lightgbm_pipeline(random_state=random_state),
        "xgboost": make_xgboost_pipeline(y_train=y_train, random_state=random_state),
    }
