"""Neural-network model helpers and search-space configuration."""

from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fraud_detect.config import SEED


BASELINE_MLP_PARAMS: dict[str, Any] = {
    "hidden_layer_sizes": (32,),
    "max_iter": 200,
    "early_stopping": False,
}

TUNED_BASE_MLP_RAW_PARAMS: dict[str, Any] = {
    "architecture": "16",
    "activation": "relu",
    "alpha": 5.787412465771485e-06,
    "batch_size": 256,
    "learning_rate_init": 0.00011043199262255758,
}

MLP_HIDDEN_LAYER_OPTIONS: dict[str, tuple[int, ...]] = {
    "16": (16,),
    "32": (32,),
    "64": (64,),
    "64_32": (64, 32),
    "128_64": (128, 64),
}


def make_scaled_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Create a StandardScaler preprocessor for all neural-network features."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), feature_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_mlp_pipeline(
    feature_columns: list[str],
    random_state: int = SEED,
    **model_kwargs: Any,
) -> Pipeline:
    """Create a scaled MLP pipeline for tabular fraud features."""
    params = {"random_state": random_state}
    params.update(model_kwargs)

    return Pipeline(
        [
            ("preprocess", make_scaled_preprocessor(feature_columns)),
            ("model", MLPClassifier(**params)),
        ]
    )


def make_mlp_params(raw_params: dict[str, Any]) -> dict[str, Any]:
    """Convert Optuna's categorical MLP search params into sklearn params."""
    return {
        "hidden_layer_sizes": MLP_HIDDEN_LAYER_OPTIONS[raw_params["architecture"]],
        "activation": raw_params["activation"],
        "alpha": raw_params["alpha"],
        "batch_size": raw_params["batch_size"],
        "learning_rate_init": raw_params["learning_rate_init"],
        "max_iter": 200,
        "early_stopping": False,
    }


TUNED_BASE_MLP_PARAMS = make_mlp_params(TUNED_BASE_MLP_RAW_PARAMS)


def suggest_mlp_params(trial: Any) -> dict[str, Any]:
    """Suggest and format Optuna parameters for the MLP search."""
    raw_params = {
        "architecture": trial.suggest_categorical(
            "architecture",
            list(MLP_HIDDEN_LAYER_OPTIONS),
        ),
        "activation": trial.suggest_categorical("activation", ["relu", "tanh"]),
        "alpha": trial.suggest_float("alpha", 1e-6, 1e-2, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [128, 256, 512, 1024]),
        "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
    }

    return make_mlp_params(raw_params)
