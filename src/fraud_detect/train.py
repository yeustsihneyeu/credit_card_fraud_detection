"""Minimal SageMaker training script for the tuned SMOTE + MLP model."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from fraud_detect.config import BLOCKED_THRESHOLD, SEED, TARGET_COLUMN


# Default SageMaker folder for the training channel named "training".
DEFAULT_TRAINING_CHANNEL = "/opt/ml/input/data/training"

# Default SageMaker folder where the final model artifact must be written.
DEFAULT_MODEL_DIR = "/opt/ml/model"


def env_float(name: str, default: float) -> float:
    """Read a float from an environment variable, or use the default value."""
    return float(os.environ.get(name, default))  # Convert SageMaker's string value to float.


def env_int(name: str, default: int) -> int:
    """Read an integer from an environment variable, or use the default value."""
    return int(os.environ.get(name, default))  # Convert SageMaker's string value to int.


def env_bool(name: str, default: bool) -> bool:
    """Read a boolean from an environment variable, or use the default value."""
    raw_value = os.environ.get(name)  # Read the raw string value from the environment.
    if raw_value is None:  # If the variable is missing, keep the notebook default.
        return default
    return raw_value.lower() in {"1", "true", "yes"}  # Treat common true strings as True.


def env_hidden_layers(name: str, default: str) -> tuple[int, ...]:
    """Read hidden layer sizes from a comma-separated environment variable."""
    raw_value = os.environ.get(name, default)  # Example values: "64" or "128,64".
    return tuple(int(size.strip()) for size in raw_value.split(","))  # Convert to sklearn tuple.


def get_verification_threshold() -> float:
    """Read the inference verification threshold from configuration."""
    return env_float("FRAUD_VERIFICATION_THRESHOLD", 0.004056)  # Default comes from notebook 09.


def get_blocked_threshold() -> float:
    """Read the inference blocking threshold from configuration."""
    return env_float("FRAUD_BLOCKED_THRESHOLD", BLOCKED_THRESHOLD)  # Default comes from config.py.


def get_mlp_params() -> dict:
    """Read MLPClassifier hyperparameters from environment variables."""
    return {
        "hidden_layer_sizes": env_hidden_layers("MLP_HIDDEN_LAYER_SIZES", "64"),
        "activation": os.environ.get("MLP_ACTIVATION", "relu"),
        "alpha": env_float("MLP_ALPHA", 0.004869640941520904),
        "batch_size": env_int("MLP_BATCH_SIZE", 1024),
        "learning_rate_init": env_float("MLP_LEARNING_RATE_INIT", 0.0005989003672254305),
        "max_iter": env_int("MLP_MAX_ITER", 200),
        "early_stopping": env_bool("MLP_EARLY_STOPPING", False),
        "random_state": env_int("MLP_RANDOM_STATE", SEED),
    }


def get_smote_params() -> dict:
    """Read SMOTE hyperparameters from environment variables."""
    return {
        "sampling_strategy": env_float("SMOTE_SAMPLING_STRATEGY", 0.003),
        "k_neighbors": env_int("SMOTE_K_NEIGHBORS", 2),
        "random_state": env_int("SMOTE_RANDOM_STATE", SEED),
    }


def load_training_data(training_channel: str) -> pd.DataFrame:
    """Read all CSV files from the SageMaker training channel into one dataframe."""
    training_path = Path(training_channel)  # Convert the channel string to a filesystem path.
    csv_files = sorted(training_path.glob("*.csv"))  # Find CSV files directly inside the channel.

    if not csv_files:  # Fail fast if SageMaker did not provide any training CSV files.
        raise FileNotFoundError(f"No CSV files found in {training_path}.")

    dataframes = [pd.read_csv(csv_file) for csv_file in csv_files]  # Load every CSV file.
    return pd.concat(dataframes, ignore_index=True)  # Combine all files into one dataframe.


def train() -> None:
    """Train the model and save it in the format expected by inference.py."""
    training_channel = os.environ.get("SM_CHANNEL_TRAINING", DEFAULT_TRAINING_CHANNEL)
    # Read the SageMaker training channel path from env, or use the standard default path.
    model_dir = Path(os.environ.get("SM_MODEL_DIR", DEFAULT_MODEL_DIR))
    # Read the SageMaker model output path from env, or use the standard default path.

    df = load_training_data(training_channel)  # Load the preprocessed training data from SageMaker.
    mlp_params = get_mlp_params()  # Read MLP settings from env vars, with notebook defaults.
    smote_params = get_smote_params()  # Read SMOTE settings from env vars, with notebook defaults.
    verification_threshold = get_verification_threshold()  # Read the review threshold.
    blocked_threshold = get_blocked_threshold()  # Read the auto-block threshold.

    y = df[TARGET_COLUMN]  # Keep the target column as labels.
    X = df.drop(columns=[TARGET_COLUMN])  # Keep every non-target column as model features.
    feature_columns = X.columns.tolist()  # Store feature order for preprocessing and inference.

    preprocessor = ColumnTransformer(  # Build preprocessing for numeric tabular features.
        [("scale", StandardScaler(), feature_columns)],  # Standardize every feature for the MLP.
        remainder="drop",  # Drop any column that was not explicitly listed as a feature.
        verbose_feature_names_out=False,  # Keep original feature names after preprocessing.
    )

    model = Pipeline(  # Build one trainable pipeline so preprocessing is saved with the model.
        [
            ("preprocess", preprocessor),  # Apply StandardScaler before resampling/modeling.
            ("smote", SMOTE(**smote_params)),  # Add synthetic fraud samples only during training.
            ("model", MLPClassifier(**mlp_params)),  # Train the scikit-learn multilayer perceptron.
        ]
    )

    model.fit(X, y)  # Train the full pipeline on all rows provided by the training channel.

    artifact = {  # Save thresholds together with the model for inference.py.
        "model": model,  # Store the fitted sklearn/imblearn pipeline.
        "verification_threshold": verification_threshold,  # Store threshold for manual review.
        "blocked_threshold": blocked_threshold,  # Store threshold for automatic blocking.
        "feature_columns": feature_columns,  # Store feature names for debugging and reproducibility.
        "mlp_params": mlp_params,  # Store training config with the artifact.
        "smote_params": smote_params,  # Store resampling config with the artifact.
    }

    model_dir.mkdir(parents=True, exist_ok=True)  # Create the directory if it does not exist.
    joblib.dump(artifact, model_dir / "model.joblib")  # Write the artifact SageMaker will package.


if __name__ == "__main__":
    train()
