"""SageMaker inference entrypoint for the fraud detection model."""

from __future__ import annotations

import json
import os
from io import StringIO
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from fraud_detect.config import BLOCKED_THRESHOLD, VERIFICATION_THRESHOLD


DEFAULT_ACCEPT = "application/json"
JSON_CONTENT_TYPES = {"application/json", "application/jsonlines"}
CSV_CONTENT_TYPES = {"text/csv", "application/csv"}


def _find_model_artifact(model_dir: str) -> Path:
    model_path = Path(model_dir) / "model.joblib"
    if model_path.exists():
        return model_path

    joblib_files = sorted(Path(model_dir).glob("*.joblib"))
    if len(joblib_files) == 1:
        return joblib_files[0]
    if not joblib_files:
        raise FileNotFoundError(f"No .joblib model artifact found in {model_dir}.")

    names = ", ".join(path.name for path in joblib_files)
    raise ValueError(f"Multiple .joblib artifacts found in {model_dir}: {names}.")


def _feature_names(model: Any) -> list[str] | None:
    names = getattr(model, "feature_names_in_", None)
    if names is None:
        return None
    return list(names)


def _as_dataframe(payload: Any) -> pd.DataFrame:
    if isinstance(payload, dict):
        if "instances" in payload:
            payload = payload["instances"]
        elif "data" in payload and "columns" in payload:
            return pd.DataFrame(payload["data"], columns=payload["columns"])
        else:
            payload = [payload]

    if isinstance(payload, list):
        return pd.DataFrame(payload)

    raise ValueError("JSON payload must be an object, a list of objects, or an instances array.")


def _parse_csv(request_body: str, feature_names: list[str] | None) -> pd.DataFrame:
    data = pd.read_csv(StringIO(request_body))
    if feature_names and set(feature_names).issubset(data.columns):
        return data[feature_names]

    data_without_header = pd.read_csv(StringIO(request_body), header=None)
    if feature_names and data_without_header.shape[1] == len(feature_names):
        data_without_header.columns = feature_names
    return data_without_header


def model_fn(model_dir: str) -> dict[str, Any]:
    """Load the model artifact from /opt/ml/model."""
    artifact = joblib.load(_find_model_artifact(model_dir))

    if isinstance(artifact, dict) and "model" in artifact:
        model = artifact["model"]
        verification_threshold = float(
            artifact.get("verification_threshold", VERIFICATION_THRESHOLD)
        )
        blocked_threshold = float(artifact.get("blocked_threshold", BLOCKED_THRESHOLD))
    else:
        model = artifact
        verification_threshold = VERIFICATION_THRESHOLD
        blocked_threshold = BLOCKED_THRESHOLD

    verification_threshold = float(os.environ.get("FRAUD_VERIFICATION_THRESHOLD", verification_threshold))
    blocked_threshold = float(os.environ.get("FRAUD_BLOCKED_THRESHOLD", blocked_threshold))
    if verification_threshold >= blocked_threshold:
        raise ValueError(
            "FRAUD_VERIFICATION_THRESHOLD must be lower than FRAUD_BLOCKED_THRESHOLD."
        )

    return {
        "model": model,
        "verification_threshold": verification_threshold,
        "blocked_threshold": blocked_threshold,
        "feature_names": _feature_names(model),
    }


def input_fn(request_body: str, request_content_type: str) -> pd.DataFrame:
    """Parse request payload into a feature dataframe."""
    content_type = request_content_type.split(";")[0].strip().lower()

    if content_type in JSON_CONTENT_TYPES:
        return _as_dataframe(json.loads(request_body))

    if content_type in CSV_CONTENT_TYPES:
        return _parse_csv(request_body, feature_names=None)

    raise ValueError(f"Unsupported content type: {request_content_type}.")


def predict_fn(input_data: pd.DataFrame, model_artifact: dict[str, Any]) -> dict[str, Any]:
    """Return fraud probability and the multi-threshold routing decision."""
    model = model_artifact["model"]
    verification_threshold = model_artifact["verification_threshold"]
    blocked_threshold = model_artifact["blocked_threshold"]
    feature_names = model_artifact["feature_names"]

    if feature_names:
        missing_columns = sorted(set(feature_names) - set(input_data.columns))
        if missing_columns:
            raise ValueError(f"Missing required feature columns: {missing_columns}.")
        input_data = input_data[feature_names]

    probabilities = model.predict_proba(input_data)[:, 1]
    predictions = (probabilities >= verification_threshold).astype(int)
    decisions = [
        "block"
        if probability >= blocked_threshold
        else "verification"
        if probability >= verification_threshold
        else "approve"
        for probability in probabilities
    ]

    return {
        "verification_threshold": verification_threshold,
        "blocked_threshold": blocked_threshold,
        "predictions": predictions.tolist(),
        "fraud_probabilities": probabilities.tolist(),
        "decisions": decisions,
    }


def output_fn(prediction: dict[str, Any], response_content_type: str) -> tuple[str, str]:
    """Serialize prediction response."""
    accept = response_content_type.split(";")[0].strip().lower()
    if accept in JSON_CONTENT_TYPES or accept == DEFAULT_ACCEPT:
        return json.dumps(prediction), DEFAULT_ACCEPT

    raise ValueError(f"Unsupported accept type: {response_content_type}.")
