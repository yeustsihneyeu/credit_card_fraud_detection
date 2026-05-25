"""Shared configuration for the fraud detection notebooks and helpers."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

KAGGLE_DATASET = "mlg-ulb/creditcardfraud"
DATASET_FILENAME = "creditcard.csv"
TARGET_COLUMN = "Class"

SEED = 42
SPLIT_SIZE = 0.20
CV_N_SPLITS = 5

DEFAULT_THRESHOLD = 0.50
BLOCKED_THRESHOLD = 0.85
VERIFICATION_THRESHOLD = 0.007713

ARTIFACT_DIR = PROJECT_ROOT / "artifacts" / "models"
TUNED_MODEL_NAME = "lightgbm_tuned"
TUNED_MODEL_PATH = ARTIFACT_DIR / f"{TUNED_MODEL_NAME}.joblib"
TUNED_OOF_PROBA_PATH = ARTIFACT_DIR / f"{TUNED_MODEL_NAME}_oof_proba.joblib"

DEFAULT_SCORING = {
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
    "recall": "recall",
    "precision": "precision",
    "f1": "f1",
}
