"""Cross-validation, threshold tuning, and model evaluation helpers."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from fraud_detect.config import CV_N_SPLITS, DEFAULT_SCORING, SEED


def make_stratified_cv(
    n_splits: int = CV_N_SPLITS,
    random_state: int = SEED,
    shuffle: bool = True,
) -> StratifiedKFold:
    """Create stratified cross-validation folds."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state,
    )


def cross_validate_models(
    models: Mapping[str, BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    scoring: Mapping[str, str] | None = None,
) -> pd.DataFrame:
    """Evaluate model candidates with cross-validation and return a compact table."""
    scoring = DEFAULT_SCORING if scoring is None else scoring
    rows: list[dict[str, Any]] = []

    for model_name, model in models.items():
        scores = cross_validate(
            estimator=model,
            X=X,
            y=y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
        )

        row: dict[str, Any] = {"model": model_name}
        for metric_name in scoring:
            metric_scores = scores[f"test_{metric_name}"]
            row[f"{metric_name}_mean"] = metric_scores.mean()
            row[f"{metric_name}_std"] = metric_scores.std()

        rows.append(row)

    return (
        pd.DataFrame(rows)
        .sort_values("pr_auc_mean", ascending=False)
        .reset_index(drop=True)
    )


def select_best_model(
    cv_results: pd.DataFrame,
    models: Mapping[str, BaseEstimator],
    metric: str = "pr_auc_mean",
) -> tuple[str, BaseEstimator, pd.Series]:
    """Select the best model from a CV results table."""
    if metric not in cv_results.columns:
        raise ValueError(f"Metric column '{metric}' is missing from cv_results.")

    best_model_row = cv_results.sort_values(metric, ascending=False).iloc[0]
    best_model_name = str(best_model_row["model"])

    if best_model_name not in models:
        raise ValueError(f"Best model '{best_model_name}' is missing from models.")

    return best_model_name, models[best_model_name], best_model_row


def get_oof_proba(
    model: BaseEstimator,
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
) -> np.ndarray:
    """Generate out-of-fold positive-class probabilities."""
    return cross_val_predict(
        estimator=model,
        X=X,
        y=y,
        cv=cv,
        method="predict_proba",
    )[:, 1]


def sort_by_metrics(df: pd.DataFrame, metrics_order: list) -> pd.DataFrame:
    return (
        df
        .sort_values(metrics_order, ascending=False)
        .reset_index(drop=True)
    )


def predict_at_threshold(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Convert probabilities to binary predictions using a decision threshold."""
    return (proba >= threshold).astype(int)


def confusion_matrix_dataframe(y_true: pd.Series, y_pred: np.ndarray) -> pd.DataFrame:
    """Return a labeled binary confusion matrix dataframe."""
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=["actual_not_fraud", "actual_fraud"],
        columns=["predicted_not_fraud", "predicted_fraud"],
    )


def evaluate_proba_at_threshold(
    y_true: pd.Series,
    proba: np.ndarray,
    threshold: float,
    model_name: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate probabilities at a threshold and return report plus confusion matrix."""
    y_pred = predict_at_threshold(proba, threshold)
    report = pd.DataFrame(
        [
            {
                "model": model_name,
                "threshold": threshold,
                "average_precision": average_precision_score(y_true, proba),
                "precision": precision_score(y_true, y_pred, zero_division=0),
                "recall": recall_score(y_true, y_pred, zero_division=0),
                "f1": f1_score(y_true, y_pred, zero_division=0),
                "actual_fraud_count": int(y_true.sum()),
                "predicted_fraud_count": int(y_pred.sum()),
            }
        ]
    )
    return report, confusion_matrix_dataframe(y_true, y_pred)


def make_multi_threshold_summary(
    y_true: pd.Series | np.ndarray,
    proba: pd.Series | np.ndarray,
    verification_threshold: float,
    blocked_threshold: float,
) -> pd.DataFrame:
    """Summarize fraud and non-fraud routing across verification and block thresholds."""
    multi_threshold_df = pd.DataFrame(
        {
            "actual_class": y_true,
            "predicted_probability": proba,
        }
    )

    blocked_mask = multi_threshold_df["predicted_probability"] >= blocked_threshold
    verification_mask = (
        (multi_threshold_df["predicted_probability"] >= verification_threshold)
        & (multi_threshold_df["predicted_probability"] < blocked_threshold)
    )
    fraud_mask = multi_threshold_df["actual_class"] == 1
    not_fraud_mask = multi_threshold_df["actual_class"] == 0
    detected_fraud_mask = fraud_mask & (blocked_mask | verification_mask)

    fraud_count = int(fraud_mask.sum())
    not_fraud_count = int(not_fraud_mask.sum())
    blocked_fraud_count = int((fraud_mask & blocked_mask).sum())
    blocked_not_fraud_count = int((not_fraud_mask & blocked_mask).sum())
    verification_fraud_count = int((fraud_mask & verification_mask).sum())
    verification_not_fraud_count = int((not_fraud_mask & verification_mask).sum())
    detected_fraud_count = int(detected_fraud_mask.sum())
    detected_fraud_percent = round(detected_fraud_count / fraud_count * 100, 4) if fraud_count else 0.0

    return pd.DataFrame(
        [
            {
                "blocked_threshold": blocked_threshold,
                "verification_threshold": verification_threshold,
                "actual_fraud_count": fraud_count,
                "actual_not_fraud_count": not_fraud_count,
                "blocked_fraud_count": blocked_fraud_count,
                "blocked_not_fraud_count": blocked_not_fraud_count,
                "verification_fraud_count": verification_fraud_count,
                "verification_not_fraud_count": verification_not_fraud_count,
                "missed_fraud_count": fraud_count - blocked_fraud_count - verification_fraud_count,
                "approved_not_fraud_count": (
                    not_fraud_count - blocked_not_fraud_count - verification_not_fraud_count
                ),
                "total_detected_fraud_count": detected_fraud_count,
                "total_detected_fraud_percent": detected_fraud_percent,
            }
        ]
    )


def fit_and_evaluate_test(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    threshold: float,
    model_name: str | None = None,
) -> tuple[BaseEstimator, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Fit a fresh model and evaluate it once on the test set."""
    fitted_model = clone(model).fit(X_train, y_train)
    test_proba = fitted_model.predict_proba(X_test)[:, 1]
    test_report, test_confusion_matrix = evaluate_proba_at_threshold(
        y_true=y_test,
        proba=test_proba,
        threshold=threshold,
        model_name=model_name,
    )
    return fitted_model, test_report, test_confusion_matrix, test_proba


def display_probs_thresholds_plot(threshold_lines: dict, probability_plot_df: pd.DataFrame):
    import matplotlib.pyplot as plt

    _, ax = plt.subplots(figsize=(12, 5))

    not_fraud = probability_plot_df[probability_plot_df["actual_class"].eq(0)]
    fraud = probability_plot_df[probability_plot_df["actual_class"].eq(1)]

    ax.scatter(
        not_fraud["observation_index"],
        not_fraud["predicted_probability"],
        s=10,
        alpha=0.35,
        color="tab:blue",
    )

    ax.scatter(
        fraud["observation_index"],
        fraud["predicted_probability"],
        s=36,
        alpha=0.95,
        color="tab:red",
        edgecolors="black",
        linewidths=0.3,
    )

    for _, threshold in threshold_lines.items():
        ax.axhline(
            threshold,
            linestyle="--",
            linewidth=1.5,
        )

    ax.set_title("Train OOF predicted probabilities by actual class")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Predicted fraud probability")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    plt.show()


def display_residual_fraud_threshold_plot(
    probability_plot_df: pd.DataFrame,
    verification_threshold: float,
):
    """Display low-score transactions using a zoomed y-axis below the verification threshold."""
    import matplotlib.pyplot as plt

    not_fraud = probability_plot_df[probability_plot_df["actual_class"].eq(0)]
    fraud = probability_plot_df[probability_plot_df["actual_class"].eq(1)]

    _, ax = plt.subplots(figsize=(12, 5))

    ax.scatter(
        not_fraud["observation_index"],
        not_fraud["predicted_probability"],
        s=8,
        alpha=0.12,
        color="tab:blue",
        label="not fraud below verification threshold",
    )

    ax.scatter(
        fraud["observation_index"],
        fraud["predicted_probability"],
        s=70,
        alpha=0.95,
        color="tab:red",
        edgecolors="black",
        linewidths=0.45,
        label="fraud below verification threshold",
    )

    ax.axhline(
        verification_threshold,
        linestyle="--",
        linewidth=1.5,
        color="tab:orange",
        label=f"verification threshold {verification_threshold:.4f}",
    )

    ax.set_title("Train OOF residual fraud probabilities below verification threshold")
    ax.set_xlabel("Observation index")
    ax.set_ylabel("Predicted fraud probability")
    ax.set_ylim(0, verification_threshold * 1.08)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.show()


def display_conf_matrix(conf_matrix):
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    if isinstance(conf_matrix, pd.DataFrame):
        conf_matrix = conf_matrix.to_numpy()

    _, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=conf_matrix,
        display_labels=["not_fraud", "fraud"],
    ).plot(ax=ax, cmap="Blues", values_format="d", colorbar=False)
    ax.set_title("Confusion matrix at selected threshold")
    plt.tight_layout()
    plt.show()


def display_multi_threshold_pies(multi_threshold_summary: pd.DataFrame):
    """Show fraud and non-fraud routing shares from a multi-threshold summary."""
    import matplotlib.pyplot as plt

    summary = multi_threshold_summary.iloc[0]

    def autopct_large_only(percent):
        return f"{percent:.2f}%" if percent >= 3 else ""

    _, axes = plt.subplots(1, 2, figsize=(12, 5))

    fraud_values = [
        summary["blocked_fraud_count"],
        summary["verification_fraud_count"],
        summary["missed_fraud_count"],
    ]
    fraud_total = sum(fraud_values)
    fraud_labels = [
        f"{label}: {int(value)} ({value / fraud_total * 100 if fraud_total else 0:.2f}%)"
        for label, value in zip(
            ["blocked fraud", "verification fraud", "missed fraud"],
            fraud_values,
        )
    ]
    fraud_wedges = axes[0].pie(
        fraud_values,
        labels=None,
        autopct=autopct_large_only,
        pctdistance=0.75,
        startangle=90,
    )[0]
    axes[0].set_title("Actual fraud distribution")
    axes[0].legend(
        fraud_wedges,
        fraud_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )

    not_fraud_values = [
        summary["blocked_not_fraud_count"],
        summary["verification_not_fraud_count"],
        summary["approved_not_fraud_count"],
    ]
    not_fraud_total = sum(not_fraud_values)
    not_fraud_labels = [
        f"{label}: {int(value)} ({value / not_fraud_total * 100 if not_fraud_total else 0:.2f}%)"
        for label, value in zip(
            ["blocked not fraud", "verification not fraud", "approved not fraud"],
            not_fraud_values,
        )
    ]
    not_fraud_wedges = axes[1].pie(
        not_fraud_values,
        labels=None,
        autopct=autopct_large_only,
        pctdistance=0.75,
        startangle=90,
    )[0]
    axes[1].set_title("Actual not fraud distribution")
    axes[1].legend(
        not_fraud_wedges,
        not_fraud_labels,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
    )

    plt.tight_layout()
    plt.show()


def display_pr_auc(recall, precision, average_precision):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.plot(
        recall,
        precision,
        label=f"OOF AP = {average_precision:.4f}",
    )

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall curve")
    plt.xlim(0, 1)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.show()
