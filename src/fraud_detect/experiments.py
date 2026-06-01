"""Reusable feature-experiment flow for SMOTE-LightGBM experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Any

import numpy as np
import optuna
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from fraud_detect.config import (
    BLOCKED_THRESHOLD,
    SEED,
    SPLIT_SIZE,
)
from fraud_detect.data import make_train_test_split, split_features_target
from fraud_detect.evaluation import (
    display_conf_matrix,
    display_multi_threshold_pies,
    evaluate_proba_at_threshold,
    make_multi_threshold_summary,
    make_stratified_cv,
)
from fraud_detect.leakage import remove_train_rows_duplicated_in_test
from fraud_detect.neural_network import BASELINE_MLP_PARAMS, make_mlp_params, suggest_mlp_params


FeatureFunction = Callable[[pd.DataFrame], pd.DataFrame]

DEFAULT_SMOTE_VARIANTS: list[dict[str, Any]] = [
    {"name": "smote_0.003_k2", "sampling_strategy": 0.003, "k_neighbors": 2},
    {"name": "smote_0.005_k2", "sampling_strategy": 0.005, "k_neighbors": 2},
    {"name": "smote_0.010_k2", "sampling_strategy": 0.010, "k_neighbors": 2},
    {"name": "smote_0.020_k3", "sampling_strategy": 0.020, "k_neighbors": 3},
    {"name": "smote_0.050_k3", "sampling_strategy": 0.050, "k_neighbors": 3},
    {"name": "smote_0.100_k5", "sampling_strategy": 0.100, "k_neighbors": 5},
]


@dataclass
class FeatureExperimentResult:
    """Container for one completed feature experiment."""

    name: str
    best_params: dict[str, Any]
    best_smote_params: dict[str, Any]
    smote_search_results: pd.DataFrame
    study: optuna.Study
    fitted_model: BaseEstimator
    feature_importance: pd.DataFrame
    oof_proba: np.ndarray
    test_proba: np.ndarray
    y_train: pd.Series
    y_test: pd.Series
    train_report: pd.DataFrame
    train_confusion_matrix: pd.DataFrame
    train_routing_summary: pd.DataFrame
    test_report: pd.DataFrame
    test_confusion_matrix: pd.DataFrame
    test_routing_summary: pd.DataFrame
    business_thresholds: pd.DataFrame
    selected_threshold: pd.Series
    verification_threshold: float
    min_fraud_recall: float
    max_false_positive_share: float
    removed_train_duplicates: int


def suggest_lightgbm_params(trial: optuna.Trial) -> dict[str, Any]:
    """Suggest the LightGBM search space used by the tuning notebooks."""
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 16, 96),
        "max_depth": trial.suggest_int("max_depth", 4, 9),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 200),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.75, 0.90),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.82, 0.93),
        "bagging_freq": trial.suggest_int("bagging_freq", 1, 5),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-4, 10.0, log=True),
        "lambda_l1": trial.suggest_float("lambda_l1", 1e-4, 10.0, log=True),
    }


def prepare_feature_experiment_data(
    df: pd.DataFrame,
    add_features: FeatureFunction,
    test_size: float = SPLIT_SIZE,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, int]:
    """Apply feature engineering, split data, and remove duplicate train/test leakage."""
    X, y = split_features_target(df)
    X = add_features(X.copy())
    X_train, X_test, y_train, y_test = make_train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    X_train, y_train, removed_train_duplicates = remove_train_rows_duplicated_in_test(
        X_train,
        y_train,
        X_test,
    )
    return X_train, X_test, y_train, y_test, removed_train_duplicates


def make_smote_lightgbm_pipeline(
    model_params: dict[str, Any],
    smote_params: dict[str, Any],
    random_state: int = SEED,
) -> ImbPipeline:
    """Build a SMOTE-LightGBM pipeline for one experiment run."""
    from lightgbm import LGBMClassifier

    lightgbm_params = {
        "class_weight": None,
        "n_jobs": -1,
        "random_state": random_state,
        "verbose": -1,
    }
    lightgbm_params.update(model_params)

    sampling_params = smote_params.copy()
    sampling_params["random_state"] = random_state

    return ImbPipeline(
        [
            ("smote", SMOTE(**sampling_params)),
            ("model", LGBMClassifier(**lightgbm_params)),
        ]
    )


def make_scaled_preprocessor(feature_columns: list[str]) -> ColumnTransformer:
    """Scale all feature columns before fitting a neural network."""
    return ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), feature_columns),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_smote_mlp_pipeline(
    feature_columns: list[str],
    model_params: dict[str, Any],
    smote_params: dict[str, Any],
    random_state: int = SEED,
) -> ImbPipeline:
    """Build a scaled SMOTE-MLP pipeline for one neural-network experiment run."""
    from sklearn.neural_network import MLPClassifier

    mlp_params = model_params.copy()
    mlp_params["random_state"] = random_state

    sampling_params = smote_params.copy()
    sampling_params["random_state"] = random_state

    return ImbPipeline(
        [
            ("preprocess", make_scaled_preprocessor(feature_columns)),
            ("smote", SMOTE(**sampling_params)),
            ("model", MLPClassifier(**mlp_params)),
        ]
    )


def cross_validate_smote_lightgbm(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    model_params: dict[str, Any],
    smote_params: dict[str, Any],
    random_state: int = SEED,
) -> tuple[float, float, float, float, np.ndarray]:
    """Fit folds, return AP metrics and OOF probabilities."""
    from lightgbm import early_stopping, log_evaluation

    oof_proba = np.zeros(len(y))
    train_scores: list[float] = []
    valid_scores: list[float] = []

    for train_idx, valid_idx in cv.split(X, y):
        X_tr = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_tr = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model = make_smote_lightgbm_pipeline(
            model_params=model_params,
            smote_params=smote_params,
            random_state=random_state,
        )
        model.fit(
            X_tr,
            y_tr,
            model__eval_set=[(X_valid, y_valid)],
            model__eval_metric="aucpr",
            model__callbacks=[
                early_stopping(100, verbose=False),
                log_evaluation(period=0),
            ],
        )

        train_proba = model.predict_proba(X_tr)[:, 1]
        valid_proba = model.predict_proba(X_valid)[:, 1]
        oof_proba[valid_idx] = valid_proba

        train_scores.append(average_precision_score(y_tr, train_proba))
        valid_scores.append(average_precision_score(y_valid, valid_proba))

    mean_train = float(np.mean(train_scores))
    mean_valid = float(np.mean(valid_scores))
    std_valid = float(np.std(valid_scores))
    gap = mean_train - mean_valid
    return mean_train, mean_valid, std_valid, gap, oof_proba


def cross_validate_smote_mlp(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    model_params: dict[str, Any],
    smote_params: dict[str, Any],
    random_state: int = SEED,
) -> tuple[float, float, float, float, np.ndarray]:
    """Fit SMOTE-MLP folds, return AP metrics and OOF probabilities."""
    oof_proba = np.zeros(len(y))
    train_scores: list[float] = []
    valid_scores: list[float] = []
    feature_columns = X.columns.tolist()

    for train_idx, valid_idx in cv.split(X, y):
        X_tr = X.iloc[train_idx]
        X_valid = X.iloc[valid_idx]
        y_tr = y.iloc[train_idx]
        y_valid = y.iloc[valid_idx]

        model = make_smote_mlp_pipeline(
            feature_columns=feature_columns,
            model_params=model_params,
            smote_params=smote_params,
            random_state=random_state,
        )
        model.fit(X_tr, y_tr)

        train_proba = model.predict_proba(X_tr)[:, 1]
        valid_proba = model.predict_proba(X_valid)[:, 1]
        oof_proba[valid_idx] = valid_proba

        train_scores.append(average_precision_score(y_tr, train_proba))
        valid_scores.append(average_precision_score(y_valid, valid_proba))

    mean_train = float(np.mean(train_scores))
    mean_valid = float(np.mean(valid_scores))
    std_valid = float(np.std(valid_scores))
    gap = mean_train - mean_valid
    return mean_train, mean_valid, std_valid, gap, oof_proba


def search_smote_params(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    smote_variants: list[dict[str, Any]] | None = None,
    top_n: int = 3,
    random_state: int = SEED,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate SMOTE candidates and return the top parameter sets."""
    smote_variants = smote_variants or DEFAULT_SMOTE_VARIANTS
    rows: list[dict[str, Any]] = []

    for variant in smote_variants:
        smote_params = {
            "sampling_strategy": variant["sampling_strategy"],
            "k_neighbors": variant["k_neighbors"],
        }
        mean_train, mean_valid, std_valid, gap, _ = cross_validate_smote_lightgbm(
            X=X,
            y=y,
            cv=cv,
            model_params={},
            smote_params=smote_params,
            random_state=random_state,
        )
        rows.append(
            {
                "model": variant["name"],
                "sampling_strategy": variant["sampling_strategy"],
                "k_neighbors": variant["k_neighbors"],
                "mean_train_ap": mean_train,
                "mean_valid_ap": mean_valid,
                "std_valid_ap": std_valid,
                "gap": gap,
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values(["mean_valid_ap", "gap"], ascending=[False, True])
        .reset_index(drop=True)
    )
    best_smote_params = (
        results
        .head(top_n)[["sampling_strategy", "k_neighbors"]]
        .to_dict("records")
    )
    return results, best_smote_params # type: ignore


def search_smote_params_for_mlp(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    smote_variants: list[dict[str, Any]] | None = None,
    top_n: int = 3,
    random_state: int = SEED,
    model_params: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Evaluate SMOTE candidates for the baseline MLP and return the top parameter sets."""
    smote_variants = smote_variants or DEFAULT_SMOTE_VARIANTS
    model_params = model_params or BASELINE_MLP_PARAMS
    rows: list[dict[str, Any]] = []

    for variant in smote_variants:
        smote_params = {
            "sampling_strategy": variant["sampling_strategy"],
            "k_neighbors": variant["k_neighbors"],
        }
        mean_train, mean_valid, std_valid, gap, _ = cross_validate_smote_mlp(
            X=X,
            y=y,
            cv=cv,
            model_params=model_params,
            smote_params=smote_params,
            random_state=random_state,
        )
        rows.append(
            {
                "model": variant["name"],
                "sampling_strategy": variant["sampling_strategy"],
                "k_neighbors": variant["k_neighbors"],
                "mean_train_ap": mean_train,
                "mean_valid_ap": mean_valid,
                "std_valid_ap": std_valid,
                "gap": gap,
            }
        )

    results = (
        pd.DataFrame(rows)
        .sort_values(["mean_valid_ap", "gap"], ascending=[False, True])
        .reset_index(drop=True)
    )
    best_smote_params = (
        results
        .head(top_n)[["sampling_strategy", "k_neighbors"]]
        .to_dict("records")
    )
    return results, best_smote_params


def tune_lightgbm_with_smote(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    smote_params: list[dict[str, Any]],
    n_trials: int = 10,
    random_state: int = SEED,
    show_progress_bar: bool = True,
) -> tuple[optuna.Study, dict[str, Any], dict[str, Any]]:
    """Tune LightGBM params while Optuna also chooses among SMOTE parameter sets."""

    def objective(trial: optuna.Trial) -> float:
        model_params = suggest_lightgbm_params(trial)
        smote_params_idx = trial.suggest_categorical(
            "smote_params_idx",
            list(range(len(smote_params))),
        )
        selected_smote_params = smote_params[smote_params_idx]

        mean_train, mean_valid, std_valid, gap, _ = cross_validate_smote_lightgbm(
            X=X,
            y=y,
            cv=cv,
            model_params=model_params,
            smote_params=selected_smote_params,
            random_state=random_state,
        )

        trial.set_user_attr("mean_train_ap", mean_train)
        trial.set_user_attr("mean_valid_ap", mean_valid)
        trial.set_user_attr("std_valid_ap", std_valid)
        trial.set_user_attr("gap", gap)
        trial.set_user_attr("smote_params", selected_smote_params)
        return mean_valid

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress_bar)

    best_params = study.best_params.copy()
    best_smote_params = smote_params[best_params.pop("smote_params_idx")]
    return study, make_mlp_params(best_params), best_smote_params


def tune_mlp_with_smote(
    X: pd.DataFrame,
    y: pd.Series,
    cv: StratifiedKFold,
    smote_params: list[dict[str, Any]],
    n_trials: int = 10,
    random_state: int = SEED,
    show_progress_bar: bool = True,
) -> tuple[optuna.Study, dict[str, Any], dict[str, Any]]:
    """Tune MLP params while Optuna also chooses among SMOTE parameter sets."""

    def objective(trial: optuna.Trial) -> float:
        model_params = suggest_mlp_params(trial)
        smote_params_idx = trial.suggest_categorical(
            "smote_params_idx",
            list(range(len(smote_params))),
        )
        selected_smote_params = smote_params[smote_params_idx]

        _, mean_valid, std_valid, gap, _ = cross_validate_smote_mlp(
            X=X,
            y=y,
            cv=cv,
            model_params=model_params,
            smote_params=selected_smote_params,
            random_state=random_state,
        )

        trial.set_user_attr("mean_valid_ap", mean_valid)
        trial.set_user_attr("std_valid_ap", std_valid)
        trial.set_user_attr("gap", gap)
        trial.set_user_attr("smote_params", selected_smote_params)
        return mean_valid

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=show_progress_bar)

    best_params = study.best_params.copy()
    best_smote_params = smote_params[best_params.pop("smote_params_idx")]
    return study, make_mlp_params(best_params), best_smote_params


def fit_feature_importance(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Fit a model and return LightGBM feature importance."""
    fitted_model = model.fit(X_train, y_train)
    return (
        pd.DataFrame(
            {
                "feature": X_train.columns,
                "importance": fitted_model.named_steps["model"].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def find_business_verification_threshold(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    min_fraud_recall: float = 0.90,
    max_false_positive_share: float = 0.02,
) -> tuple[float, pd.Series, pd.DataFrame]:
    """Find the best verification threshold that satisfies the business goal."""
    threshold_search_df = (
        pd.DataFrame(
            {
                "threshold": proba,
                "actual_class": y_true,
            }
        )
        .sort_values("threshold", ascending=False)
        .reset_index(drop=True)
    )
    threshold_search_df["is_fraud"] = threshold_search_df["actual_class"] == 1
    threshold_search_df["is_not_fraud"] = threshold_search_df["actual_class"] == 0
    threshold_search_df["true_positive_count"] = threshold_search_df["is_fraud"].cumsum()
    threshold_search_df["false_positive_count"] = threshold_search_df["is_not_fraud"].cumsum()
    threshold_search_df["flagged_transaction_count"] = range(1, len(threshold_search_df) + 1)

    fraud_count = threshold_search_df["is_fraud"].sum()
    total_count = len(threshold_search_df)

    business_thresholds = (
        threshold_search_df
        .groupby("threshold", as_index=False)
        .tail(1)
        .assign(
            fraud_recall=lambda df: df["true_positive_count"] / fraud_count,
            false_positive_share=lambda df: df["false_positive_count"] / total_count,
            flagged_transaction_share=lambda df: df["flagged_transaction_count"] / total_count,
        )
        [
            [
                "threshold",
                "fraud_recall",
                "false_positive_share",
                "true_positive_count",
                "false_positive_count",
                "flagged_transaction_count",
                "flagged_transaction_share",
            ]
        ]
        .reset_index(drop=True)
    )
    valid_thresholds = business_thresholds[
        (business_thresholds["fraud_recall"] >= min_fraud_recall)
        & (business_thresholds["false_positive_share"] <= max_false_positive_share)
    ]

    if valid_thresholds.empty:
        raise ValueError(
            "No threshold satisfies the business goal: "
            f"recall >= {min_fraud_recall:.0%} and "
            f"false positives <= {max_false_positive_share:.0%} of all transactions."
        )

    selected_threshold = (
        valid_thresholds
        .sort_values(["fraud_recall", "false_positive_share"], ascending=[False, True])
        .iloc[0]
    )
    return float(selected_threshold["threshold"]), selected_threshold, business_thresholds


def select_business_verification_threshold(
    y_true: pd.Series | np.ndarray,
    proba: np.ndarray,
    min_fraud_recall: float = 0.90,
    max_false_positive_share: float = 0.02,
) -> tuple[float, pd.Series, pd.DataFrame]:
    """Return a business threshold, falling back to the closest feasible option."""
    try:
        return find_business_verification_threshold(
            y_true=y_true,
            proba=proba,
            min_fraud_recall=min_fraud_recall,
            max_false_positive_share=max_false_positive_share,
        )
    except ValueError:
        threshold_search_df = (
            pd.DataFrame({"threshold": proba, "actual_class": y_true})
            .sort_values("threshold", ascending=False)
            .reset_index(drop=True)
        )
        threshold_search_df["is_fraud"] = threshold_search_df["actual_class"] == 1
        threshold_search_df["is_not_fraud"] = threshold_search_df["actual_class"] == 0
        threshold_search_df["true_positive_count"] = threshold_search_df["is_fraud"].cumsum()
        threshold_search_df["false_positive_count"] = threshold_search_df["is_not_fraud"].cumsum()
        threshold_search_df["flagged_transaction_count"] = range(1, len(threshold_search_df) + 1)

        fraud_count = threshold_search_df["is_fraud"].sum()
        total_count = len(threshold_search_df)
        business_thresholds = (
            threshold_search_df.groupby("threshold", as_index=False).tail(1).assign(
                fraud_recall=lambda df: df["true_positive_count"] / fraud_count,
                false_positive_share=lambda df: df["false_positive_count"] / total_count,
                flagged_transaction_share=lambda df: df["flagged_transaction_count"] / total_count,
            )[
                [
                    "threshold",
                    "fraud_recall",
                    "false_positive_share",
                    "true_positive_count",
                    "false_positive_count",
                    "flagged_transaction_count",
                    "flagged_transaction_share",
                ]
            ]
        )

        candidates = business_thresholds.query(
            "fraud_recall >= @min_fraud_recall and false_positive_share <= @max_false_positive_share"
        )
        if candidates.empty:
            candidates = business_thresholds.query(
                "false_positive_share <= @max_false_positive_share"
            )
        if candidates.empty:
            candidates = business_thresholds

        selected_threshold = candidates.sort_values(
            ["fraud_recall", "false_positive_share"],
            ascending=[False, True],
        ).iloc[0]
        return float(selected_threshold["threshold"]), selected_threshold, business_thresholds


def run_feature_experiment(
    name: str,
    df: pd.DataFrame,
    add_features: FeatureFunction,
    n_trials: int = 10,
    min_fraud_recall: float = 0.90,
    max_false_positive_share: float = 0.02,
    blocked_threshold: float = BLOCKED_THRESHOLD,
    smote_variants: list[dict[str, Any]] | None = None,
    smote_top_n: int = 3,
    random_state: int = SEED,
    show_progress_bar: bool = True,
) -> FeatureExperimentResult:
    """Run the full reusable flow for one feature set."""
    X_train, X_test, y_train, y_test, removed_train_duplicates = prepare_feature_experiment_data(
        df=df,
        add_features=add_features,
        random_state=random_state,
    )
    cv = make_stratified_cv(random_state=random_state)

    smote_search_results, top_smote_params = search_smote_params(
        X=X_train,
        y=y_train,
        cv=cv,
        smote_variants=smote_variants,
        top_n=smote_top_n,
        random_state=random_state,
    )
    study, best_params, best_smote_params = tune_lightgbm_with_smote(
        X=X_train,
        y=y_train,
        cv=cv,
        smote_params=top_smote_params,
        n_trials=n_trials,
        random_state=random_state,
        show_progress_bar=show_progress_bar,
    )

    _, _, _, _, oof_proba = cross_validate_smote_lightgbm(
        X=X_train,
        y=y_train,
        cv=cv,
        model_params=best_params,
        smote_params=best_smote_params,
        random_state=random_state,
    )
    verification_threshold, selected_threshold, business_thresholds = (
        select_business_verification_threshold(
            y_true=y_train,
            proba=oof_proba,
            min_fraud_recall=min_fraud_recall,
            max_false_positive_share=max_false_positive_share,
        )
    )

    train_report, train_confusion_matrix = evaluate_proba_at_threshold(
        y_true=y_train,
        proba=oof_proba,
        threshold=verification_threshold,
        model_name=name,
    )
    train_routing_summary = make_multi_threshold_summary(
        y_true=y_train,
        proba=oof_proba,
        verification_threshold=verification_threshold,
        blocked_threshold=blocked_threshold,
    ).assign(model=name, split="train_oof", removed_train_duplicates=removed_train_duplicates)

    fitted_model = make_smote_lightgbm_pipeline(
        model_params=best_params,
        smote_params=best_smote_params,
        random_state=random_state,
    ).fit(X_train, y_train)
    feature_importance = (
        pd.DataFrame(
            {
                "feature": X_train.columns,
                "importance": fitted_model.named_steps["model"].feature_importances_,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    test_proba = fitted_model.predict_proba(X_test)[:, 1]
    test_report, test_confusion_matrix = evaluate_proba_at_threshold(
        y_true=y_test,
        proba=test_proba,
        threshold=verification_threshold,
        model_name=name,
    )
    test_routing_summary = make_multi_threshold_summary(
        y_true=y_test,
        proba=test_proba,
        verification_threshold=verification_threshold,
        blocked_threshold=blocked_threshold,
    ).assign(model=name, split="test", removed_train_duplicates=removed_train_duplicates)

    return FeatureExperimentResult(
        name=name,
        best_params=best_params,
        best_smote_params=best_smote_params,
        smote_search_results=smote_search_results,
        study=study,
        fitted_model=fitted_model,
        feature_importance=feature_importance,
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_train=y_train,
        y_test=y_test,
        train_report=train_report,
        train_confusion_matrix=train_confusion_matrix,
        train_routing_summary=train_routing_summary,
        test_report=test_report,
        test_confusion_matrix=test_confusion_matrix,
        test_routing_summary=test_routing_summary,
        business_thresholds=business_thresholds,
        selected_threshold=selected_threshold,
        verification_threshold=verification_threshold,
        min_fraud_recall=min_fraud_recall,
        max_false_positive_share=max_false_positive_share,
        removed_train_duplicates=removed_train_duplicates,
    )


def run_neural_network_experiment(
    name: str,
    df: pd.DataFrame,
    add_features: FeatureFunction,
    n_trials: int = 10,
    min_fraud_recall: float = 0.90,
    max_false_positive_share: float = 0.02,
    blocked_threshold: float = BLOCKED_THRESHOLD,
    smote_variants: list[dict[str, Any]] | None = None,
    smote_top_n: int = 3,
    random_state: int = SEED,
    show_progress_bar: bool = True,
) -> FeatureExperimentResult:
    """Run the reusable SMOTE-MLP flow for one feature set."""
    X_train, X_test, y_train, y_test, removed_train_duplicates = prepare_feature_experiment_data(
        df=df,
        add_features=add_features,
        random_state=random_state,
    )
    cv = make_stratified_cv(random_state=random_state)

    smote_search_results, top_smote_params = search_smote_params_for_mlp(
        X=X_train,
        y=y_train,
        cv=cv,
        smote_variants=smote_variants,
        top_n=smote_top_n,
        random_state=random_state,
    )
    study, best_params, best_smote_params = tune_mlp_with_smote(
        X=X_train,
        y=y_train,
        cv=cv,
        smote_params=top_smote_params,
        n_trials=n_trials,
        random_state=random_state,
        show_progress_bar=show_progress_bar,
    )

    _, _, _, _, oof_proba = cross_validate_smote_mlp(
        X=X_train,
        y=y_train,
        cv=cv,
        model_params=best_params,
        smote_params=best_smote_params,
        random_state=random_state,
    )
    verification_threshold, selected_threshold, business_thresholds = (
        select_business_verification_threshold(
            y_true=y_train,
            proba=oof_proba,
            min_fraud_recall=min_fraud_recall,
            max_false_positive_share=max_false_positive_share,
        )
    )

    train_report, train_confusion_matrix = evaluate_proba_at_threshold(
        y_true=y_train,
        proba=oof_proba,
        threshold=verification_threshold,
        model_name=name,
    )
    train_routing_summary = make_multi_threshold_summary(
        y_true=y_train,
        proba=oof_proba,
        verification_threshold=verification_threshold,
        blocked_threshold=blocked_threshold,
    ).assign(model=name, split="train_oof", removed_train_duplicates=removed_train_duplicates)

    fitted_model = make_smote_mlp_pipeline(
        feature_columns=X_train.columns.tolist(),
        model_params=best_params,
        smote_params=best_smote_params,
        random_state=random_state,
    ).fit(X_train, y_train)

    test_proba = fitted_model.predict_proba(X_test)[:, 1]
    test_report, test_confusion_matrix = evaluate_proba_at_threshold(
        y_true=y_test,
        proba=test_proba,
        threshold=verification_threshold,
        model_name=name,
    )
    test_routing_summary = make_multi_threshold_summary(
        y_true=y_test,
        proba=test_proba,
        verification_threshold=verification_threshold,
        blocked_threshold=blocked_threshold,
    ).assign(model=name, split="test", removed_train_duplicates=removed_train_duplicates)

    return FeatureExperimentResult(
        name=name,
        best_params=best_params,
        best_smote_params=best_smote_params,
        smote_search_results=smote_search_results,
        study=study,
        fitted_model=fitted_model,
        feature_importance=pd.DataFrame(columns=["feature", "importance"]),
        oof_proba=oof_proba,
        test_proba=test_proba,
        y_train=y_train,
        y_test=y_test,
        train_report=train_report,
        train_confusion_matrix=train_confusion_matrix,
        train_routing_summary=train_routing_summary,
        test_report=test_report,
        test_confusion_matrix=test_confusion_matrix,
        test_routing_summary=test_routing_summary,
        business_thresholds=business_thresholds,
        selected_threshold=selected_threshold,
        verification_threshold=verification_threshold,
        min_fraud_recall=min_fraud_recall,
        max_false_positive_share=max_false_positive_share,
        removed_train_duplicates=removed_train_duplicates,
    )


def display_feature_experiment_result(
    result: FeatureExperimentResult,
    top_features: int = 35,
) -> None:
    """Display reports, confusion matrices, pies, and feature importance for a result."""
    from IPython.display import display

    display(result.smote_search_results)
    display(result.selected_threshold.to_frame().T)
    display(result.train_report)
    display(result.train_routing_summary)
    display(result.train_confusion_matrix)
    display_conf_matrix(result.train_confusion_matrix)
    display_multi_threshold_pies(result.train_routing_summary)
    display(result.test_report)
    display(result.test_routing_summary)
    display(result.test_confusion_matrix)
    display_conf_matrix(result.test_confusion_matrix)
    display_multi_threshold_pies(result.test_routing_summary)
    display(result.feature_importance.head(top_features))


def compare_feature_experiments(results: list[FeatureExperimentResult]) -> pd.DataFrame:
    """Build a compact comparison table for multiple feature experiments."""
    columns = [
        "model",
        "train_average_precision",
        "test_average_precision",
        "verification_threshold",
        "min_fraud_recall",
        "max_false_positive_share",
        "train_false_positive_share",
        "test_false_positive_share",
        "train_meets_business_goal",
        "test_meets_business_goal",
        "train_missed_fraud_count",
        "test_missed_fraud_count",
        "train_verification_not_fraud_count",
        "test_verification_not_fraud_count",
        "train_detected_fraud_percent",
        "test_detected_fraud_percent",
        "removed_train_duplicates",
        "best_smote_params",
    ]
    rows: list[dict[str, Any]] = []

    for result in results:
        train_route = result.train_routing_summary.iloc[0]
        test_route = result.test_routing_summary.iloc[0]
        train_report = result.train_report.iloc[0]
        test_report = result.test_report.iloc[0]
        min_fraud_recall = getattr(result, "min_fraud_recall", 0.90)
        max_false_positive_share = getattr(result, "max_false_positive_share", 0.02)
        verification_threshold = getattr(
            result,
            "verification_threshold",
            train_route["verification_threshold"],
        )
        train_total_count = train_route["actual_fraud_count"] + train_route["actual_not_fraud_count"]
        test_total_count = test_route["actual_fraud_count"] + test_route["actual_not_fraud_count"]
        train_false_positive_count = (
            train_route["blocked_not_fraud_count"]
            + train_route["verification_not_fraud_count"]
        )
        test_false_positive_count = (
            test_route["blocked_not_fraud_count"]
            + test_route["verification_not_fraud_count"]
        )
        train_false_positive_share = train_false_positive_count / train_total_count
        test_false_positive_share = test_false_positive_count / test_total_count

        rows.append(
            {
                "model": result.name,
                "train_average_precision": train_report["average_precision"],
                "test_average_precision": test_report["average_precision"],
                "verification_threshold": verification_threshold,
                "min_fraud_recall": min_fraud_recall,
                "max_false_positive_share": max_false_positive_share,
                "train_false_positive_share": train_false_positive_share,
                "test_false_positive_share": test_false_positive_share,
                "train_meets_business_goal": (
                    train_route["total_detected_fraud_percent"] >= min_fraud_recall * 100
                    and train_false_positive_share <= max_false_positive_share
                ),
                "test_meets_business_goal": (
                    test_route["total_detected_fraud_percent"] >= min_fraud_recall * 100
                    and test_false_positive_share <= max_false_positive_share
                ),
                "train_missed_fraud_count": train_route["missed_fraud_count"],
                "test_missed_fraud_count": test_route["missed_fraud_count"],
                "train_verification_not_fraud_count": train_route[
                    "verification_not_fraud_count"
                ],
                "test_verification_not_fraud_count": test_route[
                    "verification_not_fraud_count"
                ],
                "train_detected_fraud_percent": train_route["total_detected_fraud_percent"],
                "test_detected_fraud_percent": test_route["total_detected_fraud_percent"],
                "removed_train_duplicates": result.removed_train_duplicates,
                "best_smote_params": result.best_smote_params,
            }
        )

    comparison = pd.DataFrame(rows, columns=columns)
    if comparison.empty:
        return comparison

    return comparison.sort_values(
        ["test_missed_fraud_count", "test_verification_not_fraud_count", "test_average_precision"],
        ascending=[True, True, False],
    ).reset_index(drop=True)
