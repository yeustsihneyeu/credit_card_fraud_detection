# Final Experiment Report

## Goal

The goal of the project is to build a fraud detection workflow for credit card transactions.

The current business goal is:

- detect at least 90% of fraud transactions;
- send no more than 1% of all transactions to additional verification.

The final selected configuration is:

- tuned SMOTE-LightGBM from `04_hyperparams_tuning.ipynb`;
- `time_cyclic` features from `06_error_analysis.ipynb`;
- two-threshold routing from `05_threshold_tuning.ipynb`.

## Current Workflow

The work is split into several notebooks:

- `01_eda.ipynb`: data analysis and modeling plan.
- `02_baseline.ipynb`: baseline models.
- `03_resampling_experiments.ipynb`: imbalance strategy experiments, including SMOTE.
- `04_hyperparams_tuning.ipynb`: tune the best modeling approach selected from previous experiments.
- `05_threshold_tuning.ipynb`: threshold policy analysis for the selected model.
- `06_error_analysis.ipynb`: error analysis for approved fraud under the selected policy.
- `07_final_model.ipynb`: freeze the final model, final features, and final test predictions.

## 1. EDA Results

EDA showed that the dataset is clean:

- no missing values;
- all input features are numeric;
- no categorical encoding is needed.

The main problem is class imbalance. Fraud transactions are very rare, so accuracy is not a good main metric.

Important EDA findings:

- Strong fraud signals exist in several PCA features, especially `V17`, `V14`, `V12`, `V10`, `V11`, and `V16`.
- One feature alone is not enough for a good fraud rule.
- `Time` and `Amount` do not clearly separate fraud and non-fraud, but they can still help the model.
- Outliers should not be removed in the baseline because they may contain fraud signal.

Main decision:

- use all original features;
- keep outliers;
- use `PR-AUC` as the main model selection metric;
- do threshold tuning separately from model training.

## 2. Baseline Experiment

The baseline notebook created a clean modeling workflow:

- stratified train/test split;
- duplicate leakage check between train and test;
- duplicate cleanup only from train;
- stratified cross-validation on train only;
- model comparison by `Average Precision / PR-AUC`.

Baseline models:

- Logistic Regression;
- Random Forest;
- LightGBM;
- XGBoost.

Baseline result:

- LightGBM was selected as the best baseline model by cross-validated `Average Precision / PR-AUC`.
- Threshold tuning was not done in the baseline notebook.
- The default threshold `0.50` was used only for baseline reporting.

## 3. Resampling Experiments

The resampling notebook compares imbalance-handling strategies after the baseline selected LightGBM as the best model family.

What is tested:

- class-weighted LightGBM from the baseline workflow;
- SMOTE + LightGBM, with SMOTE applied only inside CV folds;
- OOF routing metrics and untouched holdout test routing metrics.

Decision rule:

- Use the better resampling/class-weight strategy as the modeling approach for hyperparameter tuning.
- SMOTE + LightGBM was selected because it improved fraud coverage without changing the threshold policy structure.

## 4. Hyperparameter Tuning

The tuning notebook focuses on the modeling approach selected after baseline and resampling experiments.

What was done:

- Optuna was used for hyperparameter search.
- The model was evaluated with stratified cross-validation.
- The tuned model was fitted on the cleaned train data.
- Model artifact and OOF probabilities were saved for later use.

Saved artifacts:

- `artifacts/models/lightgbm_tuned.joblib`
- `artifacts/models/lightgbm_tuned_oof_proba.joblib`

Result:

- The tuned SMOTE-LightGBM model became the main model for threshold analysis.
- OOF probabilities were used to study threshold behavior without train-row self-prediction.
- The exact tuned pipeline was later reused in the final model notebook.

## 5. Threshold Policy Experiment

The threshold notebook tested a two-threshold policy, and the error-analysis notebook compared candidate feature sets on top of that policy.

Policy:

- `blocked_threshold = 0.85`
- `verification_threshold = 0.007713`

Routing logic:

- score `>= 0.85`: block transaction;
- score `>= 0.007713` and `< 0.85`: send to verification;
- score `< 0.007713`: approve transaction.

OOF train result:

- detected fraud: `345 / 382`
- fraud detection rate: `90.31%`
- blocked fraud: `305`
- verification fraud: `40`
- missed fraud: `37`
- blocked non-fraud: `29`
- verification non-fraud: `3137`

Holdout test result:

- detected fraud: `90 / 98`
- fraud detection rate: `91.84%`
- blocked fraud: `81`
- verification fraud: `9`
- missed fraud: `8`
- blocked non-fraud: `7`
- verification non-fraud: `1088`

Interpretation:

- The policy is above the 90% fraud detection goal on both OOF train (`90.31%`) and test (`91.84%`).
- The verification-only load is above the original 1% limit on both OOF train (`1.38%`) and holdout test (`1.93%`).
- The policy catches most fraud with few automatic false blocks.

## 6. Fraud Coverage Comparison Across Experiments

The table below compares how many actual fraud transactions are covered and missed at the main experiment stages.

Important note:

- EDA rows are diagnostic feature-rule checks on the full dataset, not validated model policies.
- Model rows use leakage-safe OOF train probabilities and the holdout test split.
- A fraud transaction is treated as covered when it is either predicted as fraud at the binary threshold or routed to `blocked` / `verification` in the two-threshold policy.

| Experiment stage | Evaluation data | Decision rule / policy | Total fraud | Covered fraud | Missed fraud | Fraud coverage |
|---|---|---|---:|---:|---:|---:|
| EDA: `V14` fraud-like range | Full dataset | Single feature tail range | 492 | 408 | 84 | 82.93% |
| EDA: top fraud-like ranges | Full dataset | Combined `V14`, `V10`, `V17`, `V12`, `V11`, `V16` ranges | 492 | 432 | 60 | 87.80% |
| Baseline LightGBM | OOF train | Binary threshold `0.50` | 382 | 310 | 72 | 81.15% |
| Baseline LightGBM | Holdout test | Binary threshold `0.50` | 98 | 81 | 17 | 82.65% |
| Tuned LightGBM | OOF train | Binary threshold `0.50` | 382 | 314 | 68 | 82.20% |
| Tuned LightGBM | Holdout test | Binary threshold `0.50` | 98 | 83 | 15 | 84.69% |
| Final SMOTE-LightGBM + `time_cyclic` | OOF train | Block `>= 0.85`, verify `>= 0.007713` and `< 0.85` | 382 | 345 | 37 | 90.31% |
| Final SMOTE-LightGBM + `time_cyclic` | Holdout test | Block `>= 0.85`, verify `>= 0.007713` and `< 0.85` | 98 | 90 | 8 | 91.84% |

Main comparison:

- Single-feature EDA rules already cover many fraud transactions, but they are too noisy and are not enough as standalone policies.
- Model tuning improves binary-threshold fraud coverage on the holdout test split from `81 / 98` to `83 / 98`.
- `time_cyclic` is the selected feature set because it matches the best fraud coverage while keeping the review load lighter than the other strong candidates.
- The final two-threshold policy gives the best current holdout fraud coverage: `90 / 98`, leaving `8` fraud transactions approved.
- The holdout split is above the 90% business target, and OOF train is also above it.
- `log_amount` has slightly higher average precision in the feature comparison, but it generates more review traffic, so it is not the preferred operational choice.

## 7. Current Status

Current best model:

- tuned SMOTE-LightGBM with `time_cyclic` features.

Current selected policy:

- block high-risk transactions at `0.85`;
- verify medium-risk transactions from `0.007713` to `0.85`;
- approve low-risk transactions below `0.007713`.

Current result:

- test fraud detection is above the business target;
- verification load is above the original 1% cap;
- final model and test predictions are saved in `artifacts/models/` by `07_final_model.ipynb`.

## 8. Final Model Artifacts

The final notebook freezes the model, the feature set, and the holdout predictions:

- `artifacts/models/lightgbm_final_time_cyclic.joblib`
- `artifacts/models/lightgbm_final_time_cyclic_test_predictions.joblib`

It is the canonical training and prediction entry point for the current solution.

Contents:

- fraud transactions with score below `verification_threshold`;
- transactions that were approved by the current policy;
- comparison with detected fraud and non-fraud;
- special focus on `Time` and `Amount`.

## Conclusion

The project now has a working end-to-end fraud detection workflow:

- EDA;
- baseline modeling;
- LightGBM tuning;
- threshold policy analysis;
- feature selection on top of the tuned model;
- final model and final predictions;
- saved model artifacts.

The final configuration reaches the fraud-detection goal on both OOF train and holdout test, but it does so with verification load above the original 1% target. The business tradeoff is now explicit and reproducible in `07_final_model.ipynb`.
