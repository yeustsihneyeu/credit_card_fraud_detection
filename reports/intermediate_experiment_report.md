# Intermediate Experiment Report

## Goal

The goal of the project is to build a fraud detection workflow for credit card transactions.

The current business goal is:

- detect at least 90% of fraud transactions;
- send no more than 1% of all transactions to additional verification.

## Current Workflow

The work is split into several notebooks:

- `01_eda.ipynb`: data analysis and modeling plan.
- `02_baseline.ipynb`: baseline models.
- `03_hyperparams_tuning.ipynb`: LightGBM tuning.
- `04_threshold_tunung.ipynb`: threshold policy analysis.
- `05_error_analysing.ipynb`: next notebook for error analysis.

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

## 3. Hyperparameter Tuning

The tuning notebook focused on LightGBM.

What was done:

- Optuna was used for hyperparameter search.
- The model was evaluated with stratified cross-validation.
- The tuned model was fitted on the cleaned train data.
- Model artifact and OOF probabilities were saved for later use.

Saved artifacts:

- `artifacts/models/lightgbm_tuned.joblib`
- `artifacts/models/lightgbm_tuned_oof_proba.joblib`

Result:

- The tuned LightGBM model became the main model for threshold analysis.
- OOF probabilities were used to study threshold behavior without train-row self-prediction.

## 4. Threshold Policy Experiment

The threshold notebook tested a two-threshold policy.

Policy:

- `blocked_threshold = 0.85`
- `verification_threshold = 0.002`

Routing logic:

- score `>= 0.85`: block transaction;
- score `>= 0.002` and `< 0.85`: send to verification;
- score `< 0.002`: approve transaction.

OOF train result:

- detected fraud: `335 / 382`
- fraud detection rate: `87.70%`
- blocked fraud: `308`
- verification fraud: `27`
- missed fraud: `47`
- blocked non-fraud: `26`
- verification non-fraud: `759`

Holdout test result:

- detected fraud: `88 / 98`
- fraud detection rate: `89.80%`
- blocked fraud: `82`
- verification fraud: `6`
- missed fraud: `10`
- blocked non-fraud: `8`
- verification non-fraud: `209`

Interpretation:

- The policy is close to the 90% fraud detection goal on the test split.
- It is slightly below the goal: `89.80%` instead of `90%`.
- The verification load must be checked against the 1% limit.
- The policy catches most fraud with few automatic false blocks.

## 5. Fraud Coverage Comparison Across Experiments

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
| Tuned LightGBM two-threshold policy | OOF train | Block `>= 0.85`, verify `>= 0.002` and `< 0.85` | 382 | 335 | 47 | 87.70% |
| Tuned LightGBM two-threshold policy | Holdout test | Block `>= 0.85`, verify `>= 0.002` and `< 0.85` | 98 | 88 | 10 | 89.80% |

Main comparison:

- Single-feature EDA rules already cover many fraud transactions, but they are too noisy and are not enough as standalone policies.
- Model tuning improves binary-threshold fraud coverage on the holdout test split from `81 / 98` to `83 / 98`.
- The two-threshold policy gives the best current holdout fraud coverage: `88 / 98`, leaving `10` fraud transactions approved.
- The remaining gap to the business target is small: one more detected fraud transaction on the holdout split would move coverage above `90%`.

## 6. Current Status

Current best model:

- tuned LightGBM.

Current selected policy:

- block high-risk transactions at `0.85`;
- verify medium-risk transactions from `0.002` to `0.85`;
- approve low-risk transactions below `0.002`.

Current result:

- test fraud detection is almost at the business target;
- some fraud transactions are still approved;
- these missed fraud cases need error analysis.

## 7. Next Step

The next step is error analysis for approved fraud transactions.

Focus:

- fraud transactions with score below `verification_threshold`;
- transactions that were approved by the current policy;
- comparison with detected fraud and non-fraud;
- special focus on `Time` and `Amount`.

Expected result:

- understand what types of fraud are still missed;
- decide if we need better features, a different threshold, or a separate model segment.

## Interim Conclusion

The project now has a working end-to-end fraud detection workflow:

- EDA;
- baseline modeling;
- LightGBM tuning;
- threshold policy analysis;
- saved model artifacts.

The current policy is close to the business goal but does not fully satisfy it yet.  
The most important next task is to analyze approved fraud transactions and understand why the model gives them low scores.
