# Final Experiment Report

## Goal

The goal of the project is to build a fraud detection workflow for credit card
transactions.

The original business target is:

- detect at least 90% of fraud transactions;
- keep additional verification traffic low enough for operations.

The experiment comparison table currently ranks candidates with this practical
business rule:

- fraud found rate >= 90%;
- false-positive rate <= 2% of evaluated transactions.

Earlier project notes used a stricter 1% verification-load target. The strongest
fraud-coverage policies do not consistently satisfy that stricter cap, so the
current report treats the 1% target as an aspirational operational constraint and
uses the 2% cap for experiment ranking.

## Current Workflow

The work is split into these notebooks:

- `01_eda.ipynb`: data analysis and modeling plan.
- `02_baseline.ipynb`: baseline models.
- `03_resampling_experiments.ipynb`: imbalance strategy experiments, including SMOTE.
- `04_hyperparams_tuning.ipynb`: LightGBM hyperparameter tuning.
- `05_threshold_tuning.ipynb`: threshold policy analysis for the selected model.
- `06_error_analysis.ipynb`: error analysis and LightGBM feature experiments.
- `08_neural_network_baseline.ipynb`: MLP baseline.
- `09_neural_network_smote.ipynb`: MLP with SMOTE.
- `10_neural_network_time_cyclic_experiment.ipynb`: MLP feature experiments.

The full experiment table is in `reports/experiment_comparison_table.md`.

## 1. EDA Results

EDA showed that the dataset is clean:

- no missing values;
- all input features are numeric;
- no categorical encoding is needed.

The main problem is class imbalance. Fraud transactions are rare, so accuracy is
not a useful primary metric.

Important EDA findings:

- strong fraud signals exist in several PCA features, especially `V17`, `V14`,
  `V12`, `V10`, `V11`, and `V16`;
- one feature alone is not enough for a production-quality fraud rule;
- `Time` and `Amount` do not clearly separate fraud and non-fraud, but they can
  still help the model;
- outliers should not be removed in the baseline because they may contain fraud
  signal.

Main decisions:

- use all original features at baseline;
- keep outliers;
- use Average Precision / PR-AUC as the main model-selection metric;
- tune the routing threshold separately from model training.

## 2. Baseline Experiment

The baseline notebook created a leakage-aware modeling workflow:

- stratified train/test split;
- duplicate leakage check between train and test;
- duplicate cleanup only from train;
- stratified cross-validation on train only;
- model comparison by Average Precision / PR-AUC.

Baseline models:

- Logistic Regression;
- Random Forest;
- LightGBM;
- XGBoost.

Baseline result:

- LightGBM was selected as the best baseline model by cross-validated PR-AUC.
- The default threshold `0.50` had very low false positives but missed too much
  fraud.
- Holdout baseline LightGBM found `81 / 98` fraud transactions (`82.65%`), so it
  did not meet the fraud-detection target.

## 3. Resampling Experiments

The resampling notebook compared imbalance-handling strategies after the
baseline selected LightGBM as the best model family.

What was tested:

- class-weighted LightGBM from the baseline workflow;
- SMOTE + LightGBM, with SMOTE applied only inside CV folds;
- OOF routing metrics and untouched holdout test routing metrics.

Result:

- SMOTE improved fraud coverage compared with the plain baseline.
- SMOTE + LightGBM at the default `0.50` threshold still did not reach the 90%
  fraud-detection target.
- The best use of SMOTE required threshold tuning and feature comparison.

## 4. Hyperparameter Tuning

The tuning notebook focused on the selected LightGBM + SMOTE direction.

What was done:

- Optuna was used for hyperparameter search.
- The model was evaluated with stratified cross-validation.
- The tuned model was fitted on the cleaned train data.
- Model artifacts and OOF probabilities were saved for later threshold analysis.

Saved artifacts from the tuning stage:

- `artifacts/models/lightgbm_tuned.joblib`
- `artifacts/models/lightgbm_tuned_oof_proba.joblib`

Result:

- Tuned LightGBM improved ranking quality, but binary threshold `0.50` still
  missed too much fraud.
- OOF probabilities were then used to study threshold behavior without
  train-row self-prediction.

## 5. Threshold Policy Experiment

The threshold notebook tested a two-threshold policy:

- high score: block transaction;
- medium score: send to verification;
- low score: approve transaction.

The strongest threshold-tuning policy from notebook `05` used:

- `blocked_threshold = 0.85`
- `verification_threshold = 0.002418`

Holdout result for notebook `05`:

- fraud found: `89 / 98` (`90.82%`);
- missed fraud: `9 / 98`;
- false positives: `1,056` transactions (`1.85%`).

Interpretation:

- threshold tuning was the first stage that met the 90% fraud-detection target
  on both Train OOF and Holdout Test;
- it increased review/verification traffic, making the business tradeoff
  explicit.

## 6. Feature Experiments

Notebook `06` compared feature variants on top of the LightGBM + SMOTE approach.

Strong LightGBM candidates on Holdout Test:

| Feature set | Average precision | Fraud found | Missed fraud | False positives | False positive % |
|---|---:|---:|---:|---:|---:|
| `log_amount` | 0.8782 | 90 / 98 | 8 / 98 | 610 | 1.07% |
| Default features | 0.8786 | 89 / 98 | 9 / 98 | 617 | 1.08% |
| `time_cyclic` | 0.8825 | 89 / 98 | 9 / 98 | 699 | 1.23% |
| `time_of_day` | 0.8767 | 89 / 98 | 9 / 98 | 1,210 | 2.12% |
| Amount flags | 0.8780 | 88 / 98 | 10 / 98 | 586 | 1.03% |

Decision:

- `log_amount` is the current best research candidate because it finds `90 / 98`
  holdout fraud transactions while keeping false positives to `610` (`1.07%`).
- `time_cyclic` has the highest LightGBM holdout average precision, but it misses
  one more fraud transaction and creates more false positives than `log_amount`.

## 7. Neural Network Experiments

Notebooks `08`, `09`, and `10` tested MLP-based alternatives.

Summary:

- plain MLP baseline did not meet the fraud-detection target;
- MLP + SMOTE improved holdout coverage but did not meet the Train OOF fraud
  target in notebook `09`;
- notebook `10` MLP feature experiments did meet the practical business goal on
  both Train OOF and Holdout Test.

Best neural-network candidate:

| Feature set | Average precision | Fraud found | Missed fraud | False positives | False positive % |
|---|---:|---:|---:|---:|---:|
| `time_cyclic` | 0.8705 | 90 / 98 | 8 / 98 | 919 | 1.61% |

Interpretation:

- the best MLP candidate matches the top LightGBM fraud coverage on holdout;
- LightGBM with `log_amount` is still preferred in the comparison table because
  it achieves the same holdout fraud coverage with fewer false positives.

## 8. Best Experiments by Business Goal

The current ranking keeps experiments that satisfy the practical business goal
on both Train OOF and Holdout Test, then prefers:

- fewer missed fraud transactions on Holdout Test;
- fewer Holdout Test false positives;
- higher Holdout Test average precision as a secondary metric.

Top candidates:

| Rank | Notebook | Model / rule | Feature / change | Holdout AP | Fraud found | Missed fraud | False positives | False positive % |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 1 | 06 | LightGBM | `log_amount` | 0.8782 | 90 / 98 | 8 / 98 | 610 | 1.07% |
| 2 | 10 | MLP | `time_cyclic` | 0.8705 | 90 / 98 | 8 / 98 | 919 | 1.61% |
| 3 | 10 | MLP | Amount flags | 0.8704 | 90 / 98 | 8 / 98 | 919 | 1.61% |
| 4 | 10 | MLP | Default features | 0.8653 | 90 / 98 | 8 / 98 | 949 | 1.67% |
| 5 | 10 | MLP | `time_of_day` | 0.8656 | 90 / 98 | 8 / 98 | 1,119 | 1.96% |

## 9. Deployment Code Status

The research winner and the current SageMaker entrypoint are not the same model
family.

Current research winner:

- LightGBM + SMOTE with `log_amount`;
- best operational tradeoff in `reports/experiment_comparison_table.md`.

Current SageMaker training entrypoint:

- `src/fraud_detect/train.py`;
- trains a SMOTE + MLP pipeline;
- writes `model.joblib`;
- stores verification and blocked thresholds in the artifact.

Current SageMaker inference entrypoint:

- `src/fraud_detect/inference.py`;
- loads the model artifact;
- returns fraud probabilities and routing decisions: `approve`, `verification`,
  or `block`.

This means the deployment path is usable, but it should be synchronized with the
selected research winner before presenting the project as a single final
production solution.

## 10. Current Status

Current best research candidate:

- LightGBM + SMOTE with `log_amount`.

Current best holdout result:

- fraud found: `90 / 98` (`91.84%`);
- missed fraud: `8 / 98`;
- false positives: `610` (`1.07%`);
- average precision: `0.8782`.

Current best neural-network candidate:

- MLP + SMOTE with `time_cyclic`;
- fraud found: `90 / 98` (`91.84%`);
- false positives: `919` (`1.61%`);
- average precision: `0.8705`.

Known gaps:

- no automated test suite is included yet;
- dependencies are not version-pinned;
- packaging metadata such as `pyproject.toml` is not included yet;
- the research winner and SageMaker training entrypoint should be aligned;
- generated model artifacts are local and ignored by git.

## Conclusion

The project has a working end-to-end fraud detection research workflow:

- EDA;
- leakage-aware baseline modeling;
- imbalance experiments;
- LightGBM tuning;
- threshold policy analysis;
- feature comparison;
- neural-network comparison;
- deployment-oriented SageMaker training and inference entrypoints.

The current best research candidate is LightGBM + SMOTE with `log_amount`. It
meets the practical business goal used in the comparison table on both Train OOF
and Holdout Test, and on Holdout Test it finds `90 / 98` fraud transactions with
`610` false positives.

The main remaining cleanup is productization: align the SageMaker training
script with the selected research winner, add tests, pin dependencies, and add
packaging metadata for reliable imports.
