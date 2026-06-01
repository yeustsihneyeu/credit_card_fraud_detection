# Fraud Detection

Credit card fraud detection experiments and deployment helpers for the Kaggle
`mlg-ulb/creditcardfraud` dataset.

The project studies a highly imbalanced binary classification problem and turns
model scores into an operational routing policy:

- high-risk transactions are blocked;
- medium-risk transactions are sent to additional verification;
- low-risk transactions are approved.

## Business Goal

The original target is:

- detect at least 90% of fraud transactions;
- keep additional verification traffic low enough for operations.

The experiment comparison report currently uses a practical false-positive cap
of 2% of evaluated transactions when ranking candidates. Earlier notes also
refer to a stricter 1% verification-load target, which is not consistently met
by the strongest fraud-coverage policies.

## Current Status

The strongest validated candidates are summarized in
`reports/experiment_comparison_table.md`.

Best current research result by the comparison table:

- model family: LightGBM with SMOTE;
- feature change: `log_amount`;
- holdout fraud coverage: `90 / 98` fraud transactions found (`91.84%`);
- holdout missed fraud: `8 / 98`;
- holdout false positives: `610` transactions (`1.07%`).

The neural-network experiments are also tracked. The current SageMaker training
entrypoint in `src/fraud_detect/train.py` trains a SMOTE + MLP pipeline and saves
thresholds with the model artifact for inference. This deployment script is a
separate implementation path from the LightGBM research winner above.

Generated model artifacts live under `artifacts/` and are intentionally ignored
by git.

## Project Structure

- `notebooks/01_eda.ipynb`: exploratory data analysis and modeling plan.
- `notebooks/02_baseline.ipynb`: baseline model comparison.
- `notebooks/03_resampling_experiments.ipynb`: imbalance strategy experiments.
- `notebooks/04_hyperparams_tuning.ipynb`: hyperparameter tuning.
- `notebooks/05_threshold_tuning.ipynb`: threshold and routing policy analysis.
- `notebooks/06_error_analysis.ipynb`: error analysis and feature experiments.
- `notebooks/08_neural_network_baseline.ipynb`: MLP baseline.
- `notebooks/09_neural_network_smote.ipynb`: MLP with SMOTE.
- `notebooks/10_neural_network_time_cyclic_experiment.ipynb`: MLP feature experiment.
- `src/fraud_detect/`: reusable data, modeling, evaluation, training, and inference code.
- `reports/`: generated EDA and experiment reports.
- `artifacts/`: local generated model artifacts, ignored by git.

## Setup

```bash
python -m venv .fraud
source .fraud/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name .fraud --display-name fraud
```

This repository uses a `src/` layout but does not currently include packaging
metadata. For direct script usage from the repository root, set `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD/src"
```

## Data

The dataset is loaded through `kagglehub` from:

```text
mlg-ulb/creditcardfraud
```

Kaggle credentials may be required in the local environment.

## Local Usage

Import reusable helpers after setting `PYTHONPATH`:

```bash
python -c "from fraud_detect.data import load_creditcard_dataset; print(load_creditcard_dataset().shape)"
```

Run a quick syntax check:

```bash
python -m compileall src
```

## SageMaker Deployment Helpers

The repository includes minimal SageMaker files:

- `src/fraud_detect/train.py`: trains a SMOTE + MLP pipeline from the SageMaker
  training channel and writes `model.joblib`;
- `src/fraud_detect/inference.py`: loads the artifact and returns fraud
  probabilities plus `approve`, `verification`, or `block` decisions;
- `src/fraud_detect/pipeline.py`: defines a SageMaker Pipeline with training and
  model-creation steps.

Required environment variables for `pipeline.py`:

- `TRAINING_DATA_S3_URI`
- `SAGEMAKER_PIPELINE_ROLE_ARN`

Optional environment variables configure thresholds, MLP hyperparameters, and
SMOTE settings. See `src/fraud_detect/train.py` and
`src/fraud_detect/pipeline.py` for the supported names.

## Reports

- `reports/eda_report.md`
- `reports/final_experiment_report.md`
- `reports/experiment_comparison_table.md`

## Known Gaps

- No automated test suite is included yet.
- Dependencies are not version-pinned.
- Packaging metadata such as `pyproject.toml` is not included yet.
- The research winner and the SageMaker training entrypoint are not the same
  model family.
