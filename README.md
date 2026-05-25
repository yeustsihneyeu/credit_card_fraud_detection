# Fraud Detection

Credit card fraud detection workflow based on the Kaggle `mlg-ulb/creditcardfraud` dataset.

## Goal

Build a fraud detection policy that:

- detects at least 90% of fraud transactions;
- sends no more than 1% of all transactions to additional verification.

## Project Structure

- `notebooks/01_eda.ipynb`: exploratory data analysis and modeling plan.
- `notebooks/02_baseline.ipynb`: baseline model comparison.
- `notebooks/03_resampling_experiments.ipynb`: imbalance strategy experiments, including SMOTE.
- `notebooks/04_hyperparams_tuning.ipynb`: tune the best modeling approach selected from previous experiments.
- `notebooks/05_threshold_tuning.ipynb`: threshold and routing policy analysis for the selected model.
- `notebooks/06_error_analysis.ipynb`: error analysis for missed fraud under the selected policy.
- `src/fraud_detect/`: reusable data, modeling, evaluation, and config helpers.
- `reports/`: generated experiment and EDA reports.
- `artifacts/`: local generated model artifacts, ignored by git.

## Setup

```bash
python -m venv .fraud
source .fraud/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name .fraud --display-name fraud
```

## Data

The dataset is loaded through `kagglehub` from:

```text
mlg-ulb/creditcardfraud
```

Kaggle credentials may be required in the local environment.

## Current Approach

The current main model is a tuned LightGBM classifier. Threshold analysis uses a two-threshold policy:

- score `>= 0.85`: block transaction;
- score `>= 0.007713` and `< 0.85`: send to verification;
- score `< 0.007713`: approve transaction.

Current holdout result from the intermediate report:

- detected fraud: `89 / 98`;
- fraud detection rate: `90.82%`;
- missed fraud: `9`.

## Reports

See:

- `reports/eda_report.md`
- `reports/final_experiment_report.md`
