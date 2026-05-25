# EDA Report: Credit Card Fraud Detection

## Goal

The goal of this EDA was to understand the credit card fraud dataset before modeling.

We wanted to check:

- data structure;
- missing values;
- target balance;
- useful fraud signals;
- possible risks for model validation.

## What Was Done

1. Dataset structure was checked.
   - The target column is `Class`.
   - `Class = 1` means fraud.
   - `Class = 0` means non-fraud.
   - Most features are anonymized PCA features: `V1` to `V28`.
   - The dataset also has `Time` and `Amount`.

2. Data quality was checked.
   - There are no missing values.
   - All input features are numeric.
   - No categorical encoding is needed.

3. Target balance was checked.
   - The fraud class is very small.
   - The dataset is highly imbalanced.
   - Accuracy is not a good main metric for this task.
   - Better metrics are `PR-AUC`, `recall`, `precision`, `F1`, and `ROC-AUC`.

4. Feature distributions were checked.
   - Features have different scales.
   - `Time` and `Amount` have their own scale.
   - Many features have outliers.
   - Outliers should not be removed in the baseline, because they can be useful fraud signals.

5. Feature-target relations were checked.
   - The strongest fraud-related features were `V17`, `V14`, `V12`, `V10`, `V11`, and `V16`.
   - Fraud transactions often appear in tail values of these features.
   - `V14` was the strongest single feature signal.
   - But one feature is not enough to detect fraud with good precision.
   - A model is needed to combine many weak signals.

6. `Time` and `Amount` were checked.
   - `Amount` does not clearly separate fraud and non-fraud.
   - But it can still help the model.
   - `Time` is not a real timestamp. It is elapsed time from the first transaction.
   - So `Time` should be used carefully.

## Main Results

- The dataset has no missing values.
- The task is highly imbalanced.
- `PR-AUC` should be the main model selection metric.
- Outliers should stay in the baseline data.
- Scaling is needed only for scale-sensitive models.
- Tree-based models can work without scaling.
- Simple feature rules can catch many fraud cases, but they also create many false positives.
- A model should combine several fraud signals instead of using one simple rule.

## Modeling Decisions

Based on EDA, the modeling stage should:

- use all original features in the baseline;
- not remove outliers in the baseline;
- use stratified train/test split;
- check duplicate leakage between train and test;
- use cross-validation only on train data;
- select models by `Average Precision / PR-AUC`;
- do threshold tuning in a separate notebook.

## Link to Experiments

The next notebooks follow this plan:

- `02_baseline.ipynb`: baseline models and leakage checks.
- `03_resampling_experiments.ipynb`: imbalance strategy experiments, including SMOTE.
- `04_hyperparams_tuning.ipynb`: tune and save the best modeling approach.
- `05_threshold_tuning.ipynb`: threshold policy and business goal check for the selected model.
- `06_error_analysis.ipynb`: error analysis for fraud transactions that were approved.

## Final Conclusion

The dataset is clean, but the fraud class is very rare.  
The model workflow should focus on safe validation, `PR-AUC`, business threshold analysis, and error analysis of missed fraud cases.
