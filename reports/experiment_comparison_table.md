# Experiment Comparison Table

This report compares experiments from notebooks `01` through `10`.
Notebook `11_final_model.ipynb` is excluded.

Business goal used in this comparison:

- fraud found rate >= 90%;
- false-positive rate <= 2% of all evaluated transactions.

Notes:

- `Fraud found` means predicted fraud for binary-threshold experiments, or
  blocked plus verification fraud for multi-threshold experiments.
- `False positives` means non-fraud transactions sent to fraud/verification.
- EDA rows are diagnostic full-dataset rules, not validated model policies.

## Train OOF

| Notebook | Experiment | New feature / change | SMOTE | Model / rule | Decision rule | Average precision | Fraud found | Fraud found % | Fraud missed | Fraud missed % | False positives | False positive % | Meets business goal |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 02 | Baseline | No new feature | No | LightGBM | Threshold `0.50` | 0.8424 | 310 / 382 | 81.15% | 72 / 382 | 18.85% | 47 | 0.02% | No |
| 04 | Hyperparameter tuning | Tuned LightGBM params | Yes, `0.01`, `k=2` | LightGBM | Threshold `0.50` | 0.8479 | 307 / 382 | 80.37% | 75 / 382 | 19.63% | 39 | 0.02% | No |
| 05 | Threshold tuning | Two-threshold policy | Yes | Tuned LightGBM | Block `>=0.85`, verify `>=0.002418` | N/A | 347 / 382 | 90.84% | 35 / 382 | 9.16% | 3,322 | 1.46% | Yes |
| 06 | Feature experiment | `log_amount` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001591` | 0.8491 | 346 / 382 | 90.58% | 36 / 382 | 9.42% | 3,990 | 1.75% | Yes |
| 06 | Feature experiment | Default features | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001603` | 0.8478 | 348 / 382 | 91.10% | 34 / 382 | 8.90% | 4,225 | 1.86% | Yes |
| 06 | Feature experiment | `time_cyclic` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001310` | 0.8462 | 349 / 382 | 91.36% | 33 / 382 | 8.64% | 4,454 | 1.96% | Yes |
| 06 | Feature experiment | `time_of_day` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.002194` | 0.8484 | 350 / 382 | 91.62% | 32 / 382 | 8.38% | 4,392 | 1.93% | Yes |
| 06 | Feature experiment | Amount flags | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001759` | 0.8490 | 348 / 382 | 91.10% | 34 / 382 | 8.90% | 4,016 | 1.77% | Yes |
| 08 | Neural network baseline | MLP baseline | No | MLP | Verify `>=0.003001` | 0.7857 | 337 / 382 | 88.22% | 45 / 382 | 11.78% | 4,402 | 1.94% | No |
| 09 | Neural network SMOTE | MLP + SMOTE | Yes, `0.003`, `k=2` | MLP | Verify `>=0.001731` | 0.8146 | 341 / 382 | 89.27% | 41 / 382 | 10.73% | 4,051 | 1.78% | No |
| 10 | Neural network feature experiment | Default features | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004474` | 0.8366 | 345 / 382 | 90.31% | 37 / 382 | 9.69% | 4,507 | 1.98% | Yes |
| 10 | Neural network feature experiment | `time_of_day` | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004428` | 0.8368 | 346 / 382 | 90.58% | 36 / 382 | 9.42% | 4,404 | 1.94% | Yes |
| 10 | Neural network feature experiment | `log_amount` | Yes, `0.005`, `k=2` | MLP | Verify `>=0.008705` | 0.8375 | 344 / 382 | 90.05% | 38 / 382 | 9.95% | 3,242 | 1.43% | Yes |
| 10 | Neural network feature experiment | Amount flags | Yes, `0.003`, `k=2` | MLP | Verify `>=0.005012` | 0.8368 | 344 / 382 | 90.05% | 38 / 382 | 9.95% | 3,892 | 1.71% | Yes |
| 10 | Neural network feature experiment | `time_cyclic` | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004736` | 0.8404 | 347 / 382 | 90.84% | 35 / 382 | 9.16% | 4,426 | 1.95% | Yes |

## Holdout Test

| Notebook | Experiment | New feature / change | SMOTE | Model / rule | Decision rule | Average precision | Fraud found | Fraud found % | Fraud missed | Fraud missed % | False positives | False positive % | Meets business goal |
|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 02 | Baseline | No new feature | No | LightGBM | Threshold `0.50` | 0.8419 | 81 / 98 | 82.65% | 17 / 98 | 17.35% | 19 | 0.03% | No |
| 03 | Resampling baseline | No new feature | No | LightGBM | Threshold `0.50` | 0.8419 | 81 / 98 | 82.65% | 17 / 98 | 17.35% | 19 | 0.03% | No |
| 03 | Resampling experiment | SMOTE only | Yes, `0.05`, `k=3` | LightGBM | Threshold `0.50` | 0.8715 | 84 / 98 | 85.71% | 14 / 98 | 14.29% | 18 | 0.03% | No |
| 04 | Hyperparameter tuning | Tuned LightGBM params | Yes, `0.01`, `k=2` | LightGBM | Threshold `0.50` | 0.8723 | 80 / 98 | 81.63% | 18 / 98 | 18.37% | 11 | 0.02% | No |
| 05 | Threshold tuning | Two-threshold policy | Yes | Tuned LightGBM | Block `>=0.85`, verify `>=0.002418` | N/A | 89 / 98 | 90.82% | 9 / 98 | 9.18% | 1,056 | 1.85% | Yes |
| 06 | Feature experiment | `log_amount` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001591` | 0.8782 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 610 | 1.07% | Yes |
| 06 | Feature experiment | Default features | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001603` | 0.8786 | 89 / 98 | 90.82% | 9 / 98 | 9.18% | 617 | 1.08% | Yes |
| 06 | Feature experiment | `time_cyclic` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001310` | 0.8825 | 89 / 98 | 90.82% | 9 / 98 | 9.18% | 699 | 1.23% | Yes |
| 06 | Feature experiment | `time_of_day` | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.002194` | 0.8767 | 89 / 98 | 90.82% | 9 / 98 | 9.18% | 1,210 | 2.12% | No |
| 06 | Feature experiment | Amount flags | Yes, `0.05`, `k=3` | LightGBM | Verify `>=0.001759` | 0.8780 | 88 / 98 | 89.80% | 10 / 98 | 10.20% | 586 | 1.03% | No |
| 08 | Neural network baseline | MLP baseline | No | MLP | Verify `>=0.003001` | 0.8067 | 87 / 98 | 88.78% | 11 / 98 | 11.22% | 1,080 | 1.90% | No |
| 09 | Neural network SMOTE | MLP + SMOTE | Yes, `0.003`, `k=2` | MLP | Verify `>=0.001731` | 0.8499 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 1,108 | 1.95% | Yes |
| 10 | Neural network feature experiment | Default features | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004474` | 0.8653 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 949 | 1.67% | Yes |
| 10 | Neural network feature experiment | `time_of_day` | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004428` | 0.8656 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 1,119 | 1.96% | Yes |
| 10 | Neural network feature experiment | `log_amount` | Yes, `0.005`, `k=2` | MLP | Verify `>=0.008705` | 0.8663 | 89 / 98 | 90.82% | 9 / 98 | 9.18% | 1,135 | 1.99% | Yes |
| 10 | Neural network feature experiment | Amount flags | Yes, `0.003`, `k=2` | MLP | Verify `>=0.005012` | 0.8704 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 919 | 1.61% | Yes |
| 10 | Neural network feature experiment | `time_cyclic` | Yes, `0.003`, `k=2` | MLP | Verify `>=0.004736` | 0.8705 | 90 / 98 | 91.84% | 8 / 98 | 8.16% | 919 | 1.61% | Yes |

## EDA Diagnostics

| Notebook | Experiment | New feature / change | SMOTE | Model / rule | Evaluation data | Decision rule | Average precision | Fraud found | Fraud found % | Fraud missed | Fraud missed % | False positives | False positive % | Meets business goal |
|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| 01 | EDA single-feature rule | `V14` fraud-like range | No | Rule | Full dataset | Fraud-like tail range | N/A | 408 / 492 | 82.93% | 84 / 492 | 17.07% | 2,843 | 1.00% | No |
| 01 | EDA combined rule | `V14`, `V10`, `V17`, `V12`, `V11`, `V16` ranges | No | Rule | Full dataset | Any selected fraud-like range | N/A | 432 / 492 | 87.80% | 60 / 492 | 12.20% | 18,470 | 6.49% | No |

## Best Experiments by Business Goal

Ranking logic:

- first, keep experiments that satisfy the business goal on both Train OOF and Holdout
  Test;
- then prefer fewer missed fraud transactions on Holdout Test;
- then prefer fewer Holdout Test false positives;
- then use Holdout Test average precision as a secondary ranking metric.

| Rank | Notebook | Experiment | Model / rule | New feature / change | Why selected | Train OOF business goal | Holdout business goal | Holdout AP | Holdout fraud found | Holdout fraud missed | Holdout false positives | Holdout false positive % |
|---:|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|
| 1 | 06 | Feature experiment | LightGBM | `log_amount` | Best operational tradeoff: lowest missed fraud tied with the lowest false-positive count among top candidates. | Yes | Yes | 0.8782 | 90 / 98 | 8 / 98 | 610 | 1.07% |
| 2 | 10 | Neural network feature experiment | MLP | `time_cyclic` | Best NN candidate: lowest missed fraud tied with low false positives and highest NN holdout AP. | Yes | Yes | 0.8705 | 90 / 98 | 8 / 98 | 919 | 1.61% |
| 3 | 10 | Neural network feature experiment | MLP | Amount flags | Same fraud coverage and false-positive count as `time_cyclic`, with almost identical AP. | Yes | Yes | 0.8704 | 90 / 98 | 8 / 98 | 919 | 1.61% |
| 4 | 10 | Neural network feature experiment | MLP | Default features | Same holdout fraud coverage, but more false positives than the best NN variants. | Yes | Yes | 0.8653 | 90 / 98 | 8 / 98 | 949 | 1.67% |
| 5 | 10 | Neural network feature experiment | MLP | `time_of_day` | Same holdout fraud coverage as the top group, but false positives are close to the 2% cap. | Yes | Yes | 0.8656 | 90 / 98 | 8 / 98 | 1,119 | 1.96% |
| 6 | 06 | Feature experiment | LightGBM | Default features | Passes both splits with low false positives, but misses one more fraud than `log_amount`. | Yes | Yes | 0.8786 | 89 / 98 | 9 / 98 | 617 | 1.08% |
| 7 | 06 | Feature experiment | LightGBM | `time_cyclic` | Highest LightGBM holdout AP, but misses one more fraud and has more false positives than `log_amount`. | Yes | Yes | 0.8825 | 89 / 98 | 9 / 98 | 699 | 1.23% |
| 8 | 05 | Threshold tuning | Tuned LightGBM | Two-threshold policy | Strong baseline policy: passes both splits, but misses one more fraud than the best candidates. | Yes | Yes | N/A | 89 / 98 | 9 / 98 | 1,056 | 1.85% |
| 9 | 10 | Neural network feature experiment | MLP | `log_amount` | Passes both splits, but catches one fewer holdout fraud and is close to the false-positive cap. | Yes | Yes | 0.8663 | 89 / 98 | 9 / 98 | 1,135 | 1.99% |

Holdout-only candidate:

| Notebook | Experiment | Model / rule | New feature / change | Reason not in main ranking | Holdout AP | Holdout fraud found | Holdout fraud missed | Holdout false positives | Holdout false positive % |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| 09 | Neural network SMOTE | MLP | MLP + SMOTE | Meets the business goal on Holdout Test, but misses the fraud-detection target on Train OOF. | 0.8499 | 90 / 98 | 8 / 98 | 1,108 | 1.95% |

## Short Reading

- Baseline LightGBM and SMOTE-LightGBM at threshold `0.50` have low false-positive
  rates, but they miss too much fraud.
- Threshold tuning is the first step that satisfies both parts of the business goal on
  train OOF and holdout test.
- In feature experiments, `log_amount`, default features, and `time_cyclic` satisfy the
  holdout business goal. `time_of_day` misses the false-positive cap on holdout, and
  amount flags miss the fraud-detection target.
- The notebook 10 NN feature experiments satisfy the business goal on both Train OOF
  and Holdout Test. Among them, `time_cyclic` has the highest average precision on both
  splits and matches the lowest holdout missed-fraud count.
