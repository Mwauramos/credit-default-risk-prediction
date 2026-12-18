# Credit Default Risk Prediction & Portfolio Risk Analytics

## Executive summary

This exploratory analysis uses 30,000 historical Taiwan credit-card records from UCI. The selected model is **Histogram gradient boosting**. On the untouched 6,000-record stratified test set it achieved PR-AUC **0.557**, ROC-AUC **0.787**, recall **0.552**, precision **0.536**, and Brier score **0.133** at a validation-selected F1 threshold of **0.300**. Fixed 0.50 results are included in `tables/test_metrics.csv`.

These are historical sample results, not future-period validation, a lending decision rule, or evidence of fair lending. The threshold is a technical demonstration setting, not an economic optimum.

## Data and quality

The source file contains 30,000 rows and 23 documented predictors, plus an anonymized ID and binary target. Missing cells: **0**; duplicate IDs: **0**; recorded defaults: **6,636 (22.1%)**. ID is excluded from all model inputs. Nonstandard source codes are preserved as categories rather than assigned unverified meanings. See `../docs/data_dictionary_observed.csv` and `tables/data_quality.json`.

UCI documents monthly repayment status, bill statements, and payments from April through September 2005. Engineered summaries use those six past periods only. Data is split approximately 60/20/20 for training, validation, and final testing. Validation selects the candidate and demonstration threshold; the held-out test is evaluated after choices are fixed. All transforms are fit inside pipelines. Random Forest CV is used for tuning and clearly labeled as selection CV, not as an unbiased performance estimate.

## Exploratory and statistical analysis

The notebooks and figures show default prevalence, credit limits, repayment patterns, demographic rates, and numeric associations. Univariate tests use chi-square/Cramer's V for coded categories and Mann-Whitney/rank-biserial correlation for numeric fields; p-values are Holm-adjusted. Wilson confidence intervals for source-code and demographic default rates and a bootstrap interval for the source-coded sex-rate contrast are reported as descriptive uncertainty summaries. Statistical significance does not establish practical impact or causality.

![Target balance](figures/target_balance.png)

![Repayment history](figures/delay_history_by_default.png)

## Model performance and calibration

Candidate models include a prior baseline, logistic regression, decision tree, random forest, and histogram gradient boosting. PR-AUC is emphasized because defaults are the minority outcome. ROC-AUC, precision, recall, F1, confusion counts, Brier score, and calibration are also reported. See `tables/model_comparison.csv`, `tables/test_metrics.csv`, and `figures/`.

![Precision recall](figures/precision_recall_curve.png)

![Calibration](figures/calibration_curve.png)

Risk bands are probability summaries, not credit grades. Subgroup metrics include counts; undefined recall/precision remain blank. Zero-event and small groups cannot establish fairness. A validation-only logistic comparison with/without sex and age is a sensitivity check, not a fairness certification. Removing these fields cannot rule out proxy effects.

Permutation importance describes model reliance, not causal effects. Tree SHAP summary calculated on up to 250 validation records.

## Portfolio scenario and responsible use

Probability of default is not expected loss. Expected loss calculations require exposure at default (EAD) and loss given default (LGD): **PD × EAD × LGD**. The source does not provide verified exposure, recovery, or modern portfolio composition. The app uses only explicitly labeled hypothetical assumptions for an arithmetic illustration; it does not estimate actual losses or ROI.

The dataset is historical and drawn from Taiwanese credit-card clients; it cannot establish performance for Kenyan applicants. The app is a portfolio demonstration only. Do not use it to approve or decline real applications or make other high-impact decisions. Group differences are descriptive, not a complete fairness analysis.

## Reproducibility

From the project root, install `requirements.txt`, then run `python scripts/run_analysis.py`. Seed: 2026. Dataset attribution and license are in `DATA_SOURCE.md`.
