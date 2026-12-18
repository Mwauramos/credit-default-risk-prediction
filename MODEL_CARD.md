# Model card

## Intended use

Educational demonstration of probability estimation, model evaluation, calibration, and portfolio-risk arithmetic on UCI's historical Taiwan credit-card dataset. It is not for underwriting, credit approval, pricing, collections, or other decisions about real people.

## Data

30,000 anonymized records from the UCI Default of Credit Card Clients dataset, with 23 predictors and a next-month default target. Predictor history includes repayment, bill, and payment information from April through September 2005. The dataset is historical, geographically limited, and has no modern or Kenyan validation population.

## Model development

A stratified train/validation/test split is used. Model comparison uses training data; validation selects the model and demonstration threshold; the test partition is evaluated after selection. Preprocessing is embedded in pipelines. Models include a prior-only baseline, logistic regression, decision tree, random forest, and histogram gradient boosting. Exact split seed and model metadata are stored alongside the fitted artifact.

## Evaluation

See `reports/analysis_report.md` and `reports/tables/test_metrics.csv` for PR-AUC, ROC-AUC, precision, recall, F1, Brier score, calibration, and confusion counts at validation-selected and fixed 0.50 thresholds. Performance is an estimate for this held-out sample, not evidence of future or external validity.

## Fairness and risks

Sex, age, education, and marital status are present in source data. Subgroup comparisons and demographic exclusion sensitivity are descriptive. They do not establish fairness, remove proxy effects, or satisfy legal review. The source's historic population and demographic coding require additional scrutiny before any real-world use. Undefined subgroup rates are left blank when a denominator is zero.

## Limitations

No verified exposure at default or recovery data are supplied. PD is not expected loss without EAD and LGD. The app's scenario values are user assumptions. The dataset cannot support causal claims, contemporary lending decisions, or claims about Kenyan borrowers. Feature explanations describe model behavior, not causes.
