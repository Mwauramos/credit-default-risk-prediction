# Credit Default Risk Prediction & Portfolio Risk Analytics

An end-to-end, educational credit-risk analysis using the UCI Default of Credit Card Clients dataset. The project covers data validation, exploratory and statistical analysis, engineered repayment features, model comparison, probability evaluation, subgroup diagnostics, explainability, scenario analysis, and a Streamlit application.

> **Use limitation:** This is a historical research dataset from Taiwan, not Kenyan lending data. The app is a portfolio demonstration, not a lending approval or rejection system. Do not use it for real credit decisions.

## Current results

The selected model is histogram gradient boosting. On the 6,000-record held-out test partition, PR-AUC was **0.557**, ROC-AUC **0.787**, recall **0.552**, precision **0.536**, and Brier score **0.133** at the validation-selected F1 threshold **0.300**. At the fixed 0.50 threshold, recall was 0.362 and precision 0.671. The test set did not select the model or threshold.

These are modest, historically scoped results. The model ranks risk better than the 0.221 default-prevalence baseline, but it is not suitable for lending decisions or future population claims.

![Held-out precision-recall curve](reports/figures/precision_recall_curve.png)

![Held-out calibration curve](reports/figures/calibration_curve.png)

Walk through the work in [data understanding](notebooks/01_data_understanding.ipynb), [exploration and statistics](notebooks/02_exploration_and_statistics.ipynb), [feature engineering](notebooks/03_feature_engineering.ipynb), and [model evaluation](notebooks/04_model_evaluation.ipynb).

**Live application:** [Credit Default Risk Analytics](https://mwauramos-credit-default-risk.streamlit.app) · **Source repository:** [Mwauramos/credit-default-risk-prediction](https://github.com/Mwauramos/credit-default-risk-prediction)

See [analysis report](reports/analysis_report.md), [model card](MODEL_CARD.md), and [source data documentation](DATA_SOURCE.md).

## Project structure

```text
credit-default-risk-prediction/
├── app.py
├── data/                 # UCI source workbook and processed copy
├── docs/                 # Data dictionary
├── models/               # Fitted model and metadata
├── notebooks/            # Data, statistical, and model evaluation walkthroughs
├── reports/figures/      # Generated visuals
├── reports/tables/       # Generated metrics and analysis tables
├── scripts/run_analysis.py
├── src/credit_risk/      # Validation, feature engineering, modeling, reporting
└── tests/
```

## Reproduce

Python 3.14 is used for the generated model artifacts. Run these commands from a terminal where Python 3.14 is available as `python`:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe scripts\run_analysis.py
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m streamlit run app.py
```

For the walkthrough notebooks, the development requirements include Jupyter and nbconvert. The source workbook is included under the dataset's CC BY 4.0 license and attributed in [DATA_SOURCE.md](DATA_SOURCE.md). The pipeline uses seed 2026 and writes the model, metadata, report, plots, and tables.

## Method at a glance

- Validate the original UCI workbook, retain documented source codes, and exclude the record ID from predictors.
- Create transparent summaries from six prior months of repayment status, bill amounts, and payments.
- Use stratified train/validation/test partitions. Validation selects the model and demonstration threshold; test data is held out for final evaluation.
- Keep preprocessing inside scikit-learn pipelines. Compare a prior baseline, logistic regression, decision tree, random forest, and histogram gradient boosting.
- Report PR-AUC, ROC-AUC, precision, recall, F1, Brier score, calibration, confusion counts, risk bands, and subgroup counts.
- Interpret feature importance as model reliance, not causation. Subgroup metrics are descriptive and do not certify fairness.

## Interactive application

The Streamlit app includes data overview, repayment patterns, model evaluation, an assumption-based expected-loss calculator, and an educational profile-scoring demo. It is not an online service for scoring real applicants. Its expected-loss calculator uses explicitly entered assumptions for PD, exposure, and LGD. These are not empirical portfolio estimates.
