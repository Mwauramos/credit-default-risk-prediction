# Data source and attribution

**Dataset:** Default of Credit Card Clients
**Publisher:** UCI Machine Learning Repository
**Dataset ID:** 350
**DOI:** https://doi.org/10.24432/C55S3H
**Official page:** https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients
**License:** Creative Commons Attribution 4.0 International (CC BY 4.0)

The original UCI workbook is `data/raw/default_of_credit_card_clients.xls`. It contains 30,000 observations, an anonymized record identifier, 23 predictors, and the binary target `default payment next month`. The original workbook has a top row of X1...Y field numbers, followed by the actual column-name row; the loader uses that second row as the header. The archive was obtained from UCI's dataset file endpoint and extracted without modifying the workbook. The processed CSV is generated locally by the analysis script.

UCI describes the data as credit card clients in Taiwan. The variables include credit limit, sex, education, marital status, age, monthly repayment status from April–September 2005, monthly bill statements, monthly previous payments, and next-month default. Refer to UCI's variable descriptions for their documented coding. The dataset is historical and should not be interpreted as Kenyan lending evidence.

Citation: Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

The source dataset is distributed under CC BY 4.0; attribution is required. This repository's code license does not replace or alter the dataset license.


The exact downloaded workbook is retained unchanged. A normalized CSV is generated for local analysis. Category and repayment status codes remain as supplied; source documentation does not fully define every uncommon code, so the project avoids inventing interpretations.
