# Data dictionary

The source workbook has 30,000 rows, an anonymous record identifier, 23 predictor fields, and one binary target. The source column labels are normalized to lowercase descriptive names in `data.py`. See UCI's official [variable descriptions](https://archive.ics.uci.edu/dataset/350/default%2Bof%2Bcredit%2Bcard%2Bclients) and generated [`data_dictionary_observed.csv`](data_dictionary_observed.csv) for observed ranges and types.

| Source field family | Project fields | Description / handling |
|---|---|---|
| ID | `customer_id` | Anonymous row identifier; never used as a predictor. |
| X1 | `limit_bal` | Credit amount in New Taiwan dollars. |
| X2–X5 | `sex`, `education`, `marriage`, `age` | Borrower characteristics. Source codes are retained; unusual education and marriage codes are not silently assigned a category description. |
| X6–X11 | `pay_0`, `pay_2`–`pay_6` | Monthly repayment status from September back to April 2005. UCI describes -1 as paid duly and positive values as delay months; the available docs do not fully explain every nonpositive code, so all source codes are preserved. |
| X12–X17 | `bill_amt_1`–`bill_amt_6` | Monthly bill statement amounts, September back to April 2005. |
| X18–X23 | `pay_amt_1`–`pay_amt_6` | Previous payment amounts for the same months. |
| Y | `default_next_month` | Binary next-month default label: 1=yes, 0=no. |

## Engineered fields

- `delayed_periods`: count of six status values strictly greater than zero.
- `max_delay_months`: maximum positive delay code, with nonpositive values clipped to zero for this summary only.
- `mean_delay_status`: mean of nonnegative delay codes.
- `avg_bill_amount`: mean of the six bill amounts.
- `total_previous_payments`: sum of the six payment amounts.
- `payment_to_bill_ratio`: total payments divided by total absolute bill amounts plus 1.
- `bill_change_apr_to_sep`: September bill minus April bill.
- `payment_volatility`: standard deviation across six payments.

These summaries are convenience features for this historical example, not bank-defined credit variables. The exact date order is documented by UCI.
