import numpy as np
import pandas as pd
from .data import PAY_COLUMNS, BILL_COLUMNS, PAYMENT_COLUMNS, TARGET, ID

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create transparent summaries from the six historical periods only."""
    out = df.copy()
    status = out[PAY_COLUMNS]
    out["delayed_periods"] = (status > 0).sum(axis=1)
    out["max_delay_months"] = status.clip(lower=0).max(axis=1)
    out["mean_delay_status"] = status.clip(lower=0).mean(axis=1)
    out["avg_bill_amount"] = out[BILL_COLUMNS].mean(axis=1)
    out["total_previous_payments"] = out[PAYMENT_COLUMNS].sum(axis=1)
    out["payment_to_bill_ratio"] = out[PAYMENT_COLUMNS].sum(axis=1) / (out[BILL_COLUMNS].abs().sum(axis=1) + 1.0)
    out["bill_change_apr_to_sep"] = out["bill_amt_1"] - out["bill_amt_6"]
    out["payment_volatility"] = out[PAYMENT_COLUMNS].std(axis=1).fillna(0)
    return out.drop(columns=[ID, TARGET], errors="ignore")
