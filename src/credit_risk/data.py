from pathlib import Path
import numpy as np
import pandas as pd

TARGET = "default_next_month"
ID = "customer_id"
CATEGORY_COLUMNS = ["sex", "education", "marriage"]
PAY_COLUMNS = ["pay_0", "pay_2", "pay_3", "pay_4", "pay_5", "pay_6"]
BILL_COLUMNS = [f"bill_amt_{i}" for i in range(1, 7)]
PAYMENT_COLUMNS = [f"pay_amt_{i}" for i in range(1, 7)]
EXPECTED_FEATURES = ["limit_bal", *CATEGORY_COLUMNS, "age", *PAY_COLUMNS, *BILL_COLUMNS, *PAYMENT_COLUMNS]

RENAME = {
    "ID": ID, "LIMIT_BAL": "limit_bal", "SEX": "sex", "EDUCATION": "education",
    "MARRIAGE": "marriage", "AGE": "age", "PAY_0": "pay_0", "PAY_2": "pay_2",
    "PAY_3": "pay_3", "PAY_4": "pay_4", "PAY_5": "pay_5", "PAY_6": "pay_6",
    **{f"BILL_AMT{i}": f"bill_amt_{i}" for i in range(1, 7)},
    **{f"PAY_AMT{i}": f"pay_amt_{i}" for i in range(1, 7)},
    "default payment next month": TARGET,
}

def load_source(path: str | Path) -> pd.DataFrame:
    """Read the original UCI Excel file; row 0 is an X1..Y numbering row."""
    df = pd.read_excel(path, header=1, engine="xlrd")
    df.columns = [str(c).strip() for c in df.columns]
    df = df.rename(columns=RENAME)
    validate_data(df)
    return df

def validate_data(df: pd.DataFrame) -> dict:
    required = [ID, *EXPECTED_FEATURES, TARGET]
    missing = sorted(set(required) - set(df.columns))
    extra = sorted(set(df.columns) - set(required))
    if missing or extra:
        raise ValueError(f"Unexpected schema; missing={missing}, extra={extra}")
    if df[required].isna().any().any():
        raise ValueError("Dataset contains missing values")
    if df[ID].duplicated().any():
        raise ValueError("Customer IDs are not unique")
    if not set(df[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Target must contain only 0 and 1")
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains non-finite numeric values")
    if (df["limit_bal"] < 0).any() or (df["age"] < 18).any():
        raise ValueError("Invalid credit limit or age values")
    if not set(df["sex"].unique()).issubset({1, 2}):
        raise ValueError("Unexpected sex code")
    if not set(df["education"].unique()).issubset({0, 1, 2, 3, 4, 5, 6}):
        raise ValueError("Unexpected education code; inspect source values")
    if not set(df["marriage"].unique()).issubset({0, 1, 2, 3}):
        raise ValueError("Unexpected marital-status code; inspect source values")
    return {"rows": int(len(df)), "columns": int(len(df.columns)), "default_rate": float(df[TARGET].mean()),
            "duplicate_ids": int(df[ID].duplicated().sum()), "missing_cells": int(df.isna().sum().sum())}
