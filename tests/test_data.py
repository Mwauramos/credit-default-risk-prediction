import pandas as pd
import pytest
from credit_risk.data import validate_data, EXPECTED_FEATURES, TARGET, ID

def sample():
    row={ID:1,TARGET:0}
    row.update({c:1 for c in EXPECTED_FEATURES})
    row["age"]=30; row["limit_bal"]=20000
    return pd.DataFrame([row])

def test_valid_schema_and_counts():
    out=validate_data(sample()); assert out["rows"]==1 and out["default_rate"]==0

def test_rejects_missing_column():
    with pytest.raises(ValueError,match="schema"): validate_data(sample().drop(columns=["age"]))

def test_rejects_extra_column():
    d=sample(); d["leak"]=0
    with pytest.raises(ValueError,match="schema"): validate_data(d)

def test_rejects_missing_values():
    d=sample(); d.loc[0,"age"]=float("nan")
    with pytest.raises(ValueError,match="missing"): validate_data(d)

def test_rejects_duplicate_ids():
    d=pd.concat([sample(),sample()],ignore_index=True)
    with pytest.raises(ValueError,match="unique"): validate_data(d)
