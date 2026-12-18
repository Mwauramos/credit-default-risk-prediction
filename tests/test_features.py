import pandas as pd
from credit_risk.features import engineer_features
from credit_risk.data import PAY_COLUMNS

def test_engineering_uses_only_prior_status_and_drops_id_target():
    row={"customer_id":10,"default_next_month":1,"age":40,"sex":1,"education":2,"marriage":1,"limit_bal":50000}
    row.update({c:0 for c in PAY_COLUMNS})
    row.update({f"bill_amt_{i}":100 for i in range(1,7)})
    row.update({f"pay_amt_{i}":50 for i in range(1,7)})
    row["pay_0"]=2; row["pay_2"]=1
    result=engineer_features(pd.DataFrame([row]))
    assert result.loc[0,"delayed_periods"]==2
    assert result.loc[0,"max_delay_months"]==2
    assert "customer_id" not in result and "default_next_month" not in result
    assert result.loc[0,"payment_to_bill_ratio"]>0
