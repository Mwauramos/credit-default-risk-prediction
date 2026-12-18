import numpy as np
from credit_risk.modeling import best_f1_threshold

def test_threshold_is_observed_probability_and_finite():
    y=np.array([0,0,1,1]); p=np.array([.05,.2,.4,.8])
    t=best_f1_threshold(y,p)
    assert t in set(p) | {0.0,1.0}

def test_threshold_tie_prefers_higher_value():
    y=np.array([0,1]); p=np.array([.5,.5])
    assert best_f1_threshold(y,p)==.5


def test_split_is_reproducible_and_stratified():
    import pandas as pd
    from credit_risk.modeling import stratified_split
    x=pd.DataFrame({"feature":range(1000)})
    y=pd.Series([0]*800+[1]*200)
    a=stratified_split(x,y); b=stratified_split(x,y)
    assert a[0].equals(b[0]) and a[3].equals(b[3])
    assert abs(a[7].mean()-y.mean()) < .01
