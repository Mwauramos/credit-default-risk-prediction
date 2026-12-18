from pathlib import Path
import json, sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from credit_risk.data import CATEGORY_COLUMNS, PAY_COLUMNS, BILL_COLUMNS, PAYMENT_COLUMNS
from credit_risk.features import engineer_features
st.set_page_config(page_title="Credit Default Risk Analytics",page_icon="📉",layout="wide")
st.title("Credit Default Risk Prediction & Portfolio Risk Analytics")
st.caption("Educational analysis of historical UCI credit-card data · not a lending decision tool")
st.warning("Historical Taiwanese data does not validate performance for current borrowers or Kenyan applicants. Do not use this demo to approve or reject real credit applications.")
model_path=ROOT/'models'/'final_model.joblib'; meta_path=ROOT/'models'/'model_metadata.json'; data_path=ROOT/'data'/'processed'/'credit_clients.csv'
if not all(p.exists() for p in [model_path,meta_path,data_path]):
 st.error("Project outputs are missing. Run `python scripts/run_analysis.py` from the project root first."); st.stop()
model=joblib.load(model_path); meta=json.loads(meta_path.read_text(encoding='utf-8')); data=pd.read_csv(data_path)
metrics=pd.read_csv(ROOT/'reports'/'tables'/'test_metrics.csv'); risk=pd.read_csv(ROOT/'reports'/'tables'/'heldout_predictions.csv'); bands=pd.read_csv(ROOT/'reports'/'tables'/'risk_band_performance.csv'); importance=pd.read_csv(ROOT/'reports'/'tables'/'permutation_importance.csv'); subgroups=pd.read_csv(ROOT/'reports'/'tables'/'subgroup_performance.csv')
overview,repayment,performance,portfolio,profile,limits=st.tabs(["Overview","Repayment patterns","Model performance","Portfolio scenarios","Profile demo","Responsible use"])
with overview:
 c=st.columns(4); c[0].metric("Records",f"{len(data):,}"); c[1].metric("Recorded default",f"{data.default_next_month.mean():.1%}"); c[2].metric("Held-out PR-AUC",f"{meta['test_metrics_threshold_selected']['pr_auc']:.3f}"); c[3].metric("Held-out Brier",f"{meta['test_metrics_threshold_selected']['brier']:.3f}")
 st.image(str(ROOT/'reports'/'figures'/'target_balance.png'),width=520,alt="Count of observations with and without recorded next-month default.")
 st.markdown("The model estimates a probability for the historical outcome. It does not decide credit eligibility. A probability is also not a loss estimate: loss depends on exposure and recovery assumptions.")
with repayment:
 st.image(str(ROOT/'reports'/'figures'/'delay_history_by_default.png'),width=760,alt="Distribution of the count of past periods with a positive repayment delay code, split by recorded next-month default.")
 st.image(str(ROOT/'reports'/'figures'/'default_rate_by_sex.png'),width=560,alt="Historical default rates by the dataset's source sex code.")
 st.dataframe(pd.read_csv(ROOT/'reports'/'tables'/'sex_default_rates.csv'),hide_index=True,width='stretch',alt="Counts and observed default rates by source sex code.")
 st.caption("Descriptive group rates from an old, single-population dataset. They are not causal or a fairness finding.")
with performance:
 st.subheader("Validation comparison")
 comparison=pd.read_csv(ROOT/'reports'/'tables'/'model_comparison.csv')
 comparison_view=comparison[["model","cv_mean_pr_auc","validation_pr_auc","validation_roc_auc"]].rename(columns={"model":"Model","cv_mean_pr_auc":"Training CV PR-AUC","validation_pr_auc":"Validation PR-AUC","validation_roc_auc":"Validation ROC-AUC"})
 st.dataframe(comparison_view,hide_index=True,width='stretch',alt="Training cross-validation and validation scores for each candidate model.")
 st.caption("Random Forest's CV score was used during hyperparameter selection and is not an independent performance estimate. See the analysis report for the validation method details.")
 a,b=st.columns(2)
 with a: st.image(str(ROOT/'reports'/'figures'/'precision_recall_curve.png'),width=440,alt="Held-out precision and recall trade-off, compared with the default prevalence baseline.")
 with b: st.image(str(ROOT/'reports'/'figures'/'roc_curve.png'),width=440,alt="Held-out true positive rate against false positive rate.")
 a,b=st.columns(2)
 with a: st.image(str(ROOT/'reports'/'figures'/'calibration_curve.png'),width=440,alt="Observed default frequency compared with mean predicted probability on the held-out set.")
 with b: st.image(str(ROOT/'reports'/'figures'/'confusion_matrix.png'),width=440,alt="Held-out confusion matrix at the threshold chosen on validation data.")
 metric_cols=["pr_auc","roc_auc","precision","recall","f1","brier","threshold"]
 metrics_view=metrics.set_index("threshold_policy")[metric_cols].transpose().rename_axis("Metric").reset_index().rename(columns={"F1 max on validation":"Validation F1 threshold","fixed 0.50":"Fixed 0.50 threshold"})
 st.dataframe(metrics_view,hide_index=True,width='stretch',alt="Held-out test metrics displayed by metric and threshold policy.")
 st.caption(f"Selected: {meta['model']}. F1 threshold chosen on validation: {meta['decision_threshold_validation_f1']:.3f}. It is not an economically optimal lending threshold.")
 st.caption("Confusion counts (validation F1 threshold): " + ", ".join(f"{k.upper()} {meta['test_metrics_threshold_selected'][k]}" for k in ["tn","fp","fn","tp"]))
 st.subheader("Subgroup diagnostics"); st.dataframe(subgroups,hide_index=True,width='stretch',alt="Held-out group sample sizes and descriptive classification metrics.")
 st.caption("Undefined subgroup metrics are blank when the outcome denominator is zero. Small groups do not support fairness conclusions.")
with portfolio:
 st.subheader("Hypothetical expected-loss arithmetic")
 st.caption("This is an assumption-driven illustration, not an estimate from this dataset. The data has no verified current exposure-at-default or recovery fields.")
 left,right=st.columns(2)
 with left: n=st.number_input("Hypothetical number of accounts",min_value=1,max_value=1000000,value=1000,step=100); ead=st.number_input("Assumed average exposure per account (NTD)",min_value=0.0,value=50000.0,step=5000.0)
 with right: pd_=st.slider("Assumed portfolio probability of default",0.0,1.0,0.10,0.01); lgd=st.slider("Assumed loss given default",0.0,1.0,0.45,0.01)
 el=n*ead*pd_*lgd; st.metric("Illustrative expected loss",f"NTD {el:,.0f}"); st.caption(f"Calculation: {n:,} × NTD {ead:,.0f} × {pd_:.1%} PD × {lgd:.1%} LGD. All inputs are user assumptions; no empirical claim or lending recommendation.")
 st.subheader("Illustrative portfolio mix shift")
 st.caption("Uses average predicted probabilities in held-out risk bands as illustrative segment PDs; the new portfolio shares are hypothetical.")
 low_rows=bands[bands.band.astype(str).isin(["Lower (<5%)","Watch (5-10%)"])]
 mid_rows=bands[bands.band.astype(str).eq("Elevated (10-20%)")]
 high_rows=bands[bands.band.astype(str).eq("Higher (20%+)")]
 def weighted_pd(frame):
  if frame.records.sum()==0:return 0.0
  return float((frame.mean_predicted_probability*frame.records).sum()/frame.records.sum())
 low_pd,mid_pd,high_pd=weighted_pd(low_rows),weighted_pd(mid_rows),weighted_pd(high_rows)
 total=max(1,int(bands.records.sum()))
 base_low=float(low_rows.records.sum()/total); base_mid=float(mid_rows.records.sum()/total); base_high=float(high_rows.records.sum()/total)
 a,b=st.columns(2)
 with a: share_low=st.slider("Scenario share · lower/watch band",0,100,int(round(base_low*100)),5)
 with b: share_mid=st.slider("Scenario share · elevated band",0,100-share_low,int(round(min(base_mid,1-base_low)*100)),5)
 share_high=100-share_low-share_mid
 scenario_pd=(share_low*low_pd+share_mid*mid_pd+share_high*high_pd)/100
 base_pd=base_low*low_pd+base_mid*mid_pd+base_high*high_pd
 before=n*ead*lgd*base_pd; after=n*ead*lgd*scenario_pd
 c1,c2,c3=st.columns(3); c1.metric("Baseline mix expected loss",f"NTD {before:,.0f}"); c2.metric("Scenario mix expected loss",f"NTD {after:,.0f}"); c3.metric("Change under mix assumption",f"NTD {after-before:+,.0f}")
 st.caption(f"Scenario mix: {share_low}% lower/watch, {share_mid}% elevated, {share_high}% higher. Segment PDs come from historical held-out predictions; EAD and LGD remain assumptions.")
 st.subheader("Observed test-set risk bands"); st.dataframe(bands,hide_index=True,width='stretch',alt="Held-out counts, average predicted probability and observed default rates by illustrative risk band.")
with profile:
 st.caption("Enter a hypothetical profile within source-data ranges. This is an educational scoring demonstration only; it does not make a credit decision.")
 d=data.drop(columns=['customer_id'],errors='ignore'); profile={}
 with st.form('hypothetical_profile'):
  st.markdown("#### Borrower and credit-limit details")
  cols=st.columns(3)
  for i,col in enumerate(['limit_bal','sex','education','marriage','age']):
   with cols[i%3]:
    v=d[col]
    if col in CATEGORY_COLUMNS: profile[col]=st.selectbox(col.replace('_',' ').title(),sorted(v.unique().tolist()),help="Source code values; meanings and limitations are listed in DATA_SOURCE.md.")
    else: profile[col]=st.number_input(col.replace('_',' ').title(),min_value=float(v.min()),max_value=float(v.max()),value=float(v.median()),step=1000.0 if col=='limit_bal' else 1.0)
  st.markdown("#### Six months of repayment status, statements and payments")
  cols=st.columns(3)
  for i,col in enumerate(PAY_COLUMNS):
   with cols[i%3]: profile[col]=st.selectbox(col.upper(),sorted(d[col].unique().tolist()),index=sorted(d[col].unique().tolist()).index(0) if 0 in d[col].unique() else 0)
  for i,col in enumerate(BILL_COLUMNS+PAYMENT_COLUMNS):
   with cols[i%3]: profile[col]=st.number_input(col.upper(),min_value=float(d[col].min()),max_value=float(d[col].max()),value=float(d[col].median()),step=1000.0)
  submitted=st.form_submit_button("Estimate illustrative probability")
 if submitted:
  row=pd.DataFrame([profile]); engineered=engineer_features(row); probability=float(model.predict_proba(engineered[meta['features']])[0,1]); st.metric("Estimated probability in this historical model",f"{probability:.1%}"); st.caption("This is a model output for a hypothetical profile. It is not a current, calibrated risk estimate for a real applicant and must not be used for lending decisions.")
with limits:
 st.markdown("""
### Scope and limitations

- Historical Taiwanese credit-card dataset, collected in 2005; not Kenyan lending data.
- One record per customer, without a modern out-of-time sample or current population validation.
- Demographic fields may encode protected or proxy information; group analysis is descriptive only.
- Probability of default is not expected credit loss. Exposure and recovery are not established in source data.
- The selected threshold optimizes validation F1, not profit, customer outcomes, or regulatory requirements.
- Model explanations describe associations used by the fitted model, not causes.

Read the full methodology in `reports/analysis_report.md` and source definitions in `DATA_SOURCE.md`.
""")
