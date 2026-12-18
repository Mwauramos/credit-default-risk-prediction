from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve
from .data import TARGET, ID, PAY_COLUMNS, CATEGORY_COLUMNS
from .features import engineer_features
from .modeling import fit_project, candidate_models, SEED

sns.set_theme(style="whitegrid", context="notebook")
def _save(fig,path):
    fig.tight_layout(); fig.savefig(path,dpi=160,bbox_inches="tight"); plt.close(fig)
def _ci(k,n):
    if not n: return (np.nan,np.nan)
    return tuple(float(x) for x in proportion_confint(int(k),int(n),method="wilson"))
def run_analysis(raw:pd.DataFrame,root:str|Path):
    root=Path(root); tables=root/"reports"/"tables"; figs=root/"reports"/"figures"
    tables.mkdir(parents=True,exist_ok=True); figs.mkdir(parents=True,exist_ok=True)
    quality={"rows":len(raw),"columns":len(raw.columns),"missing_cells":int(raw.isna().sum().sum()),"duplicate_ids":int(raw[ID].duplicated().sum()),"default_count":int(raw[TARGET].sum()),"default_rate":float(raw[TARGET].mean())}
    (tables/"data_quality.json").write_text(json.dumps(quality,indent=2),encoding="utf-8")
    dictionary=pd.DataFrame({"field":raw.columns,"dtype":[str(raw[c].dtype) for c in raw],"missing":raw.isna().sum().values,"unique_values":[raw[c].nunique() for c in raw],"min":[raw[c].min() for c in raw],"max":[raw[c].max() for c in raw]})
    dictionary.to_csv(root/"docs"/"data_dictionary_observed.csv",index=False)
    # Preserve unusual-but-documented source codes and attach Wilson intervals to group rates.
    coded=[]
    for col in CATEGORY_COLUMNS + PAY_COLUMNS:
        for code,g in raw.groupby(col,observed=True):
            lo,hi=_ci(g[TARGET].sum(),len(g))
            coded.append({"field":col,"source_code":int(code),"n":len(g),"defaults":int(g[TARGET].sum()),"default_rate":float(g[TARGET].mean()),"wilson_95_low":lo,"wilson_95_high":hi})
    pd.DataFrame(coded).to_csv(tables/"source_code_default_rates.csv",index=False)
    ageband=pd.cut(raw.age,[17,25,35,45,55,120],labels=["18-25","26-35","36-45","46-55","56+"])
    segment=[]
    for name,series in [("sex",raw.sex),("education",raw.education),("marriage",raw.marriage),("age_band",ageband)]:
        for value,idx in series.groupby(series,observed=True).groups.items():
            part=raw.loc[idx]; lo,hi=_ci(part[TARGET].sum(),len(part))
            segment.append({"field":name,"group":str(value),"n":len(part),"defaults":int(part[TARGET].sum()),"default_rate":float(part[TARGET].mean()),"wilson_95_low":lo,"wilson_95_high":hi})
    pd.DataFrame(segment).to_csv(tables/"demographic_default_rates_ci.csv",index=False)
    # Descriptive figures.
    fig,ax=plt.subplots(figsize=(6,4)); raw[TARGET].value_counts().sort_index().plot.bar(ax=ax,color=["#3478b8","#e0784d"]); ax.set(title="Next-month default target balance",xlabel="Default label (0=no, 1=yes)",ylabel="Records"); _save(fig,figs/"target_balance.png")
    fig,ax=plt.subplots(figsize=(7,4)); sns.histplot(raw.limit_bal/1000,bins=35,ax=ax,color="#3478b8"); ax.set(title="Credit limit distribution",xlabel="Credit limit (thousands of NT dollars)",ylabel="Records"); _save(fig,figs/"credit_limit_distribution.png")
    eng=engineer_features(raw); eng[TARGET]=raw[TARGET].values
    fig,ax=plt.subplots(figsize=(7,4)); sns.histplot(data=eng,x="delayed_periods",hue=TARGET,stat="probability",common_norm=False,discrete=True,element="step",fill=False,ax=ax); ax.set(title="Recorded delay periods by next-month outcome",xlabel="Periods with repayment status > 0",ylabel="Within-outcome share"); _save(fig,figs/"delay_history_by_default.png")
    sex=raw.groupby("sex",observed=True)[TARGET].agg(n="size",defaults="sum",default_rate="mean").reset_index(); sex.to_csv(tables/"sex_default_rates.csv",index=False)
    fig,ax=plt.subplots(figsize=(6,4)); sns.barplot(data=sex,x="sex",y="default_rate",color="#3478b8",ax=ax); ax.set(title="Observed default rate by source sex code",xlabel="Sex code (1=male, 2=female per UCI)",ylabel="Default rate"); _save(fig,figs/"default_rate_by_sex.png")
    fig,ax=plt.subplots(figsize=(8,6)); sns.heatmap(eng.select_dtypes(include=np.number).corr(),cmap="vlag",center=0,ax=ax); ax.set_title("Numeric associations (descriptive)"); _save(fig,figs/"correlation_heatmap.png")
    # Univariate tests with Holm adjustment, interpreted as exploratory association.
    assoc=[]
    for col in raw.columns:
        if col in [ID,TARGET]: continue
        g0=raw.loc[raw[TARGET].eq(0),col]; g1=raw.loc[raw[TARGET].eq(1),col]
        if col in CATEGORY_COLUMNS or col in PAY_COLUMNS:
            tab=pd.crosstab(raw[col],raw[TARGET]); stat,pv,_,_=chi2_contingency(tab); den=tab.to_numpy().sum()*max(1,min(tab.shape[0]-1,tab.shape[1]-1)); effect=float(np.sqrt(stat/den)) if den else 0.; test="Chi-square"; effect_name="Cramer's V"
        else:
            stat,pv=mannwhitneyu(g0,g1,alternative="two-sided"); effect=float(2*stat/(len(g0)*len(g1))-1); test="Mann-Whitney U"; effect_name="Rank-biserial correlation"
        assoc.append({"feature":col,"test":test,"effect":effect,"effect_measure":effect_name,"p_value":pv})
    a=pd.DataFrame(assoc); a["p_adjusted_holm"]=multipletests(a.p_value,method="holm")[1]; a.sort_values("p_adjusted_holm").to_csv(tables/"univariate_associations.csv",index=False)
    # Bootstrap descriptive difference between source sex codes.
    rng=np.random.default_rng(SEED); s1=raw.loc[raw.sex.eq(1),TARGET].to_numpy(); s2=raw.loc[raw.sex.eq(2),TARGET].to_numpy()
    boots=np.array([rng.choice(s2,len(s2),True).mean()-rng.choice(s1,len(s1),True).mean() for _ in range(2500)])
    (tables/"sex_rate_difference.json").write_text(json.dumps({"contrast":"sex code 2 minus sex code 1","difference":float(s2.mean()-s1.mean()),"bootstrap_95_low":float(np.quantile(boots,.025)),"bootstrap_95_high":float(np.quantile(boots,.975)),"replicates":2500,"seed":SEED,"interpretation":"descriptive association, not causation or a fairness conclusion"},indent=2),encoding="utf-8")
    # Reproducible training, model selection and one final held-out evaluation.
    r=fit_project(raw,root/"models"); comparison=r["comparison"]; comparison.to_csv(tables/"model_comparison.csv",index=False)
    m=r["metadata"]; p=r["test_probability"]; y=r["y_test"].to_numpy(); threshold=m["decision_threshold_validation_f1"]; pred=(p>=threshold).astype(int)
    metrics=pd.DataFrame([{ "threshold_policy":"F1 max on validation",**m["test_metrics_threshold_selected"]},{"threshold_policy":"fixed 0.50",**m["test_metrics_threshold_050"]}]); metrics.to_csv(tables/"test_metrics.csv",index=False)
    xte=r["x_test"].copy(); xte[TARGET]=y; xte["predicted_default_probability"]=p; xte["predicted_default_at_validation_threshold"]=pred
    xte["age_band"]=pd.cut(xte.age,[17,25,35,45,55,120],labels=["18-25","26-35","36-45","46-55","56+"])
    xte.to_csv(tables/"heldout_predictions.csv",index=False)
    bands=pd.cut(p,[-.001,.05,.10,.20,1.001],labels=["Lower (<5%)","Watch (5-10%)","Elevated (10-20%)","Higher (20%+)"])
    band=pd.DataFrame({"band":bands,"actual":y,"probability":p}).groupby("band",observed=False).agg(records=("actual","size"),defaults=("actual","sum"),mean_predicted_probability=("probability","mean")).reset_index(); band["observed_default_rate"]=band.defaults/band.records.replace(0,np.nan); band.to_csv(tables/"risk_band_performance.csv",index=False)
    groups=[]
    for col in ["sex","education","age_band"]:
        for key,g in xte.assign(_actual=y,_pred=pred).groupby(col,observed=True):
            pos=g._pred.eq(1); actual=g._actual.eq(1); neg=~actual
            groups.append({"field":col,"group":str(key),"n":len(g),"defaults":int(actual.sum()),"predicted_positive":int(pos.sum()),"default_rate":float(actual.mean()),"recall":float((pos&actual).sum()/actual.sum()) if actual.sum() else np.nan,"false_positive_rate":float((pos&neg).sum()/neg.sum()) if neg.sum() else np.nan,"precision":float((pos&actual).sum()/pos.sum()) if pos.sum() else np.nan})
    pd.DataFrame(groups).to_csv(tables/"subgroup_performance.csv",index=False)
    # Demographic exclusion sensitivity for logistic regression, fixed feature policy.
    from sklearn.model_selection import train_test_split
    xx=engineer_features(raw); yy=raw[TARGET]
    xt,xhold,yt,yhold=train_test_split(xx,yy,test_size=.2,stratify=yy,random_state=SEED); xtr,xv,ytr,yv=train_test_split(xt,yt,test_size=.25,stratify=yt,random_state=SEED)
    from sklearn.metrics import average_precision_score,roc_auc_score
    sens=[]
    for label,cols in [("Demographics included",list(xtr.columns)),("Sex, age, education, and marital status excluded",[c for c in xtr if c not in ["sex","age","education","marriage"]])]:
        mdl=candidate_models(cols)["Logistic regression"]; mdl.fit(xtr[cols],ytr); pp=mdl.predict_proba(xv[cols])[:,1]
        sens.append({"feature_policy":label,"validation_pr_auc":average_precision_score(yv,pp),"validation_roc_auc":roc_auc_score(yv,pp)})
    pd.DataFrame(sens).to_csv(tables/"demographic_sensitivity.csv",index=False)
    # Diagnostic plots on untouched test set.
    fig,ax=plt.subplots(figsize=(5.5,4.5)); ConfusionMatrixDisplay.from_predictions(y,pred,display_labels=["No default","Default"],cmap="Blues",ax=ax,colorbar=False); ax.set_title("Held-out confusion matrix"); _save(fig,figs/"confusion_matrix.png")
    fpr,tpr,_=roc_curve(y,p); fig,ax=plt.subplots(figsize=(5.5,4.5)); ax.plot(fpr,tpr,label=f"ROC-AUC {m['test_metrics_threshold_selected']['roc_auc']:.3f}"); ax.plot([0,1],[0,1],"--",c="gray"); ax.set(xlabel="False-positive rate",ylabel="True-positive rate",title="Held-out ROC curve"); ax.legend(); _save(fig,figs/"roc_curve.png")
    precision,recall,_=precision_recall_curve(y,p); fig,ax=plt.subplots(figsize=(5.5,4.5)); ax.plot(recall,precision,label=f"PR-AUC {m['test_metrics_threshold_selected']['pr_auc']:.3f}"); ax.axhline(np.mean(y),ls="--",c="gray",label="Prevalence"); ax.set(xlabel="Recall",ylabel="Precision",title="Held-out precision-recall curve"); ax.legend(); _save(fig,figs/"precision_recall_curve.png")
    observed,prob=calibration_curve(y,p,n_bins=10,strategy="quantile"); fig,ax=plt.subplots(figsize=(5.5,4.5)); ax.plot(prob,observed,"o-",label="Model"); ax.plot([0,1],[0,1],"--",c="gray"); ax.set(xlabel="Mean predicted probability",ylabel="Observed default fraction",title="Held-out calibration"); ax.legend(); _save(fig,figs/"calibration_curve.png")
    imp=permutation_importance(r["model"],r["x_valid"],r["y_valid"],scoring="average_precision",n_repeats=6,random_state=SEED,n_jobs=1)
    importance=pd.DataFrame({"feature":r["x_valid"].columns,"importance_mean":imp.importances_mean,"importance_sd":imp.importances_std}).sort_values("importance_mean",ascending=False); importance.to_csv(tables/"permutation_importance.csv",index=False)
    fig,ax=plt.subplots(figsize=(7.5,5.5)); top=importance.head(15).sort_values("importance_mean"); ax.barh(top.feature,top.importance_mean,xerr=top.importance_sd,color="#3478b8"); ax.set(xlabel="Validation PR-AUC drop after permutation",title="Permutation importance: model reliance, not causes"); _save(fig,figs/"permutation_importance.png")
    shap_status="SHAP not run; permutation importance available"
    try:
        import shap
        prep=r["model"].named_steps["prep"]; est=r["model"].named_steps["model"]
        z=prep.transform(r["x_valid"].iloc[:250]); z=z.toarray() if hasattr(z,"toarray") else np.asarray(z)
        sv=shap.TreeExplainer(est).shap_values(z)
        if isinstance(sv,list): sv=sv[-1]
        sv=np.asarray(sv); sv=sv[:,:,-1] if sv.ndim==3 else sv
        shap.summary_plot(sv,z,feature_names=prep.get_feature_names_out(),show=False,max_display=15); plt.gcf().set_size_inches(8,6); plt.title("SHAP explanation on validation sample"); _save(plt.gcf(),figs/"shap_summary.png"); shap_status="Tree SHAP summary calculated on up to 250 validation records"
    except Exception as e: shap_status=f"SHAP unavailable for selected model ({type(e).__name__}); permutation importance retained"
    (tables/"shap_status.txt").write_text(shap_status,encoding="utf-8")
    tm=m["test_metrics_threshold_selected"]
    report=f"""# Credit Default Risk Prediction & Portfolio Risk Analytics

## Executive summary

This exploratory analysis uses {len(raw):,} historical Taiwan credit-card records from UCI. The selected model is **{m['model']}**. On the untouched {len(y):,}-record stratified test set it achieved PR-AUC **{tm['pr_auc']:.3f}**, ROC-AUC **{tm['roc_auc']:.3f}**, recall **{tm['recall']:.3f}**, precision **{tm['precision']:.3f}**, and Brier score **{tm['brier']:.3f}** at a validation-selected F1 threshold of **{threshold:.3f}**. Fixed 0.50 results are included in `tables/test_metrics.csv`.

These are historical sample results, not future-period validation, a lending decision rule, or evidence of fair lending. The threshold is a technical demonstration setting, not an economic optimum.

## Data and quality

The source file contains {len(raw):,} rows and 23 documented predictors, plus an anonymized ID and binary target. Missing cells: **{quality['missing_cells']}**; duplicate IDs: **{quality['duplicate_ids']}**; recorded defaults: **{quality['default_count']:,} ({quality['default_rate']:.1%})**. ID is excluded from all model inputs. Nonstandard source codes are preserved as categories rather than assigned unverified meanings. See `../docs/data_dictionary_observed.csv` and `tables/data_quality.json`.

UCI documents monthly repayment status, bill statements, and payments from April through September 2005. Engineered summaries use those six past periods only. Data is split approximately 60/20/20 for training, validation, and final testing. Validation selects the candidate and demonstration threshold; the held-out test is evaluated after choices are fixed. All transforms are fit inside pipelines. Random Forest CV is used for tuning and clearly labeled as selection CV, not as an unbiased performance estimate.

## Exploratory and statistical analysis

The notebooks and figures show default prevalence, credit limits, repayment patterns, demographic rates, and numeric associations. Univariate tests use chi-square/Cramer's V for coded categories and Mann-Whitney/rank-biserial correlation for numeric fields; p-values are Holm-adjusted. Wilson confidence intervals for source-code and demographic default rates and a bootstrap interval for the source-coded sex-rate contrast are reported as descriptive uncertainty summaries. Statistical significance does not establish practical impact or causality.

![Target balance](figures/target_balance.png)

![Repayment history](figures/delay_history_by_default.png)

## Model performance and calibration

Candidate models include a prior baseline, logistic regression, decision tree, random forest, and histogram gradient boosting. PR-AUC is emphasized because defaults are the minority outcome. ROC-AUC, precision, recall, F1, confusion counts, Brier score, and calibration are also reported. See `tables/model_comparison.csv`, `tables/test_metrics.csv`, and `figures/`.

![Precision recall](figures/precision_recall_curve.png)

![Calibration](figures/calibration_curve.png)

Risk bands are probability summaries, not credit grades. Subgroup metrics include counts; undefined recall/precision remain blank. Zero-event and small groups cannot establish fairness. A validation-only logistic comparison with/without sex and age is a sensitivity check, not a fairness certification. Removing these fields cannot rule out proxy effects.

Permutation importance describes model reliance, not causal effects. {shap_status}.

## Portfolio scenario and responsible use

Probability of default is not expected loss. Expected loss calculations require exposure at default (EAD) and loss given default (LGD): **PD × EAD × LGD**. The source does not provide verified exposure, recovery, or modern portfolio composition. The app uses only explicitly labeled hypothetical assumptions for an arithmetic illustration; it does not estimate actual losses or ROI.

The dataset is historical and drawn from Taiwanese credit-card clients; it cannot establish performance for Kenyan applicants. The app is a portfolio demonstration only. Do not use it to approve or decline real applications or make other high-impact decisions. Group differences are descriptive, not a complete fairness analysis.

## Reproducibility

From the project root, install `requirements.txt`, then run `python scripts/run_analysis.py`. Seed: 2026. Dataset attribution and license are in `DATA_SOURCE.md`.
"""
    (root/"reports"/"analysis_report.md").write_text(report,encoding="utf-8")
    return r
