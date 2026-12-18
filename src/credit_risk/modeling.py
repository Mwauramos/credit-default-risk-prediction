from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from .data import CATEGORY_COLUMNS, ID, TARGET
from .features import engineer_features
SEED = 2026

def make_preprocessor(columns):
    cat = [c for c in CATEGORY_COLUMNS if c in columns]
    num = [c for c in columns if c not in cat]
    return ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ], remainder="drop")

def candidate_models(columns):
    def pipe(est): return Pipeline([("prep", make_preprocessor(columns)), ("model", est)])
    return {
        "Dummy baseline": pipe(DummyClassifier(strategy="prior")),
        "Logistic regression": pipe(LogisticRegression(max_iter=1500, class_weight="balanced", alpha=2.0)),
        "Decision tree": pipe(__import__("sklearn.tree", fromlist=["DecisionTreeClassifier"]).DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=40, class_weight="balanced", random_state=SEED)),
        "Random forest": pipe(RandomForestClassifier(n_estimators=220, min_samples_leaf=8, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        "Histogram gradient boosting": pipe(HistGradientBoostingClassifier(max_iter=180, learning_rate=0.08,
            max_leaf_nodes=15, l2_regularization=2.0, random_state=SEED)),
    }

def _metrics(y, p, threshold):
    pred = (p >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
        "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0), "brier": brier_score_loss(y, p), "threshold": threshold,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}

def best_f1_threshold(y, p):
    thresholds = np.unique(np.r_[0.0, p, 1.0])
    scores = np.array([f1_score(y, p >= t, zero_division=0) for t in thresholds])
    best = np.flatnonzero(scores == scores.max())
    return float(thresholds[best[-1]])

def stratified_split(x, y):
    x_train_full, x_test, y_train_full, y_test = train_test_split(x, y, test_size=0.20,
        stratify=y, random_state=SEED)
    x_train, x_valid, y_train, y_valid = train_test_split(x_train_full, y_train_full,
        test_size=0.25, stratify=y_train_full, random_state=SEED)
    return x_train, x_valid, x_train_full, x_test, y_train, y_valid, y_train_full, y_test

def fit_project(df: pd.DataFrame, output: str | Path, tune_rf: bool = True) -> dict:
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    engineered = engineer_features(df)
    y = df[TARGET].astype(int)
    x = engineered
    x_train, x_valid, x_train_full, x_test, y_train, y_valid, y_train_full, y_test = stratified_split(x, y)
    cv = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    rows, fitted = [], {}
    for name, estimator in candidate_models(list(x.columns)).items():
        if name == "Random forest" and tune_rf:
            params = {"model__n_estimators": [160, 240], "model__max_depth": [8, 14, None],
                      "model__min_samples_leaf": [5, 12, 24], "model__max_features": ["sqrt", 0.7]}
            search = RandomizedSearchCV(estimator, params, n_iter=3, scoring="average_precision", cv=cv,
                random_state=SEED, n_jobs=1, refit=True, return_train_score=False)
            search.fit(x_train, y_train)
            estimator = search.best_estimator_
            cv_score = float(search.best_score_)
            cv_note = "4-fold CV used for RF tuning; score is not an unbiased tuned-model estimate"
            best_params = search.best_params_
        else:
            scores = cross_validate(estimator, x_train, y_train, cv=cv, scoring="average_precision", n_jobs=1)
            cv_score = float(np.mean(scores["test_score"]))
            cv_note = "4-fold stratified CV, fixed configuration"
            best_params = {}
            estimator.fit(x_train, y_train)
        valid_p = estimator.predict_proba(x_valid)[:, 1]
        rows.append({"model": name, "cv_mean_pr_auc": cv_score, "cv_method": cv_note,
                     "validation_pr_auc": average_precision_score(y_valid, valid_p),
                     "validation_roc_auc": roc_auc_score(y_valid, valid_p), "best_parameters": json.dumps(best_params)})
        fitted[name] = estimator
    comparison = pd.DataFrame(rows).sort_values("validation_pr_auc", ascending=False).reset_index(drop=True)
    selected_name = str(comparison.iloc[0]["model"])
    threshold = best_f1_threshold(y_valid, fitted[selected_name].predict_proba(x_valid)[:, 1])
    final_model = fitted[selected_name]
    # Refit the selected configuration using train + validation. The test partition remains untouched.
    final_model.fit(x_train_full, y_train_full)
    test_p = final_model.predict_proba(x_test)[:, 1]
    test_metrics = _metrics(y_test.to_numpy(), test_p, threshold)
    fixed_metrics = _metrics(y_test.to_numpy(), test_p, 0.5)
    joblib.dump(final_model, out / "final_model.joblib")
    meta = {"model": selected_name, "feature_set": "all available predictors, with demographic sensitivity analysis",
        "decision_threshold_validation_f1": threshold, "seed": SEED,
        "features": list(x.columns), "target": TARGET,
        "split": {"train": 0.60, "validation": 0.20, "test": 0.20},
        "test_metrics_threshold_selected": test_metrics, "test_metrics_threshold_050": fixed_metrics,
        "demographic_features": CATEGORY_COLUMNS + ["age"],
        "warning": "Historical Taiwan credit-card data; portfolio illustration only, not lending advice or an approval model."}
    (out / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    comparison.to_csv(out / "model_comparison.csv", index=False)
    return {"model": final_model, "metadata": meta, "comparison": comparison,
        "x_test": x_test, "y_test": y_test, "x_valid": x_valid, "y_valid": y_valid, "test_probability": test_p}
