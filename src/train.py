"""
Train and evaluate the defect-prediction and root-cause models.

Two models are trained:
  1. Defect model      – binary: will this process run fail? (machine_failure)
  2. Root-cause model  – multiclass: if it fails, which mechanism? (TWF/HDF/PWF/OSF)

Usage:
    python -m src.train
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, fbeta_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import FEATURE_LABELS, MODEL_FEATURES, RAW_FEATURES, load_dataset

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
SEED = 42
ROOT_CAUSE_CLASSES = ["TWF", "HDF", "PWF", "OSF"]


def candidate_models() -> dict:
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced"),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
            n_jobs=-1, random_state=SEED,
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.05,
            random_state=SEED,
        ),
    }


def best_threshold(y_true, proba, beta: float = 2.0) -> float:
    """Threshold that maximises F-beta on the validation set only.

    beta = 2 weights recall twice as much as precision: in maintenance a
    missed failure (unplanned downtime, scrap) costs far more than an
    unnecessary inspection.
    """
    prec, rec, thr = precision_recall_curve(y_true, proba)
    b2 = beta ** 2
    fb = (1 + b2) * prec * rec / np.clip(b2 * prec + rec, 1e-9, None)
    return float(thr[np.argmax(fb[:-1])])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
        "f2": fbeta_score(y_true, pred, beta=2),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "confusion_matrix": confusion_matrix(y_true, pred).tolist(),
    }


def train_all(verbose: bool = True) -> dict:
    df, source = load_dataset()
    X, y = df[MODEL_FEATURES], df["machine_failure"]

    # 60 / 20 / 20 stratified split: train / validation (threshold) / test
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)

    results, fitted = {}, {}
    for name, model in candidate_models().items():
        model.fit(X_train, y_train)
        thr = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
        results[name] = evaluate(y_test, model.predict_proba(X_test)[:, 1], thr)
        fitted[name] = model
        if verbose:
            r = results[name]
            print(f"{name:20s} F2={r['f2']:.3f}  F1={r['f1']:.3f}  Recall={r['recall']:.3f}  "
                  f"Precision={r['precision']:.3f}  PR-AUC={r['pr_auc']:.3f}")

    best_name = max(results, key=lambda k: (results[k]["pr_auc"], results[k]["f2"]))
    best_model, best_thr = fitted[best_name], results[best_name]["threshold"]

    # Ablation: same model type, raw sensor features only (no physics features)
    baseline = clone(candidate_models()[best_name])
    baseline.fit(X_train[RAW_FEATURES], y_train)
    b_thr = best_threshold(y_val, baseline.predict_proba(X_val[RAW_FEATURES])[:, 1])
    baseline_metrics = evaluate(
        y_test, baseline.predict_proba(X_test[RAW_FEATURES])[:, 1], b_thr)
    if verbose:
        print(f"\nBest model: {best_name}  (threshold {best_thr:.3f})")
        print(f"Raw-features-only baseline F2 = {baseline_metrics['f2']:.3f}")

    # Curves for the dashboard
    proba_test = best_model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, proba_test)
    prec, rec, _ = precision_recall_curve(y_test, proba_test)

    # Global drivers of failure (permutation importance on the test set)
    perm = permutation_importance(
        best_model, X_test, y_test, scoring="average_precision",
        n_repeats=10, random_state=SEED, n_jobs=-1)
    importance = (
        pd.DataFrame({
            "feature": [FEATURE_LABELS[f] for f in MODEL_FEATURES],
            "importance": perm.importances_mean,
            "std": perm.importances_std,
        }).sort_values("importance", ascending=False)
    )

    # ---------------- Root-cause model ----------------
    single = df[df["failure_mode"].isin(ROOT_CAUSE_CLASSES)]
    Xr, yr = single[MODEL_FEATURES], single["failure_mode"]
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(
        Xr, yr, test_size=0.25, stratify=yr, random_state=SEED)
    rc_model = RandomForestClassifier(
        n_estimators=400, class_weight="balanced", random_state=SEED, n_jobs=-1)
    rc_model.fit(Xr_tr, yr_tr)
    rc_pred = rc_model.predict(Xr_te)
    rc_report = classification_report(yr_te, rc_pred, output_dict=True, zero_division=0)
    rc_labels = list(rc_model.classes_)
    rc_cm = confusion_matrix(yr_te, rc_pred, labels=rc_labels).tolist()
    if verbose:
        print(f"Root-cause model accuracy = {rc_report['accuracy']:.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": best_model, "threshold": best_thr, "name": best_name,
                 "features": MODEL_FEATURES}, MODEL_DIR / "defect_model.joblib")
    joblib.dump({"model": rc_model, "classes": rc_labels, "features": MODEL_FEATURES},
                MODEL_DIR / "rootcause_model.joblib")

    report = {
        "data_source": source,
        "n_rows": int(len(df)),
        "split": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "models": results,
        "best_model": best_name,
        "baseline_raw_features": baseline_metrics,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": prec.tolist(), "recall": rec.tolist()},
        "feature_importance": importance.to_dict(orient="records"),
        "root_cause": {"labels": rc_labels, "confusion_matrix": rc_cm,
                       "accuracy": rc_report["accuracy"],
                       "macro_f1": rc_report["macro avg"]["f1-score"],
                       "n_test": int(len(yr_te))},
    }
    with open(MODEL_DIR / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    train_all()
