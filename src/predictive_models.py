"""
Predictive modelling on the CoverMyMeds PA dataset.

Goals:
  1. Predict PA approval (binary classification)
  2. Identify the most impactful features
  3. Compare Logistic Regression, Random Forest, XGBoost
  4. Output a model-comparison report and feature importance plot
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, roc_auc_score, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay,
)
from xgboost import XGBClassifier

FIGURES_DIR  = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
MODELS_DIR   = os.path.join(os.path.dirname(__file__), "..", "outputs", "models")
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

PALETTE = {"blue": "#1f77b4", "orange": "#ff7f0e", "green": "#2ca02c", "red": "#d62728"}


# ─────────────────────────────────────────────────────────────
# Feature engineering
# ─────────────────────────────────────────────────────────────

def _find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        for cand in candidates:
            if cand in c.lower():
                return c
    return None


def prepare_features(master_df: pd.DataFrame):
    """
    Select and encode features for PA approval prediction.
    Returns X (features), y (target), feature_names.
    """
    df = master_df.copy()

    pa_col     = _find_col(df, ["pa_approved", "approved_pa", "pa_approval"])
    drug_col   = _find_col(df, ["drug"])
    payer_col  = _find_col(df, ["bin", "payer"])
    rej_col    = _find_col(df, ["reject_code", "rejection_code"])
    dx_col     = _find_col(df, ["correct_diagnosis"])
    tried_col  = _find_col(df, ["tried_and_failed"])
    contra_col = _find_col(df, ["contraindication", "contraindications"])

    required = [pa_col, drug_col, payer_col, rej_col]
    if any(c is None for c in required):
        raise ValueError(f"Cannot find required columns. Found: {df.columns.tolist()}")

    # Only keep cases that went through PA (rejected claims)
    df = df[df[rej_col].notna()].copy()

    feature_cols = []

    # Categorical: drug, payer → label-encoded (low cardinality)
    for col in [drug_col, payer_col]:
        le = LabelEncoder()
        df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))
        feature_cols.append(f"{col}_enc")

    # Rejection code as integer
    df["rejection_code_int"] = pd.to_numeric(df[rej_col], errors="coerce").fillna(0).astype(int)
    feature_cols.append("rejection_code_int")

    # Binary PA clinical flags
    for col in [dx_col, tried_col, contra_col]:
        if col:
            df[f"{col}_bin"] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
            feature_cols.append(f"{col}_bin")

    # Month/seasonality from claim_date
    if "claim_date" in df.columns:
        df["claim_month"] = pd.to_datetime(df["claim_date"], errors="coerce").dt.month.fillna(0).astype(int)
        feature_cols.append("claim_month")

    target = pd.to_numeric(df[pa_col], errors="coerce").fillna(0).astype(int)

    X = df[feature_cols].fillna(0)
    y = target

    print(f"\nFeature matrix: {X.shape}  |  Target balance: {y.mean():.3f} approval rate")
    print(f"Features: {feature_cols}")
    return X, y, feature_cols


# ─────────────────────────────────────────────────────────────
# Model training and evaluation
# ─────────────────────────────────────────────────────────────

def train_and_evaluate(X, y, feature_names):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "XGBoost":             XGBClassifier(n_estimators=200, random_state=42,
                                              eval_metric="logloss", verbosity=0),
    }

    results = {}
    fig_roc, ax_roc = plt.subplots(figsize=(8, 6))

    for name, model in models.items():
        print(f"\n[Model] Training {name} ...")
        X_tr = X_train_sc if name == "Logistic Regression" else X_train
        X_te = X_test_sc  if name == "Logistic Regression" else X_test

        model.fit(X_tr, y_train)
        probs = model.predict_proba(X_te)[:, 1]
        preds = model.predict(X_te)

        auc = roc_auc_score(y_test, probs)
        cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring="roc_auc", n_jobs=-1)

        results[name] = {
            "model":      model,
            "auc":        auc,
            "cv_auc_mean": cv_scores.mean(),
            "cv_auc_std":  cv_scores.std(),
            "report":     classification_report(y_test, preds, output_dict=True),
        }

        fpr, tpr, _ = roc_curve(y_test, probs)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")

        print(f"  ROC-AUC: {auc:.4f}  |  CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(classification_report(y_test, preds, target_names=["PA Denied", "PA Approved"]))

        joblib.dump(model, os.path.join(MODELS_DIR, f"{name.replace(' ', '_').lower()}.pkl"))

    # ROC curves
    ax_roc.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax_roc.set_xlabel("False Positive Rate", fontsize=12)
    ax_roc.set_ylabel("True Positive Rate", fontsize=12)
    ax_roc.set_title("ROC Curves — PA Approval Prediction", fontsize=14)
    ax_roc.legend(loc="lower right")
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(FIGURES_DIR, "roc_curves.png"), dpi=150)
    plt.close(fig_roc)

    _plot_model_comparison(results)
    _plot_feature_importance(results, feature_names)
    _plot_confusion_matrices(results, X_test, X_test_sc, y_test)

    return results


def _plot_model_comparison(results):
    names = list(results.keys())
    aucs  = [results[n]["auc"] for n in names]
    cv_m  = [results[n]["cv_auc_mean"] for n in names]
    cv_s  = [results[n]["cv_auc_std"]  for n in names]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(x - 0.2, aucs, width=0.35, label="Test AUC",
                  color=PALETTE["blue"], edgecolor="white")
    ax.bar(x + 0.2, cv_m, width=0.35, yerr=cv_s, capsize=4,
           label="CV AUC (mean ± std)", color=PALETTE["orange"], edgecolor="white")
    for bar, val in zip(bars, aucs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=11)
    ax.set_ylabel("ROC-AUC")
    ax.set_ylim(0.5, 1.05)
    ax.set_title("Model Comparison — PA Approval Prediction", fontsize=14)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "model_comparison.png"), dpi=150)
    plt.close(fig)


def _plot_feature_importance(results, feature_names):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax, model_name in zip(axes, ["Random Forest", "XGBoost"]):
        model = results[model_name]["model"]
        imps  = model.feature_importances_
        sorted_idx = np.argsort(imps)
        ax.barh(
            [feature_names[i] for i in sorted_idx],
            imps[sorted_idx],
            color=PALETTE["blue"], edgecolor="white",
        )
        ax.set_title(f"Feature Importance – {model_name}", fontsize=12)
        ax.set_xlabel("Importance")

    fig.suptitle("What Drives PA Approval?", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "feature_importance.png"), dpi=150)
    plt.close(fig)
    print("\n  Feature importance plot saved.")


def _plot_confusion_matrices(results, X_test, X_test_sc, y_test):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, name in zip(axes, results.keys()):
        model = results[name]["model"]
        Xe    = X_test_sc if name == "Logistic Regression" else X_test
        preds = model.predict(Xe)
        cm    = confusion_matrix(y_test, preds)
        disp  = ConfusionMatrixDisplay(cm, display_labels=["PA Denied", "PA Approved"])
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name, fontsize=11)
    fig.suptitle("Confusion Matrices — PA Approval Prediction", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "confusion_matrices.png"), dpi=150)
    plt.close(fig)
