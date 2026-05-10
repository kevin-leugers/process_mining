"""
Exploratory Data Analysis for the CoverMyMeds master dataset.
Produces charts saved to outputs/figures/.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]


def run_eda(master: pd.DataFrame):
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)

    _schema_summary(master)
    _missing_values(master)
    _distribution_overview(master)
    _rejection_code_analysis(master)
    _pa_approval_analysis(master)
    _temporal_analysis(master)
    _correlation_heatmap(master)

    print("\n[EDA] Complete. All figures saved to outputs/figures/")


def _schema_summary(df):
    print(f"\nShape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print("\nColumn overview:")
    for col in df.columns:
        n_unique = df[col].nunique()
        n_null   = df[col].isna().sum()
        dtype    = df[col].dtype
        sample   = df[col].dropna().head(3).tolist()
        print(f"  {col:<35} dtype={str(dtype):<10} unique={n_unique:<8} nulls={n_null:<8} sample={sample}")


def _missing_values(df):
    missing = df.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        print("\n[EDA] No missing values found.")
        return

    fig, ax = plt.subplots(figsize=(9, max(3, len(missing) * 0.5)))
    missing.plot(kind="barh", ax=ax, color="#d62728", edgecolor="white")
    ax.set_xlabel("Missing Rate")
    ax.set_title("Missing Value Rates by Column", fontsize=13)
    for i, v in enumerate(missing.values):
        ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "missing_values.png"), dpi=150)
    plt.close(fig)
    print(f"\n[EDA] Missing value chart saved. {len(missing)} columns have nulls.")


def _distribution_overview(df):
    drug_col  = _find_col(df, ["drug"])
    payer_col = _find_col(df, ["bin", "payer"])
    rej_col   = _find_col(df, ["reject_code", "rejection_code"])

    fig = plt.figure(figsize=(15, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig)

    if drug_col:
        ax = fig.add_subplot(gs[0])
        vc = df[drug_col].value_counts()
        ax.bar(vc.index.astype(str), vc.values, color=PALETTE[:len(vc)], edgecolor="white")
        ax.set_title("Prescriptions by Drug", fontsize=12)
        ax.set_xlabel("Drug")
        ax.set_ylabel("Count")
        for i, v in enumerate(vc.values):
            ax.text(i, v + vc.max()*0.01, f"{v:,}", ha="center", fontsize=9)

    if payer_col:
        ax = fig.add_subplot(gs[1])
        vc = df[payer_col].value_counts()
        ax.bar(vc.index.astype(str), vc.values, color=PALETTE[:len(vc)], edgecolor="white")
        ax.set_title("Prescriptions by Payer (BIN)", fontsize=12)
        ax.set_xlabel("Payer BIN")
        ax.set_ylabel("Count")
        plt.sca(ax)
        plt.xticks(rotation=30, ha="right")

    if rej_col:
        ax = fig.add_subplot(gs[2])
        df_rej = df[df[rej_col].notna()]
        vc = df_rej[rej_col].value_counts()
        labels = {70: "Non-Formulary\n(70)", 75: "PA Required\n(75)", 76: "Plan Limits\n(76)"}
        vc.index = [labels.get(int(k), str(k)) for k in vc.index]
        ax.bar(vc.index.astype(str), vc.values, color=["#d62728","#ff7f0e","#9467bd"], edgecolor="white")
        ax.set_title("Rejection Code Distribution", fontsize=12)
        ax.set_xlabel("Rejection Code")
        ax.set_ylabel("Count")

    fig.suptitle("CoverMyMeds Dataset — Key Distributions", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "eda_distributions.png"), dpi=150)
    plt.close(fig)
    print("\n[EDA] Distribution overview saved.")


def _rejection_code_analysis(df):
    rej_col   = _find_col(df, ["reject_code", "rejection_code"])
    payer_col = _find_col(df, ["bin", "payer"])
    drug_col  = _find_col(df, ["drug"])

    if not all([rej_col, payer_col, drug_col]):
        return

    df_rej = df[df[rej_col].notna()].copy()
    df_rej[rej_col] = df_rej[rej_col].astype(int).astype(str)

    pivot = df_rej.groupby([payer_col, rej_col]).size().unstack(fill_value=0)
    pivot_pct = pivot.div(pivot.sum(axis=1), axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    pivot_pct.plot(kind="bar", ax=axes[0], color=["#d62728", "#ff7f0e", "#9467bd"],
                   edgecolor="white", width=0.7)
    axes[0].set_title("Rejection Code Mix by Payer", fontsize=12)
    axes[0].set_xlabel("Payer (BIN)")
    axes[0].set_ylabel("Share of Rejections")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=30, ha="right")
    axes[0].legend(title="Rejection Code")

    pivot2 = df_rej.groupby([drug_col, rej_col]).size().unstack(fill_value=0)
    pivot2_pct = pivot2.div(pivot2.sum(axis=1), axis=0)
    pivot2_pct.plot(kind="bar", ax=axes[1], color=["#d62728", "#ff7f0e", "#9467bd"],
                    edgecolor="white", width=0.7)
    axes[1].set_title("Rejection Code Mix by Drug", fontsize=12)
    axes[1].set_xlabel("Drug")
    axes[1].set_ylabel("Share of Rejections")
    axes[1].legend(title="Rejection Code")

    fig.suptitle("Rejection Pattern Deep Dive", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "rejection_analysis.png"), dpi=150)
    plt.close(fig)
    print("[EDA] Rejection code analysis saved.")


def _pa_approval_analysis(df):
    pa_col    = _find_col(df, ["pa_approved", "approved_pa", "pa_approval"])
    drug_col  = _find_col(df, ["drug"])
    payer_col = _find_col(df, ["bin", "payer"])
    dx_col    = _find_col(df, ["correct_diagnosis"])
    tried_col = _find_col(df, ["tried_and_failed"])
    contra_col= _find_col(df, ["contraindication", "contraindications"])

    if not pa_col:
        return

    df_pa = df[df[pa_col].notna()].copy()
    df_pa[pa_col] = pd.to_numeric(df_pa[pa_col], errors="coerce")

    overall_rate = df_pa[pa_col].mean()
    print(f"\n[EDA] Overall PA Approval Rate: {overall_rate:.3f} ({overall_rate:.1%})")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ax, col in zip(axes, [drug_col, payer_col, dx_col]):
        if col:
            rates = df_pa.groupby(col)[pa_col].mean().sort_values()
            colors = ["#d62728" if v < overall_rate else "#2ca02c" for v in rates.values]
            ax.barh(rates.index.astype(str), rates.values, color=colors, edgecolor="white")
            ax.axvline(overall_rate, color="black", linestyle="--", linewidth=1.5,
                       label=f"Overall: {overall_rate:.2%}")
            ax.set_xlabel("PA Approval Rate")
            ax.set_title(f"PA Approval Rate by {col}", fontsize=11)
            ax.set_xlim(0, 1)
            ax.legend(fontsize=8)

    fig.suptitle("Prior Authorization Approval Rate Analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "pa_approval_rates.png"), dpi=150)
    plt.close(fig)
    print("[EDA] PA approval rate analysis saved.")


def _temporal_analysis(df):
    if "claim_date" not in df.columns:
        return

    df_t = df.copy()
    df_t["claim_date"] = pd.to_datetime(df_t["claim_date"], errors="coerce")
    df_t = df_t.dropna(subset=["claim_date"])

    if df_t.empty:
        return

    df_t["year_month"] = df_t["claim_date"].dt.to_period("M")
    monthly = df_t.groupby("year_month").size()

    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly.index.astype(str), monthly.values,
            color="#1f77b4", linewidth=2, marker="o", markersize=3)
    ax.fill_between(monthly.index.astype(str), monthly.values, alpha=0.15, color="#1f77b4")
    ax.set_xlabel("Month")
    ax.set_ylabel("Claim Volume")
    ax.set_title("Monthly Prescription Claim Volume (2016–2018)", fontsize=13)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "temporal_volume.png"), dpi=150)
    plt.close(fig)
    print("[EDA] Temporal volume chart saved.")


def _correlation_heatmap(df):
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if "case_id" not in c.lower()]

    if len(numeric_cols) < 2:
        return

    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(max(6, len(numeric_cols)), max(5, len(numeric_cols) - 1)))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax, vmin=-1, vmax=1)
    ax.set_title("Feature Correlation Matrix", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)
    print("[EDA] Correlation heatmap saved.")


def _find_col(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    for c in df.columns:
        for cand in candidates:
            if cand in c.lower():
                return c
    return None
