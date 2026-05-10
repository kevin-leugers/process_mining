"""
CoverMyMeds Prior Authorization — Process Mining Pipeline

Execution order:
  Phase 1: Data Acquisition
  Phase 2: Exploratory Data Analysis
  Phase 3: Event Log Construction
  Phase 4: Process Discovery (DFG + Variant Analysis)
  Phase 5: Conformance Checking
  Phase 6: Performance / Bottleneck Analysis
  Phase 7: Predictive Models (PA Approval)
  Phase 8: Findings Summary
"""

import sys
import os
import warnings

# Force non-interactive backend before any matplotlib import
import matplotlib
matplotlib.use("Agg")

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import pandas as pd


def banner(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}")


# ─────────────────────────────────────────────────────────────
# PHASE 1: Data Acquisition
# ─────────────────────────────────────────────────────────────
banner("PHASE 1 -- Data Acquisition")
from data_loader import download_raw, build_master

download_raw()
master = build_master(save=True)

print(f"\nMaster DataFrame: {master.shape}")
print(master.head(3).to_string())


# ─────────────────────────────────────────────────────────────
# PHASE 2: EDA
# ─────────────────────────────────────────────────────────────
banner("PHASE 2 -- Exploratory Data Analysis")
from eda import run_eda

run_eda(master)


# ─────────────────────────────────────────────────────────────
# PHASE 3: Event Log Construction
# ─────────────────────────────────────────────────────────────
banner("PHASE 3 -- Event Log Construction")
from event_log_builder import build_event_log, save_log

SAMPLE = min(50_000, len(master))
print(f"\nBuilding event log for {SAMPLE:,} cases ...")
log_df = build_event_log(master, sample_n=SAMPLE)
save_log(log_df, "outputs/logs/event_log.csv")

print(f"\nEvent log preview (first 6 events):")
print(log_df.head(6).to_string())
print(f"\nActivity value counts:")
print(log_df["concept:name"].value_counts().to_string())
print(f"\nCase count  : {log_df['case:concept:name'].nunique():,}")
print(f"Event count : {len(log_df):,}")
print(f"Date range  : {log_df['time:timestamp'].min()} to {log_df['time:timestamp'].max()}")


# ─────────────────────────────────────────────────────────────
# PHASE 4: Process Discovery
# ─────────────────────────────────────────────────────────────
banner("PHASE 4 -- Process Discovery (DFG + Variant Analysis)")
from process_mining_native import (
    discover_dfg,
    plot_dfg,
    analyse_variants,
)

dfg_freq, dfg_time, start_acts, end_acts = discover_dfg(log_df)
plot_dfg(dfg_freq, dfg_time, start_acts, end_acts)
variants = analyse_variants(log_df)

print(f"\nTop 5 process variants:")
for i, (variant, count) in enumerate(variants.head(5).items()):
    print(f"  {i+1}. ({count:,} cases) {' -> '.join(variant)}")


# ─────────────────────────────────────────────────────────────
# PHASE 5: Conformance Checking
# ─────────────────────────────────────────────────────────────
banner("PHASE 5 -- Conformance Checking")
from process_mining_native import check_conformance

case_fitness, mean_fitness, deviations = check_conformance(log_df)


# ─────────────────────────────────────────────────────────────
# PHASE 6: Performance Analysis
# ─────────────────────────────────────────────────────────────
banner("PHASE 6 -- Performance & Bottleneck Analysis")
from process_mining_native import (
    analyse_performance,
    analyse_activity_frequencies,
    analyse_bottlenecks_by_segment,
)

dur_df = analyse_performance(log_df)
freq   = analyse_activity_frequencies(log_df)
analyse_bottlenecks_by_segment(master)


# ─────────────────────────────────────────────────────────────
# PHASE 7: Predictive Models
# ─────────────────────────────────────────────────────────────
banner("PHASE 7 -- Predictive Models (PA Approval)")
from predictive_models import prepare_features, train_and_evaluate

X, y, feature_names = prepare_features(master)
results = train_and_evaluate(X, y, feature_names)


# ─────────────────────────────────────────────────────────────
# PHASE 8: Findings Summary
# ─────────────────────────────────────────────────────────────
banner("PHASE 8 -- Key Findings")

n_cases   = master.shape[0]
rej_col   = "reject_code"
pa_col    = "pa_approved"
rej_rate  = master[rej_col].notna().mean()
pa_rate   = master[pa_col].mean()

best_name, best_res = max(results.items(), key=lambda kv: kv[1]["auc"])

print(f"""
+----------------------------------------------------------+
|           PROCESS MINING FINDINGS SUMMARY               |
+----------------------------------------------------------+
|  DATASET                                                |
|   Total prescriptions  : {n_cases:>10,}                      |
|   Claim rejection rate : {rej_rate:>10.1%}                      |
|   PA approval rate     : {pa_rate:>10.1%}                      |
|                                                         |
|  PROCESS DISCOVERY                                      |
|   DFG edges discovered : {len(dfg_freq):>10,}                      |
|   Unique variants      : {len(variants):>10,}                      |
|   Top variant coverage : {100*variants.iloc[0]/SAMPLE:>9.1f}%                      |
|                                                         |
|  CONFORMANCE CHECKING                                   |
|   Mean trace fitness   : {mean_fitness:>10.4f}                      |
|                                                         |
|  PREDICTIVE MODELS (PA Approval)                        |""")

for name, res in results.items():
    star = " <-- BEST" if name == best_name else ""
    print(f"|   {name:<26}: AUC={res['auc']:.4f}{star:<12}    |")

print(f"""|                                                         |
|  CYCLE TIME (median hours)                              |""")

for outcome, grp in dur_df.groupby("outcome"):
    med = grp["duration_h"].median()
    print(f"|   {outcome:<26}: {med:>6.1f} hrs                       |")

print(f"""|                                                         |
|  OUTPUT FILES                                           |
|   outputs/figures/    -- all charts (PNG)              |
|   outputs/logs/       -- event log (CSV)               |
|   outputs/models/     -- trained models (.pkl)         |
+----------------------------------------------------------+
""")
