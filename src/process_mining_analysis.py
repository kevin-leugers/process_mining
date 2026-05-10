"""
Process mining analyses:
  - Process Discovery (Heuristic Miner, Inductive Miner)
  - Conformance Checking (token-based replay)
  - Performance Analysis (bottleneck heatmap, cycle times)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import os
import pm4py
from pm4py.algo.discovery.heuristics import algorithm as heuristics_miner
from pm4py.algo.discovery.inductive import algorithm as inductive_miner
from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
from pm4py.algo.evaluation.replay_fitness import algorithm as replay_fitness
from pm4py.statistics.traces.generic.log import case_statistics
from pm4py.visualization.heuristics_net import visualizer as hn_visualizer
from pm4py.visualization.petri_net import visualizer as pn_visualizer

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

PALETTE = {
    "blue":   "#1f77b4",
    "orange": "#ff7f0e",
    "green":  "#2ca02c",
    "red":    "#d62728",
    "purple": "#9467bd",
}


# ─────────────────────────────────────────────────────────────
# 1. PROCESS DISCOVERY
# ─────────────────────────────────────────────────────────────

def discover_heuristic_net(log_df):
    """Heuristic Miner — tolerates noise, shows dependency strengths."""
    print("\n[Discovery] Running Heuristic Miner ...")
    formatted = pm4py.format_dataframe(
        log_df.copy(),
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )
    event_log = pm4py.convert_to_event_log(formatted)
    heu_net = heuristics_miner.apply_heu(
        event_log,
        parameters={
            heuristics_miner.Variants.CLASSIC.value.Parameters.DEPENDENCY_THRESH: 0.5,
        },
    )
    gviz = hn_visualizer.apply(heu_net)
    path = os.path.join(FIGURES_DIR, "heuristic_net.png")
    hn_visualizer.save(gviz, path)
    print(f"  Heuristic net saved → {path}")
    return heu_net, event_log


def discover_inductive_petri(event_log):
    """Inductive Miner — produces sound, complete Petri net."""
    print("\n[Discovery] Running Inductive Miner ...")
    net, im, fm = inductive_miner.apply(event_log)
    gviz = pn_visualizer.apply(net, im, fm)
    path = os.path.join(FIGURES_DIR, "petri_net_inductive.png")
    pn_visualizer.save(gviz, path)
    print(f"  Petri net saved → {path}")
    return net, im, fm


# ─────────────────────────────────────────────────────────────
# 2. CONFORMANCE CHECKING
# ─────────────────────────────────────────────────────────────

def check_conformance(event_log, net, im, fm):
    """Token-based replay conformance against the discovered Petri net."""
    print("\n[Conformance] Token-based replay ...")
    replayed = token_replay.apply(event_log, net, im, fm)

    fitness_result = replay_fitness.evaluate(
        replayed,
        variant=replay_fitness.Variants.TOKEN_BASED,
    )
    fitness = fitness_result["average_trace_fitness"]

    # Conformant vs non-conformant case counts
    n_fit   = sum(1 for t in replayed if t["trace_is_fit"])
    n_total = len(replayed)

    print(f"  Average trace fitness : {fitness:.4f}")
    print(f"  Conformant cases      : {n_fit:,} / {n_total:,} ({100*n_fit/n_total:.1f}%)")

    # Plot fitness distribution
    fitnesses = [t["trace_fitness"] for t in replayed]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(fitnesses, bins=30, color=PALETTE["blue"], edgecolor="white", alpha=0.85)
    ax.axvline(fitness, color=PALETTE["red"], linestyle="--", linewidth=1.8,
               label=f"Mean fitness = {fitness:.3f}")
    ax.set_xlabel("Trace Fitness", fontsize=12)
    ax.set_ylabel("Number of Cases", fontsize=12)
    ax.set_title("Conformance Checking – Trace Fitness Distribution", fontsize=14)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "conformance_fitness.png"), dpi=150)
    plt.close(fig)
    print(f"  Fitness histogram saved.")

    return replayed, fitness


# ─────────────────────────────────────────────────────────────
# 3. PERFORMANCE ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_cycle_times(log_df):
    """Case duration from first to last event, segmented by outcome."""
    print("\n[Performance] Cycle time analysis ...")

    grp = log_df.groupby("case:concept:name")["time:timestamp"]
    durations = (grp.max() - grp.min()).dt.total_seconds() / 3600  # hours

    # Determine outcome for each case
    outcomes = (
        log_df.groupby("case:concept:name")["concept:name"]
        .apply(lambda acts: _case_outcome(acts.tolist()))
    )

    dur_df = pd.DataFrame({"duration_h": durations, "outcome": outcomes}).dropna()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Boxplot by outcome
    order = sorted(dur_df["outcome"].unique())
    colors = [PALETTE["green"], PALETTE["red"], PALETTE["orange"]][:len(order)]
    dur_df.boxplot(column="duration_h", by="outcome", ax=axes[0],
                   patch_artist=True,
                   medianprops=dict(color="black", linewidth=2))
    axes[0].set_title("Cycle Time by Process Outcome", fontsize=13)
    axes[0].set_xlabel("Outcome")
    axes[0].set_ylabel("Duration (hours)")
    plt.sca(axes[0])
    plt.xticks(rotation=15, ha="right")

    # Overall histogram
    axes[1].hist(dur_df["duration_h"].clip(upper=200), bins=40,
                 color=PALETTE["blue"], edgecolor="white", alpha=0.85)
    axes[1].set_xlabel("Duration (hours)", fontsize=12)
    axes[1].set_ylabel("Cases", fontsize=12)
    axes[1].set_title("Overall Case Duration Distribution", fontsize=13)

    fig.suptitle("Process Performance – Cycle Times", fontsize=15, y=1.01)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "cycle_times.png"), dpi=150)
    plt.close(fig)

    summary = dur_df.groupby("outcome")["duration_h"].describe().round(2)
    print(summary.to_string())
    return dur_df


def _case_outcome(activities):
    if "PA Approved" in activities:
        return "PA Approved"
    if "PA Denied" in activities:
        return "PA Denied"
    if "Claim Approved" in activities:
        return "Claim Approved"
    return "Other"


def analyse_activity_frequencies(log_df):
    """Bar chart of activity frequencies and transition heatmap."""
    print("\n[Performance] Activity frequency analysis ...")

    freq = log_df["concept:name"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(freq.index[::-1], freq.values[::-1],
                   color=PALETTE["blue"], edgecolor="white")
    for bar, val in zip(bars, freq.values[::-1]):
        ax.text(bar.get_width() + freq.max() * 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=9)
    ax.set_xlabel("Event Count", fontsize=12)
    ax.set_title("Activity Frequency in PA Workflow", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "activity_frequencies.png"), dpi=150)
    plt.close(fig)
    print(f"  Saved activity frequency chart.")
    return freq


def analyse_bottlenecks_by_segment(master_df):
    """
    Waiting time between Claim Rejection and PA Submission by payer and drug.
    Proxy for bottleneck: cases that take longest to enter the PA pathway.
    """
    print("\n[Performance] Bottleneck segmentation ...")

    # Rejection rate by payer
    payer_col = next((c for c in master_df.columns if "bin" in c.lower()), None)
    drug_col  = next((c for c in master_df.columns if "drug" in c.lower()), None)
    approved_col = next(
        (c for c in master_df.columns if c == "pharmacy_claim_approved"),
        next((c for c in master_df.columns if "approved" in c.lower() and "pa" not in c.lower()), None),
    )
    pa_col = next(
        (c for c in master_df.columns if c == "pa_approved"),
        next((c for c in master_df.columns if "pa_approved" in c.lower()), None),
    )

    if not all([payer_col, drug_col]):
        print("  Could not find payer/drug columns — skipping segmentation.")
        return

    # Rejection rate by payer
    if approved_col:
        rej_by_payer = (
            master_df.groupby(payer_col)[approved_col]
            .apply(lambda x: 1 - x.astype(int).mean())
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(8, 4))
        rej_by_payer.plot(kind="bar", ax=ax, color=PALETTE["red"], edgecolor="white")
        ax.set_ylabel("Claim Rejection Rate")
        ax.set_title("Pharmacy Claim Rejection Rate by Payer (BIN)", fontsize=13)
        ax.set_ylim(0, 1)
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "rejection_rate_by_payer.png"), dpi=150)
        plt.close(fig)

    # PA approval rate by drug × payer heatmap
    if pa_col and drug_col and payer_col:
        pivot = master_df.groupby([drug_col, payer_col])[pa_col].mean().unstack(fill_value=np.nan)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn",
                    linewidths=0.5, ax=ax, vmin=0, vmax=1,
                    cbar_kws={"label": "PA Approval Rate"})
        ax.set_title("PA Approval Rate — Drug × Payer", fontsize=13)
        ax.set_xlabel("Payer (BIN)")
        ax.set_ylabel("Drug")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "pa_approval_heatmap.png"), dpi=150)
        plt.close(fig)
        print("  Bottleneck heatmap saved.")
