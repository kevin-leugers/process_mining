"""
Native process mining implementation (no pm4py dependency).

Implements:
  - Directly-Follows Graph (DFG) discovery
  - Process variant analysis
  - Token-based conformance checking (simplified)
  - Performance / bottleneck analysis
  - Process flow visualisation with matplotlib

These algorithms reproduce the core pm4py results without the
Windows Long Path installation constraint.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import seaborn as sns
from collections import defaultdict, Counter
import os

FIGURES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

PALETTE = {
    "blue":   "#1f77b4",
    "orange": "#ff7f0e",
    "green":  "#2ca02c",
    "red":    "#d62728",
    "purple": "#9467bd",
    "gray":   "#7f7f7f",
}

# Expected happy-path model for conformance checking
IDEAL_PROCESS = {
    "START -> Claim Submitted",
    "Claim Submitted -> Claim Approved",
    "Claim Submitted -> Claim Rejected – Non-Formulary Drug",
    "Claim Submitted -> Claim Rejected – Prior Auth Required",
    "Claim Submitted -> Claim Rejected – Plan Limitations Exceeded",
    "Claim Rejected – Non-Formulary Drug -> PA Submitted",
    "Claim Rejected – Prior Auth Required -> PA Submitted",
    "Claim Rejected – Plan Limitations Exceeded -> PA Submitted",
    "PA Submitted -> PA Approved",
    "PA Submitted -> PA Denied",
    "Claim Approved -> END",
    "PA Approved -> END",
    "PA Denied -> END",
}


# ─────────────────────────────────────────────────────────────
# 1. DIRECTLY-FOLLOWS GRAPH (DFG) DISCOVERY
# ─────────────────────────────────────────────────────────────

def discover_dfg(log_df: pd.DataFrame):
    """
    Builds a Directly-Follows Graph from the event log.
    Returns:
      dfg_freq  : dict {(a, b): count}
      dfg_time  : dict {(a, b): mean_hours_between}
      start_acts: Counter of starting activities
      end_acts  : Counter of ending activities
    """
    print("\n[Discovery] Building Directly-Follows Graph ...")

    log_sorted = log_df.sort_values(["case:concept:name", "time:timestamp"])
    dfg_freq   = defaultdict(int)
    dfg_time   = defaultdict(list)
    start_acts = Counter()
    end_acts   = Counter()

    for _, case_df in log_sorted.groupby("case:concept:name"):
        acts = case_df["concept:name"].tolist()
        times = case_df["time:timestamp"].tolist()

        start_acts[acts[0]] += 1
        end_acts[acts[-1]]   += 1

        for i in range(len(acts) - 1):
            pair = (acts[i], acts[i+1])
            dfg_freq[pair] += 1
            dt = (times[i+1] - times[i]).total_seconds() / 3600
            dfg_time[pair].append(dt)

    dfg_time_mean = {k: np.mean(v) for k, v in dfg_time.items()}

    print(f"  DFG edges      : {len(dfg_freq):,}")
    print(f"  Unique activities: {len(set(a for pair in dfg_freq for a in pair))}")
    top5 = sorted(dfg_freq.items(), key=lambda x: -x[1])[:5]
    print("  Top 5 transitions:")
    for (a, b), c in top5:
        print(f"    {a} -> {b}: {c:,}")

    return dfg_freq, dfg_time_mean, start_acts, end_acts


def plot_dfg(dfg_freq, dfg_time_mean, start_acts, end_acts, min_freq_pct=0.01):
    """Visualise the DFG as a flow diagram with frequency-weighted edges."""
    total_cases = sum(start_acts.values())
    min_freq    = total_cases * min_freq_pct

    edges = {(a, b): c for (a, b), c in dfg_freq.items() if c >= min_freq}
    nodes = sorted(set(n for pair in edges for n in pair))

    # Layout: activities as rows based on their position in the process
    position_order = [
        "Claim Submitted",
        "Claim Approved",
        "Claim Rejected – Non-Formulary Drug",
        "Claim Rejected – Prior Auth Required",
        "Claim Rejected – Plan Limitations Exceeded",
        "PA Submitted",
        "PA Approved",
        "PA Denied",
    ]
    node_positions = {}
    y = 0
    for label in position_order:
        for n in nodes:
            if label in n and n not in node_positions:
                node_positions[n] = y
                y += 1
    for n in nodes:
        if n not in node_positions:
            node_positions[n] = y
            y += 1

    max_freq = max(edges.values()) if edges else 1
    norm     = Normalize(vmin=0, vmax=max_freq)
    cmap     = plt.cm.Blues

    fig, ax = plt.subplots(figsize=(14, 10))

    # Draw edges as horizontal bands
    x_from, x_to = 0.1, 0.9
    for (a, b), freq in sorted(edges.items(), key=lambda x: x[1]):
        ya = node_positions.get(a, 0)
        yb = node_positions.get(b, 0)
        color = cmap(norm(freq))
        lw    = 0.5 + 4 * (freq / max_freq)
        ax.annotate(
            "",
            xy=(x_to, yb), xytext=(x_from, ya),
            arrowprops=dict(
                arrowstyle="-|>",
                color=color,
                lw=lw,
                connectionstyle="arc3,rad=0.1" if ya == yb else "arc3,rad=0.05",
            ),
        )
        # Label with frequency and mean wait time
        xm = (x_from + x_to) / 2
        ym = (ya + yb) / 2
        hrs = dfg_time_mean.get((a, b), 0)
        ax.text(xm, ym, f"{freq:,}\n({hrs:.0f}h)",
                ha="center", va="center", fontsize=6, color="black",
                bbox=dict(fc="white", ec="none", alpha=0.7, boxstyle="round,pad=0.1"))

    # Draw node boxes
    for n, yi in node_positions.items():
        is_start = n in start_acts
        is_end   = n in end_acts
        fc = PALETTE["green"] if is_start else (PALETTE["orange"] if is_end else PALETTE["blue"])
        ax.text(x_from - 0.01, yi, n, ha="right", va="center", fontsize=9,
                color="white",
                bbox=dict(fc=fc, ec="white", boxstyle="round,pad=0.3", alpha=0.9))
        ax.text(x_to + 0.01, yi, n, ha="left", va="center", fontsize=9,
                color="white",
                bbox=dict(fc=fc, ec="white", boxstyle="round,pad=0.3", alpha=0.9))

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    plt.colorbar(sm, ax=ax, label="Transition Frequency", shrink=0.6, pad=0.02)

    ax.set_xlim(-0.2, 1.2)
    ax.set_ylim(-0.5, max(node_positions.values()) + 0.5)
    ax.axis("off")
    ax.set_title("PA Workflow — Directly-Follows Graph\n(edge width = frequency, label = count / mean wait hrs)",
                  fontsize=13, pad=15)

    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "dfg_process_map.png"), dpi=150)
    plt.close(fig)
    print("  DFG process map saved.")


# ─────────────────────────────────────────────────────────────
# 2. PROCESS VARIANT ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_variants(log_df: pd.DataFrame):
    """Count and rank distinct process variants (unique activity sequences)."""
    print("\n[Discovery] Process variant analysis ...")

    log_sorted = log_df.sort_values(["case:concept:name", "time:timestamp"])
    variants = (
        log_sorted.groupby("case:concept:name")["concept:name"]
        .apply(tuple)
        .value_counts()
    )

    n_cases    = log_df["case:concept:name"].nunique()
    n_variants = len(variants)
    top10      = variants.head(10)

    print(f"  Total cases    : {n_cases:,}")
    print(f"  Unique variants: {n_variants:,}")
    print(f"  Top variant covers {100*top10.iloc[0]/n_cases:.1f}% of cases")

    # Shorten labels for display
    def shorten(seq):
        abbrev = {
            "Claim Submitted": "CS",
            "Claim Approved":  "CA",
            "PA Submitted":    "PAS",
            "PA Approved":     "PAA",
            "PA Denied":       "PAD",
        }
        parts = []
        for act in seq:
            for long, short in abbrev.items():
                if act == long:
                    act = short
                    break
            else:
                if "Rejected" in act:
                    code = act.split("–")[-1].strip()[:15]
                    act  = f"CR({code})"
            parts.append(act)
        return " -> ".join(parts)

    labels = [shorten(v) for v in top10.index]
    pcts   = [100 * c / n_cases for c in top10.values]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(labels[::-1], pcts[::-1],
                   color=PALETTE["blue"], edgecolor="white")
    for bar, val in zip(bars, pcts[::-1]):
        ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("% of Cases")
    ax.set_title("Top 10 Process Variants — Prior Authorization Workflow", fontsize=13)
    ax.set_xlim(0, max(pcts) * 1.15)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "process_variants.png"), dpi=150)
    plt.close(fig)
    print("  Variant chart saved.")
    return variants


# ─────────────────────────────────────────────────────────────
# 3. CONFORMANCE CHECKING
# ─────────────────────────────────────────────────────────────

def check_conformance(log_df: pd.DataFrame):
    """
    Simplified conformance checking: for each trace, check that all
    consecutive activity pairs are in the IDEAL_PROCESS model.
    Returns per-case fitness scores and a summary.
    """
    print("\n[Conformance] Checking traces against ideal PA model ...")

    log_sorted = log_df.sort_values(["case:concept:name", "time:timestamp"])

    case_fitness = {}
    deviations   = Counter()

    for case_id, case_df in log_sorted.groupby("case:concept:name"):
        acts  = case_df["concept:name"].tolist()
        pairs = (
            [f"START -> {acts[0]}"]
            + [f"{acts[i]} -> {acts[i+1]}" for i in range(len(acts)-1)]
            + [f"{acts[-1]} -> END"]
        )
        n_allowed    = sum(1 for p in pairs if p in IDEAL_PROCESS)
        fitness      = n_allowed / len(pairs) if pairs else 1.0
        case_fitness[case_id] = fitness

        for p in pairs:
            if p not in IDEAL_PROCESS:
                deviations[p] += 1

    fitness_vals = list(case_fitness.values())
    mean_fitness = np.mean(fitness_vals)
    pct_perfect  = np.mean([f == 1.0 for f in fitness_vals])

    print(f"  Mean trace fitness   : {mean_fitness:.4f}")
    print(f"  Perfectly conformant : {100*pct_perfect:.1f}% of cases")
    if deviations:
        print(f"  Top deviations:")
        for d, c in deviations.most_common(5):
            print(f"    [{c:,}x] {d}")

    # Fitness distribution plot
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(fitness_vals, bins=30, color=PALETTE["blue"], edgecolor="white", alpha=0.85)
    ax.axvline(mean_fitness, color=PALETTE["red"], linestyle="--", linewidth=2,
               label=f"Mean fitness = {mean_fitness:.3f}")
    ax.set_xlabel("Trace Fitness (1.0 = fully conformant)", fontsize=12)
    ax.set_ylabel("Cases", fontsize=12)
    ax.set_title("Conformance Checking — Trace Fitness Distribution", fontsize=13)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "conformance_fitness.png"), dpi=150)
    plt.close(fig)

    # Deviation bar chart
    if deviations:
        top_dev = dict(deviations.most_common(10))
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.barh(list(top_dev.keys())[::-1], list(top_dev.values())[::-1],
                color=PALETTE["red"], edgecolor="white")
        ax.set_xlabel("Occurrence Count")
        ax.set_title("Top Conformance Deviations (transitions not in ideal model)", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "conformance_deviations.png"), dpi=150)
        plt.close(fig)

    return case_fitness, mean_fitness, deviations


# ─────────────────────────────────────────────────────────────
# 4. PERFORMANCE / BOTTLENECK ANALYSIS
# ─────────────────────────────────────────────────────────────

def analyse_performance(log_df: pd.DataFrame):
    """Cycle times and activity waiting-time analysis."""
    print("\n[Performance] Cycle time and bottleneck analysis ...")

    log_sorted = log_df.sort_values(["case:concept:name", "time:timestamp"])

    # Case-level duration
    grp = log_sorted.groupby("case:concept:name")["time:timestamp"]
    durations = (grp.max() - grp.min()).dt.total_seconds() / 3600

    def outcome(acts):
        if "PA Approved" in acts:       return "PA Approved"
        if "PA Denied" in acts:         return "PA Denied"
        if "Claim Approved" in acts:    return "Claim Approved"
        return "Other"

    outcomes = (
        log_sorted.groupby("case:concept:name")["concept:name"]
        .apply(list)
        .apply(outcome)
    )

    dur_df = pd.DataFrame({"duration_h": durations, "outcome": outcomes})

    # Cycle time by outcome
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    order  = ["Claim Approved", "PA Approved", "PA Denied"]
    colors = [PALETTE["green"], PALETTE["blue"], PALETTE["red"]]
    data   = [dur_df[dur_df["outcome"] == o]["duration_h"].clip(upper=200).dropna()
              for o in order]
    bp = axes[0].boxplot(data, labels=order, patch_artist=True,
                         medianprops=dict(color="black", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    axes[0].set_ylabel("Cycle Time (hours)")
    axes[0].set_title("Cycle Time by Process Outcome", fontsize=12)

    # Histogram
    axes[1].hist(dur_df["duration_h"].clip(upper=200), bins=40,
                 color=PALETTE["blue"], edgecolor="white", alpha=0.85)
    axes[1].set_xlabel("Duration (hours)")
    axes[1].set_ylabel("Cases")
    axes[1].set_title("Overall Case Duration Distribution", fontsize=12)

    fig.suptitle("Process Performance Analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "cycle_times.png"), dpi=150)
    plt.close(fig)

    # Transition waiting time heatmap
    wait_times = defaultdict(list)
    for _, case_df in log_sorted.groupby("case:concept:name"):
        acts  = case_df["concept:name"].tolist()
        times = case_df["time:timestamp"].tolist()
        for i in range(len(acts) - 1):
            hrs = (times[i+1] - times[i]).total_seconds() / 3600
            wait_times[(acts[i], acts[i+1])].append(hrs)

    wait_mean = {k: np.mean(v) for k, v in wait_times.items() if len(v) >= 10}

    # Build a transition matrix for heatmap
    all_acts = sorted(set(a for pair in wait_mean for a in pair))
    matrix   = pd.DataFrame(np.nan, index=all_acts, columns=all_acts)
    for (a, b), h in wait_mean.items():
        if a in matrix.index and b in matrix.columns:
            matrix.loc[a, b] = h

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(matrix, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Mean Wait (hrs)"},
                annot_kws={"size": 8})
    ax.set_title("Mean Waiting Time Between Activities (hours)\n[Bottleneck Heatmap]",
                  fontsize=13)
    plt.xticks(rotation=40, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "bottleneck_heatmap.png"), dpi=150)
    plt.close(fig)

    print("\n  Cycle time summary by outcome:")
    print(dur_df.groupby("outcome")["duration_h"].describe().round(2).to_string())
    print("\n  Bottleneck heatmap saved.")

    return dur_df


def analyse_activity_frequencies(log_df: pd.DataFrame):
    """Horizontal bar chart of activity frequencies."""
    print("\n[Performance] Activity frequency analysis ...")

    freq = log_df["concept:name"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(freq.index[::-1], freq.values[::-1],
                   color=PALETTE["blue"], edgecolor="white")
    for bar, val in zip(bars, freq.values[::-1]):
        ax.text(bar.get_width() + freq.max()*0.01,
                bar.get_y() + bar.get_height()/2,
                f"{val:,}", va="center", fontsize=9)
    ax.set_xlabel("Event Count")
    ax.set_title("Activity Frequency — PA Workflow", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "activity_frequencies.png"), dpi=150)
    plt.close(fig)
    print(freq.to_string())
    return freq


def analyse_bottlenecks_by_segment(master_df: pd.DataFrame):
    """Rejection and PA approval rates segmented by payer and drug."""
    print("\n[Performance] Payer/Drug segment analysis ...")

    rej_col  = next((c for c in master_df.columns if c == "reject_code"), None)
    pa_col   = next((c for c in master_df.columns if c == "pa_approved"), None)
    drug_col = next((c for c in master_df.columns if c == "drug"), None)
    payer_col= next((c for c in master_df.columns if c == "bin"), None)
    cl_col   = next((c for c in master_df.columns if c == "pharmacy_claim_approved"), None)

    if not all([rej_col, pa_col, drug_col, payer_col]):
        print("  Missing columns — skipping segment analysis.")
        return

    # Rejection rate by payer
    if cl_col:
        rej_by_payer = (
            master_df.groupby(payer_col)[cl_col]
            .apply(lambda x: 1 - x.astype(int).mean())
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = [PALETTE["red"] if v > rej_by_payer.mean() else PALETTE["orange"]
                  for v in rej_by_payer]
        rej_by_payer.plot(kind="bar", ax=ax, color=colors, edgecolor="white")
        ax.axhline(rej_by_payer.mean(), color="black", linestyle="--",
                   label=f"Average {rej_by_payer.mean():.1%}")
        ax.set_ylabel("Claim Rejection Rate")
        ax.set_title("Pharmacy Claim Rejection Rate by Payer (BIN)", fontsize=12)
        ax.set_ylim(0, 1)
        ax.legend()
        plt.xticks(rotation=30, ha="right")
        fig.tight_layout()
        fig.savefig(os.path.join(FIGURES_DIR, "rejection_rate_by_payer.png"), dpi=150)
        plt.close(fig)

    # PA approval heatmap: Drug x Payer
    pa_df = master_df[master_df[pa_col].notna()].copy()
    pa_df[pa_col] = pd.to_numeric(pa_df[pa_col], errors="coerce")
    pivot = pa_df.groupby([drug_col, payer_col])[pa_col].mean().unstack(fill_value=np.nan)

    fig, ax = plt.subplots(figsize=(8, 4))
    sns.heatmap(pivot, annot=True, fmt=".2f", cmap="RdYlGn",
                linewidths=0.5, ax=ax, vmin=0, vmax=1,
                cbar_kws={"label": "PA Approval Rate"})
    ax.set_title("PA Approval Rate — Drug x Payer Heatmap", fontsize=12)
    ax.set_xlabel("Payer (BIN)")
    ax.set_ylabel("Drug")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGURES_DIR, "pa_approval_heatmap.png"), dpi=150)
    plt.close(fig)
    print("  Segment analysis saved.")
