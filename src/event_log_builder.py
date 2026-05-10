"""
Constructs a process mining event log from the CoverMyMeds master DataFrame.

Prior Authorization process model (happy path):
  Claim Submitted
       -> Claim Approved                          (END)
       OR
       -> Claim Rejected (code 70/75/76)
           -> PA Submitted
               -> PA Approved                     (END)
               -> PA Denied                       (END)

Each case_id maps to one prescription journey.
Timestamps are derived from claim_date + activity-specific offsets
(the dataset is simulated, so we model realistic process delays).
"""

import pandas as pd
import os

# Realistic offsets (hours) between process steps
OFFSETS = {
    "Claim Submitted":            0,
    "Claim Approved":             2,
    "Claim Rejected":             2,
    "PA Submitted":              28,   # ~1 business day after rejection
    "PA Approved":               72,   # payer turnaround ~3 days
    "PA Denied":                 96,
}

REJECTION_CODE_LABEL = {
    70: "Non-Formulary Drug",
    75: "Prior Auth Required",
    76: "Plan Limitations Exceeded",
}


def _build_events_for_case(row):
    """Return ordered list of (activity, timestamp, attributes) for one case."""
    base = row["claim_date"] if pd.notna(row.get("claim_date")) else pd.Timestamp("2017-01-01")
    events = []

    shared = {
        "drug":  row.get("drug", "Unknown"),
        "payer": str(row.get("bin", "Unknown")),
    }

    # Step 1: Claim Submitted
    events.append(("Claim Submitted", base, shared))

    # Step 2: Claim outcome
    claim_approved = bool(row.get("pharmacy_claim_approved", 1))
    rejection_code = row.get("reject_code", row.get("rejection_code", None))

    if claim_approved or pd.isna(rejection_code):
        ts = base + pd.Timedelta(hours=OFFSETS["Claim Approved"])
        events.append(("Claim Approved", ts, shared))
    else:
        code  = int(rejection_code) if not pd.isna(rejection_code) else 0
        label = REJECTION_CODE_LABEL.get(code, f"Code {code}")
        ts    = base + pd.Timedelta(hours=OFFSETS["Claim Rejected"])
        events.append((f"Claim Rejected – {label}", ts, {**shared, "rejection_code": code}))

        # Step 3: PA Submitted
        ts_pa = base + pd.Timedelta(hours=OFFSETS["PA Submitted"])
        events.append(("PA Submitted", ts_pa, shared))

        # Step 4: PA outcome
        pa_approved = bool(row.get("pa_approved", 0)) if not pd.isna(row.get("pa_approved", None)) else False
        correct_dx  = row.get("correct_diagnosis", None)
        tried       = row.get("tried_and_failed", None)
        contra      = row.get("contraindication", row.get("contraindications", None))

        pa_attrs = {
            **shared,
            "correct_diagnosis": correct_dx,
            "tried_and_failed":  tried,
            "contraindication":  contra,
        }

        if pa_approved:
            ts_out = base + pd.Timedelta(hours=OFFSETS["PA Approved"])
            events.append(("PA Approved", ts_out, pa_attrs))
        else:
            ts_out = base + pd.Timedelta(hours=OFFSETS["PA Denied"])
            events.append(("PA Denied", ts_out, pa_attrs))

    return events


def build_event_log(master: pd.DataFrame, sample_n: int = None) -> pd.DataFrame:
    """
    Returns a flat event log DataFrame (XES column naming convention):
      case:concept:name, concept:name, time:timestamp, + attribute columns.
    """
    if sample_n:
        master = master.sample(n=min(sample_n, len(master)), random_state=42)

    rows = []
    for _, row in master.iterrows():
        for activity, ts, attrs in _build_events_for_case(row):
            rows.append({
                "case:concept:name": str(row["case_id"]),
                "concept:name":      activity,
                "time:timestamp":    ts,
                **attrs,
            })

    log_df = pd.DataFrame(rows)
    log_df["time:timestamp"] = pd.to_datetime(log_df["time:timestamp"], utc=True)
    log_df = log_df.sort_values(["case:concept:name", "time:timestamp"]).reset_index(drop=True)
    return log_df


def save_log(log_df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log_df.to_csv(path, index=False)
    n_cases  = log_df["case:concept:name"].nunique()
    n_events = len(log_df)
    print(f"Event log saved -> {path}  ({n_events:,} events, {n_cases:,} cases)")
