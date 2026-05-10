"""
Data acquisition and merging for the CoverMyMeds / ClassifyMyMeds dataset.

Source: https://github.com/domagal9/classifymymeds
Schema (star model):
  bridge.csv  -- fact table: dim_claim_id, dim_pa_id, dim_date_id
  dim_claims  -- bin, drug, reject_code, pharmacy_claim_approved
  dim_pa      -- correct_diagnosis, tried_and_failed, contraindication, pa_approved
  dim_date    -- date_val, calendar_year, calendar_month, calendar_day, ...
"""

import pandas as pd
import requests
import os

BASE_URL = "https://raw.githubusercontent.com/domagal9/classifymymeds/main/data"
FILES = {
    "dim_claims": f"{BASE_URL}/dim_claims.csv",
    "dim_pa":     f"{BASE_URL}/dim_pa.csv",
    "dim_date":   f"{BASE_URL}/dim_date.csv",
    "bridge":     f"{BASE_URL}/bridge.csv",
}
RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")


def download_raw(force=False):
    os.makedirs(RAW_DIR, exist_ok=True)
    for name, url in FILES.items():
        path = os.path.join(RAW_DIR, f"{name}.csv")
        if os.path.exists(path) and not force:
            print(f"  [cached] {name}.csv")
            continue
        print(f"  [download] {name}.csv ...")
        r = requests.get(url, timeout=60)
        r.raise_for_status()
        with open(path, "wb") as f:
            f.write(r.content)
        print(f"  [ok] {name}.csv  ({len(r.content):,} bytes)")


def load_raw():
    dfs = {}
    for name in FILES:
        path = os.path.join(RAW_DIR, f"{name}.csv")
        dfs[name] = pd.read_csv(path)
    return dfs["dim_claims"], dfs["dim_pa"], dfs["dim_date"], dfs["bridge"]


def build_master(save=True):
    """
    Star-schema join:
      bridge (fact) <- dim_claims, dim_pa (left), dim_date
    Each row = one pharmacy claim.
    PA columns are NaN for claims approved without prior authorization.
    """
    claims, pa, dates, bridge = load_raw()

    for df in [claims, pa, dates, bridge]:
        df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    print("bridge shape    :", bridge.shape)
    print("dim_claims shape:", claims.shape)
    print("dim_pa shape    :", pa.shape)
    print("dim_date shape  :", dates.shape)
    print("\ndim_claims columns:", claims.columns.tolist())
    print("dim_pa columns    :", pa.columns.tolist())
    print("dim_date columns  :", dates.columns.tolist())

    master = (
        bridge
        .merge(claims, on="dim_claim_id", how="left")
        .merge(pa,     on="dim_pa_id",    how="left")
        .merge(dates,  on="dim_date_id",  how="left")
    )

    master.rename(columns={"dim_claim_id": "case_id"}, inplace=True)

    if "date_val" in master.columns:
        master["claim_date"] = pd.to_datetime(master["date_val"], errors="coerce")
    elif {"calendar_year", "calendar_month", "calendar_day"}.issubset(master.columns):
        master["claim_date"] = pd.to_datetime(
            master[["calendar_year", "calendar_month", "calendar_day"]]
            .rename(columns={"calendar_year": "year",
                             "calendar_month": "month",
                             "calendar_day": "day"}),
            errors="coerce",
        )

    if save:
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        out = os.path.join(PROCESSED_DIR, "master.csv")
        master.to_csv(out, index=False)
        print(f"\nMaster saved -> {out}  ({master.shape})")

    return master
