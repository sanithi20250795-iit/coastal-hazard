"""Forecast revision by lead time (Section 5.3, step 1).

Run:  python -m src.lead_time [Spot]

There are no live measurements to score forecasts against (the buoy record ended in 2014), so this is NOT an
error against the real sea. For every hour that was forecast more than once it compares each earlier forecast with
the LATEST forecast for that same hour, and reports how much forecasts of that hour changed at each lead time.
Large revisions at long lead times mean long-lead forecasts are less trustworthy. It needs at least two stored pulls
made on different days (data/forecast_log/, filled by src.daily_pull).
"""
import sys

import numpy as np
import pandas as pd

from config import LOG, PROC

BINS = [0, 12, 24, 48, 72, 1000]
LABELS = ["0-12 h", "12-24 h", "24-48 h", "48-72 h", "72 h +"]
COLS = {"f_hs": "wave height (m)", "f_tm": "wave period (s)", "f_wind": "wind speed (m/s)"}


def load_archive(spot="Matara"):
    parts = []
    for f in sorted(LOG.glob(f"forecast_{spot.lower()}_*.parquet")):
        issued = pd.to_datetime(f.stem.split("_")[-1], format="%Y%m%dT%H%M%SZ", utc=True).tz_localize(None)
        d = pd.read_parquet(f)
        d = d[[c for c in COLS if c in d]].copy()
        d["issued"] = issued
        d["valid"] = d.index
        parts.append(d.reset_index(drop=True))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def revision_table(arch):
    arch = arch.copy()
    arch["lead_h"] = (arch["valid"] - arch["issued"]).dt.total_seconds() / 3600
    arch = arch[arch["lead_h"] >= 0]
    latest = arch.sort_values("issued").groupby("valid").tail(1).set_index("valid")
    rows = []
    for col, name in COLS.items():
        if col not in arch:
            continue
        ref = arch["valid"].map(latest[col])
        is_latest = arch["issued"] == arch["valid"].map(latest["issued"])
        d = arch[~is_latest].copy()
        d["diff"] = d[col] - ref[~is_latest]
        d["bin"] = pd.cut(d["lead_h"], BINS, labels=LABELS, right=False)
        for b, g in d.dropna(subset=["diff"]).groupby("bin", observed=True):
            rows.append({"variable": name, "lead_time": b, "n": len(g), "mean_abs_revision": g["diff"].abs().mean(),
                         "rmse_revision": float(np.sqrt((g["diff"] ** 2).mean())), "bias_vs_latest": g["diff"].mean()})
    return pd.DataFrame(rows)


def main(spot="Matara"):
    arch = load_archive(spot)
    if arch.empty:
        print(f"No stored forecasts for {spot}. Run `python -m src.daily_pull` first.")
        return None
    n_issue = arch["issued"].nunique()
    days = arch["issued"].dt.date.nunique()
    print(f"{n_issue} stored forecast pulls on {days} different day(s) for {spot}.")
    if days < 2:
        print("Need pulls from at least 2 different days (ideally 2+ weeks). Keep the daily job running, then rerun.")
        return None
    tab = revision_table(arch)
    if tab.empty:
        print("The stored forecasts do not overlap in time yet.")
        return None
    tab.round(3).to_csv(PROC / "lead_time_revision.csv", index=False)
    print(tab.round(3).to_string(index=False))
    print("\nThis shows how much older forecasts differ from the latest one. It is not an error against measurements.")
    print(f"Saved {PROC / 'lead_time_revision.csv'}")
    return tab


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Matara")
