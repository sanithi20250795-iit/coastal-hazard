"""Incident cross-check (Section 9): what hazard level did the system give on days when an incident happened?

Run:  python -m src.incident_check data/incidents.csv

incidents.csv needs a header and one row per dated incident:   date,place,note
    2017-03-04,Mirissa,three foreigners rescued from a rip current

For each date the ERA5-Ocean/ERA5 values for the Matara coast are put through Stage 1 and Stage 2. This is
SUPPORTING evidence only: there will be very few incidents, rip currents are not measured, and the Matara model is
applied to a place and year it was not trained on. It is shown next to the base rate (how often a normal day is
already MODERATE or HIGH) because, if most days are flagged, flagging an incident day proves little.
"""
import sys

import pandas as pd

from config import PROC, SKILLS
from src import hazard, live, openmeteo
from src.dataset import load_training_table

NAMES = {0: "LOW", 1: "MODERATE", 2: "HIGH"}


def base_rate(thr):
    df = load_training_table()
    d = df[df["obs_hs"].notna() & df["obs_tz"].notna()]
    out = {}
    for skill in SKILLS:
        lvl = pd.Series(hazard.hazard_level(d["obs_hs"], d["obs_tz"], skill, thr), index=d.index)
        out[skill] = float((lvl.groupby(d.index.date).max() >= 1).mean())
    return out


def check_day(day):
    d0 = str(pd.Timestamp(day).date())
    df = openmeteo.marine_history(d0, d0).join(openmeteo.wind_history(d0, d0), how="left")
    out = live.predict(df, "live", future_only=False)
    row = {"date": d0, "max_corrected_hs_m": round(float(out["hs_corr"].max()), 2)}
    for skill in SKILLS:
        row[f"max_level_{skill}"] = NAMES[int(out[f"level_{skill}"].max())]
    return row


def main(path):
    inc = pd.read_csv(path)
    thr = hazard.load_thresholds()
    rows = []
    for r in inc.itertuples():
        try:
            rows.append({**check_day(r.date), "place": getattr(r, "place", ""), "note": getattr(r, "note", "")})
        except Exception as exc:
            print(f"{r.date}: could not be checked ({exc})")
    if not rows:
        return None
    res = pd.DataFrame(rows)
    res.to_csv(PROC / "incident_check.csv", index=False)
    print(res.to_string(index=False))
    br = base_rate(thr)
    print("\nShare of incident days at MODERATE or higher vs. the same share of ordinary days in the buoy record:")
    for skill in SKILLS:
        hit = (res[f"max_level_{skill}"] != "LOW").mean()
        print(f"  {skill:<12} incident days {hit:.0%}   ordinary days {br[skill]:.0%}")
    print(f"\n{len(res)} incident(s) only. Supporting evidence, not proof. Saved {PROC / 'incident_check.csv'}")
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        main(sys.argv[1])
