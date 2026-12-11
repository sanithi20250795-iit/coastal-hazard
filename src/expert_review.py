"""Expert review of the hazard thresholds (Section 6) and expert agreement (Section 9).

  python -m src.expert_review sheet [N]          make a rating sheet of N real sea states (default 40)
  python -m src.expert_review score FILE [FILE]  compare each expert's ratings with the system, show agreement
  python -m src.expert_review apply FILE [FILE]  write the thresholds the experts imply into thresholds.json

Workflow: 1) run `sheet`; 2) give the SAME CSV (expert_rating_sheet.csv) to at least two surf instructors or
lifeguards; each fills rating_beginner / rating_intermediate / rating_advanced with LOW, MODERATE or HIGH and a
rater_id (a code such as R1, NOT a name); 3) run `score` on the returned files; 4) run `apply`, then rerun
`python -m src.train_stage2`. The sheet never shows the system's answer, and no names are stored.
"""
import json
import sys
from datetime import date

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config import PROC, SKILLS
from src import hazard
from src.dataset import load_training_table, season_of

SHEET = PROC / "expert_rating_sheet.csv"
KEY = PROC / "expert_rating_key.csv"
SEASONS = {0: "south-west monsoon", 1: "north-east monsoon", 2: "inter-monsoon"}
RATING = {"LOW": 0, "L": 0, "0": 0, "MODERATE": 1, "MED": 1, "M": 1, "1": 1, "HIGH": 2, "H": 2, "2": 2}
NAMES = {0: "LOW", 1: "MODERATE", 2: "HIGH"}


def compass(deg):
    if pd.isna(deg):
        return ""
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int((deg + 22.5) // 45) % 8]


def make_sheet(n=40):
    df = load_training_table()
    d = df[df["obs_hs"].notna() & df["obs_tz"].notna()].copy()
    thr = hazard.load_thresholds()
    d["bin"] = pd.qcut(d["obs_hs"], 8, labels=False, duplicates="drop")   # spread across calm to rough seas
    per = max(1, n // d["bin"].nunique())
    s = d.groupby("bin", group_keys=False).apply(lambda g: g.sample(min(per, len(g)), random_state=0))
    s = s.sample(frac=1, random_state=1).reset_index()
    s["id"] = [f"S{i + 1:02d}" for i in range(len(s))]
    direction = s["obs_dir"] if "obs_dir" in s else pd.Series(np.nan, index=s.index)
    sheet = pd.DataFrame({
        "id": s["id"], "wave_height_m": s["obs_hs"].round(2), "wave_period_s": s["obs_tz"].round(1),
        "wave_direction": [f"{compass(x)} ({x:.0f} deg)" if pd.notna(x) else "" for x in direction],
        "season": [SEASONS[int(x)] for x in season_of(pd.DatetimeIndex(s.iloc[:, 0]).month)],
        "rating_beginner": "", "rating_intermediate": "", "rating_advanced": "", "rater_id": "", "notes": ""})
    key = pd.DataFrame({"id": s["id"], "time_utc": s.iloc[:, 0]})
    for skill in SKILLS:
        key[f"sys_{skill}"] = hazard.hazard_level(s["obs_hs"], s["obs_tz"], skill, thr).astype(int)
    sheet.to_csv(SHEET, index=False)
    key.to_csv(KEY, index=False)
    print(f"Wrote {SHEET} ({len(sheet)} sea states). Give it to at least two instructors/lifeguards.")
    print(f"Key with the system's levels (do NOT share): {KEY}")


def _load(path):
    r = pd.read_csv(path)
    for skill in SKILLS:
        r[f"r_{skill}"] = r[f"rating_{skill}"].astype(str).str.strip().str.upper().map(RATING)
    return r.merge(pd.read_csv(KEY), on="id", how="left")


def score(paths):
    runs = {}
    for p in paths:
        r = _load(p)
        rid = str(r["rater_id"].dropna().iloc[0]) if r["rater_id"].notna().any() else str(p)
        runs[rid] = r
    for rid, r in runs.items():
        print(f"\n=== Rater {rid} ===")
        for skill in SKILLS:
            m = r.dropna(subset=[f"r_{skill}"])
            if m.empty:
                print(f"  {skill}: no ratings")
                continue
            e, sy = m[f"r_{skill}"].astype(int), m[f"sys_{skill}"].astype(int)
            kappa = cohen_kappa_score(e, sy, labels=[0, 1, 2], weights="quadratic") if e.nunique() > 1 or sy.nunique() > 1 else float("nan")
            missed = int(((e == 2) & (sy < 2)).sum())
            print(f"  {skill:<12} n={len(m):>3}  exact agreement {np.mean(e == sy):.0%}  weighted kappa {kappa:.2f}  "
                  f"expert HIGH but system lower: {missed}")
            print(pd.crosstab(e.map(NAMES).rename("expert"), sy.map(NAMES).rename("system")).to_string())
    ids = list(runs)
    if len(ids) >= 2:
        print("\n=== Agreement between experts (same sea states) ===")
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                for skill in SKILLS:
                    m = runs[ids[i]][["id", f"r_{skill}"]].merge(runs[ids[j]][["id", f"r_{skill}"]], on="id").dropna()
                    if len(m) > 3:
                        k = cohen_kappa_score(m.iloc[:, 1].astype(int), m.iloc[:, 2].astype(int), labels=[0, 1, 2], weights="quadratic")
                        print(f"  {ids[i]} vs {ids[j]} {skill:<12} n={len(m)} weighted kappa {k:.2f}")
    print("\nA kappa near 0 means agreement is near chance (the Section 9 failure condition).")
    return runs


def suggest(runs):
    """Hs cut-off per skill that best separates the experts' ratings (Youden's J)."""
    out = {}
    for skill in SKILLS:
        hs, rate = [], []
        for r in runs.values():
            m = r.dropna(subset=[f"r_{skill}"])
            hs += list(m["wave_height_m"])
            rate += list(m[f"r_{skill}"].astype(int))
        hs, rate = np.array(hs, float), np.array(rate)

        def best(truth):
            if truth.sum() < 3 or (~truth).sum() < 3:
                return None
            cands = np.unique(hs)
            j = [np.mean(hs[truth] >= t) + np.mean(hs[~truth] < t) - 1 for t in cands]
            return float(cands[int(np.argmax(j))])
        mod, high = best(rate >= 1), best(rate == 2)
        if mod is not None and high is not None:
            high = max(high, round(mod + 0.05, 2))
        out[skill] = {"moderate": mod, "high": high}
    return out


def apply(paths):
    runs = score(paths)
    sug, thr = suggest(runs), hazard.load_thresholds()
    print("\nSuggested wave-height thresholds (m) from the expert ratings:")
    for skill in SKILLS:
        cur, new = thr["hs"][skill], sug[skill]
        print(f"  {skill:<12} moderate {cur['moderate']:.2f} -> {new['moderate']}   high {cur['high']:.2f} -> {new['high']}")
        for level in ("moderate", "high"):
            if new[level] is not None:
                thr["hs"][skill][level] = round(new[level], 2)
    thr["status"] = f"REVIEWED by {len(runs)} rater(s) on {date.today()}: thresholds from expert ratings"
    hazard.PATH.write_text(json.dumps(thr, indent=2))
    print(f"\nWrote {hazard.PATH}. Now rerun: python -m src.train_stage2   and commit thresholds.json.")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sheet":
        make_sheet(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif cmd == "score" and len(sys.argv) > 2:
        score(sys.argv[2:])
    elif cmd == "apply" and len(sys.argv) > 2:
        apply(sys.argv[2:])
    else:
        print(__doc__)
