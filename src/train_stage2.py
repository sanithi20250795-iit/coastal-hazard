"""Stage 2: hazard classifier per skill level, trained on out-of-fold Stage 1 corrected values.

Run:  python -m src.train_stage2   (after train_stage1)
Writes: models/stage2.joblib, data/processed/thresholds.json (first run), stage2_metrics.csv, stage2_summary.json

Section 9 says a missed dangerous hour is worse than a false alarm, so after the cross-validation the decision
cut-offs (tau) are tuned with an F2 score (recall counts four times as much as precision) on the pooled
out-of-fold probabilities, and saved with the model. live.py applies them.
"""
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_recall_fscore_support

from config import MODELS, PROC, SKILLS
from src import hazard
from src.cv import time_folds
from src.dataset import load_training_table

S2_FEATURES = ["hs_corr", "tm_corr", "wind_corr", "f_wavedir_sin", "f_wavedir_cos", "f_swell_frac",
               "tide_h", "tide_rate", "hour_sin", "hour_cos", "season"]
MIN_CLASS_ROWS = 30
TAU_GRID = np.arange(0.10, 0.91, 0.05)


def make_clf():
    return LGBMClassifier(n_estimators=250, learning_rate=0.04, num_leaves=15, min_child_samples=30,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                          random_state=0, verbose=-1)


def _fbeta(truth, pred, beta=2.0):
    tp = int(np.sum(truth & pred))
    fp = int(np.sum(~truth & pred))
    fn = int(np.sum(truth & ~pred))
    if tp == 0:
        return 0.0
    p, r = tp / (tp + fp), tp / (tp + fn)
    return (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


def tune_tau(y, proba, merged):
    """Pick the probability cut-offs that maximise F2 for 'at least MODERATE' and for 'HIGH'."""
    y = np.asarray(y)
    mod_score = proba[:, 1] + proba[:, 2]
    tau_mod = max(TAU_GRID, key=lambda t: _fbeta(y >= 1, mod_score >= t))
    if merged:
        return {"mod": float(tau_mod), "high": 1.01}
    tau_high = max(TAU_GRID, key=lambda t: _fbeta(y == 2, proba[:, 2] >= t))
    return {"mod": float(tau_mod), "high": float(tau_high)}


def apply_tau(proba, tau, merged):
    level = np.where(proba[:, 2] >= tau["high"], 2, np.where(proba[:, 1] + proba[:, 2] >= tau["mod"], 1, 0))
    return np.minimum(level, 1) if merged else level


def main():
    df = load_training_table()
    oof = pd.read_parquet(PROC / "stage1_oof.parquet")
    df = df.join(oof)
    df["hs_corr"] = df["hs_corr"].fillna(df["f_hs"])
    df["tm_corr"] = df["tm_corr"].fillna(df["f_tm"])
    df["wind_corr"] = df["wind_corr"].fillna(df["f_wind"])
    df = df[df["obs_hs"].notna() & df["obs_tz"].notna() & df["hs_corr"].notna()]
    thr = hazard.load_thresholds() if hazard.PATH.exists() else hazard.make_thresholds(df["obs_hs"], df["obs_tz"])
    feats = [c for c in S2_FEATURES if c in df and df[c].notna().mean() > 0.5]
    folds = list(time_folds(len(df)))
    rows, bundle, summary = [], {}, {}
    for skill in SKILLS:
        y = hazard.hazard_level(df["obs_hs"], df["obs_tz"], skill, thr).astype(int)
        counts = pd.Series(y).value_counts().reindex([0, 1, 2], fill_value=0).to_dict()
        merge = counts[2] < MIN_CLASS_ROWS            # too few HIGH hours: merge HIGH into MODERATE
        y_use = np.where(y == 2, 1, y) if merge else y
        labels = [0, 1] if merge else [0, 1, 2]
        raw_pred = hazard.hazard_level(df["f_hs"], df["f_tm"], skill, thr)
        raw_pred = np.nan_to_num(raw_pred, nan=0).astype(int)
        raw_pred = np.where(raw_pred == 2, 1, raw_pred) if merge else raw_pred
        X = df[feats]
        oof_proba = np.full((len(df), 3), np.nan)
        for k, (tr, te) in enumerate(folds):
            if len(np.unique(y_use[tr])) < 2:
                continue
            clf = make_clf().fit(X.iloc[tr], y_use[tr])
            pr = clf.predict_proba(X.iloc[te])
            for i, c in enumerate(clf.classes_):
                oof_proba[te, int(c)] = pr[:, i]
            for name, pred in (("model", clf.predict(X.iloc[te])), ("raw_forecast_thresholds", raw_pred[te])):
                p, r, f, s = precision_recall_fscore_support(y_use[te], pred, labels=labels, zero_division=0)
                for i, lab in enumerate(labels):
                    rows.append({"skill": skill, "fold": k, "method": name, "class": lab,
                                 "precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])})
        # recall-first decision cut-offs, tuned on the pooled out-of-fold probabilities
        ok = ~np.isnan(oof_proba).any(axis=1)
        tau = tune_tau(y_use[ok], oof_proba[ok], merge) if ok.any() else {"mod": 0.5, "high": 1.01 if merge else 0.5}
        for k, (tr, te) in enumerate(folds):
            te = te[ok[te]]
            if len(te) == 0:
                continue
            pred = apply_tau(oof_proba[te], tau, merge)
            p, r, f, s = precision_recall_fscore_support(y_use[te], pred, labels=labels, zero_division=0)
            for i, lab in enumerate(labels):
                rows.append({"skill": skill, "fold": k, "method": "model_tuned", "class": lab,
                             "precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])})
        res = pd.DataFrame([r for r in rows if r["skill"] == skill])
        top = labels[-1]
        rec = res[res["class"] == top].groupby("method")["recall"].mean()
        prec = res[res["class"] == top].groupby("method")["precision"].mean()
        summary[skill] = {"class_counts": counts, "merged_high_into_moderate": bool(merge), "tau": tau,
                          "mean_recall_top_class": {k: round(float(v), 3) for k, v in rec.items()},
                          "mean_precision_top_class": {k: round(float(v), 3) for k, v in prec.items()},
                          "recall_beats_raw_baseline": bool(rec.get("model_tuned", 0) > rec.get("raw_forecast_thresholds", 0)),
                          "note": "tau is tuned on the same out-of-fold predictions it is scored on, so model_tuned is slightly optimistic"}
        bundle[skill] = {"model": make_clf().fit(X, y_use), "features": feats, "merged": bool(merge), "tau": tau}
    pd.DataFrame(rows).to_csv(PROC / "stage2_metrics.csv", index=False)
    (PROC / "stage2_summary.json").write_text(json.dumps(summary, indent=2))
    joblib.dump(bundle, MODELS / "stage2.joblib")
    print("Thresholds in use:", json.dumps(thr, indent=2))
    for skill, s in summary.items():
        print(f"\n[{skill}] class counts {s['class_counts']} merged_high={s['merged_high_into_moderate']} tau={s['tau']}")
        print("   top class recall   :", s["mean_recall_top_class"])
        print("   top class precision:", s["mean_precision_top_class"])
        print("   (read recall together with precision: over-warning inflates recall)")


if __name__ == "__main__":
    main()
