"""Validate severity v2 on the same 200 lab validation photos as Stage 1.

If ROC AUC < 0.8, the app must hide Mild/Moderate/Severe and show only the
raw percentage. This script writes that decision to model/severity_quality.json.
"""
import csv
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

import severity

CSV_IN = "results/severity_check_v2.csv"
OUT = "model/severity_quality.json"
AUC_MIN = 0.80          # spec: below this, remove the level labels
HEALTHY_MEDIAN_MAX = 3.0  # spec: healthy median must be under 3%


def load_rows():
    with open(CSV_IN, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["pct"] = None if r["pct"] in ("", "None") else float(r["pct"])
        r["healthy"] = "healthy" in r["class"].lower()
    return rows


def main():
    os.makedirs("model", exist_ok=True)
    rows = load_rows()
    healthy = [r for r in rows if r["healthy"]]
    affected = [r for r in rows if not r["healthy"]]
    h_vals = [r["pct"] for r in healthy if r["pct"] is not None]
    a_vals = [r["pct"] for r in affected if r["pct"] is not None]

    # None means no leaf found; treat it as 0% for the ranking, same as Stage 1.
    y = np.array([0] * len(healthy) + [1] * len(affected))
    x = np.array([r["pct"] if r["pct"] is not None else 0.0 for r in rows])
    auc = float(roc_auc_score(y, x))
    h_median = float(np.median(h_vals)) if h_vals else None
    show_levels = bool(auc >= AUC_MIN and h_median is not None
                       and h_median < HEALTHY_MEDIAN_MAX)

    levels = {}
    for r in affected:
        levels[r["level"]] = levels.get(r["level"], 0) + 1

    data = {
        "auc": round(auc, 4),
        "auc_min": AUC_MIN,
        "healthy_n": len(healthy),
        "healthy_with_leaf": len(h_vals),
        "healthy_median_pct": round(h_median, 4) if h_median is not None else None,
        "healthy_median_max": HEALTHY_MEDIAN_MAX,
        "affected_n": len(affected),
        "affected_median_pct": round(float(np.median(a_vals)), 4) if a_vals else None,
        "affected_levels": levels,
        "show_levels": show_levels,
        "reason": ("AUC >= 0.8 and healthy median < 3%; keep levels"
                   if show_levels else
                   "AUC < 0.8 or healthy median >= 3%; show raw percent only"),
        "source": CSV_IN,
    }
    with open(OUT, "w") as f:
        json.dump(data, f, indent=2)

    print(json.dumps(data, indent=2))
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
