"""Choose T_LOW and T_SPRAY from validation photos only.

Sample: 100 healthy + 100 affected lab validation photos, plus the existing
field validation split. The field TEST split is never touched.

Outputs:
  model/decision_thresholds.json
  results/threshold_check.png
  results/threshold_scores.csv
"""
import csv
import json
import os
import random

import cv2
import numpy as np

import config
import gate
import predict

VAL_DIR = "data/tomato/val"
HEALTHY_CLASS = "Tomato___healthy"
N_HEALTHY = 100
N_AFFECTED = 100
SEED = 42
FIELD_VAL_CSV = "data/splits/field_val.csv"
TARGET_RECALL = 0.90          # spec: >= 90% recall on affected
HEALTHY_COVER = 0.95          # spec: >= 95% of healthy below T_LOW
OUT_JSON = "model/decision_thresholds.json"
OUT_PNG = "results/threshold_check.png"
OUT_CSV = "results/threshold_scores.csv"


def list_lab():
    healthy, affected = [], []
    for cls in sorted(os.listdir(VAL_DIR)):
        folder = os.path.join(VAL_DIR, cls)
        if not os.path.isdir(folder):
            continue
        files = sorted(os.path.join(folder, f) for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if cls == HEALTHY_CLASS:
            healthy.extend((p, cls) for p in files)
        else:
            affected.extend((p, cls) for p in files)
    return healthy, affected


def sample_affected(items, n, seed=SEED):
    """Round-robin across disease classes, deterministic."""
    rng = random.Random(seed)
    by_cls = {}
    for path, cls in items:
        by_cls.setdefault(cls, []).append(path)
    picked = []
    classes = sorted(by_cls)
    while len(picked) < n:
        for cls in classes:
            pool = by_cls[cls]
            if pool and len(picked) < n:
                picked.append((pool.pop(rng.randrange(len(pool))), cls))
    return picked


def read_field_val():
    rows = []
    with open(FIELD_VAL_CSV, newline="") as f:
        for r in csv.DictReader(f):
            rows.append((r["path"], r["class"]))
    return rows


def load_rows():
    healthy, affected = list_lab()
    rng = random.Random(SEED)
    h = rng.sample(healthy, min(N_HEALTHY, len(healthy)))
    a = sample_affected(affected, N_AFFECTED)
    field = read_field_val()
    return h, a, field


def score_rows(rows, tag):
    """Return rows with calibrated affected_score, skipping non-plant images."""
    out, skipped = [], []
    for start in range(0, len(rows), config.BATCH):
        chunk = rows[start:start + config.BATCH]
        imgs = []
        for path, cls in chunk:
            img = cv2.imread(path)
            if img is None:
                raise ValueError(f"Could not read {path}")
            imgs.append(img)
        names, probs = predict.predict_probs_batch(imgs)
        healthy_i = names.index(HEALTHY_CLASS)
        for (path, cls), img, p in zip(chunk, imgs, probs):
            g = gate.check(img)
            if not g["ok"]:
                skipped.append((path, cls, g["plant_fraction"]))
                continue
            out.append({
                "split": tag,
                "path": path,
                "class": cls,
                "is_affected": int(cls != HEALTHY_CLASS),
                "affected_score": float(1.0 - p[healthy_i]),
                "confidence": float(np.max(p)),
                "plant_fraction": g["plant_fraction"],
            })
    return out, skipped


def choose(scores):
    """Pick T_SPRAY (best precision at >=90% recall) and T_LOW (95% healthy)."""
    aff = np.array([r["affected_score"] for r in scores if r["is_affected"]])
    healthy = np.array([r["affected_score"] for r in scores if not r["is_affected"]])
    if len(aff) == 0 or len(healthy) == 0:
        raise ValueError("need both healthy and affected validation photos")

    # Candidate cut-offs are the observed scores (plus 0 and 1).
    candidates = np.unique(np.round(np.concatenate([aff, [0.0, 1.0]]), 6))
    best = None
    for t in candidates:
        pred = aff >= t
        tp = int(np.sum(pred))
        fn = int(len(aff) - tp)
        fp = int(np.sum(healthy >= t))
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        if recall + 1e-12 < TARGET_RECALL:
            continue
        key = (precision, recall, -float(t))
        if best is None or key > best["key"]:
            best = {"key": key, "t": float(t), "recall": recall,
                    "precision": precision, "tp": tp, "fp": fp, "fn": fn}
    if best is None:
        # No cut-off reaches the target recall: use the lowest affected score.
        t = float(np.min(aff))
        pred = aff >= t
        tp = int(np.sum(pred)); fp = int(np.sum(healthy >= t))
        best = {"t": t, "recall": 1.0,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "tp": tp, "fp": fp, "fn": 0}

    t_low = float(np.quantile(healthy, HEALTHY_COVER, method="higher"))
    t_low_all = t_low
    t_low_lab = t_low
    return best, t_low, t_low_all, t_low_lab, aff, healthy


def make_plot(scores, best, t_low, t_low_all, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    aff = np.array([r["affected_score"] for r in scores if r["is_affected"]])
    healthy = np.array([r["affected_score"] for r in scores if not r["is_affected"]])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    bins = np.linspace(0, 1, 41)
    axes[0].hist(healthy, bins=bins, alpha=0.65, label=f"healthy (n={len(healthy)})",
                 color="#2E7D32")
    axes[0].hist(aff, bins=bins, alpha=0.55, label=f"affected (n={len(aff)})",
                 color="#C62828")
    axes[0].axvline(t_low, color="#1B5E20", ls="--", lw=2,
                    label=f"T_LOW={t_low:.3f} (lab healthy)")
    axes[0].axvline(best["t"], color="#B71C1C", ls="--", lw=2,
                    label=f"T_SPRAY={best['t']:.3f}")
    if abs(t_low_all - t_low) > 1e-9:
        axes[0].axvline(t_low_all, color="#616161", ls=":", lw=2,
                        label=f"T_LOW all healthy={t_low_all:.3f} (conflict)")
    axes[0].set_xlabel("affected_score = 1 - P(healthy)")
    axes[0].set_ylabel("validation photos")
    axes[0].set_title("Validation score distributions")
    axes[0].legend(fontsize=7)

    candidates = np.linspace(0, 1, 101)
    recalls, precisions = [], []
    for t in candidates:
        pred = aff >= t
        tp = int(np.sum(pred)); fp = int(np.sum(healthy >= t))
        recalls.append(tp / len(aff) if len(aff) else 0.0)
        precisions.append(tp / (tp + fp) if (tp + fp) else 1.0)
    axes[1].plot(candidates, recalls, label="recall (affected)", color="#C62828")
    axes[1].plot(candidates, precisions, label="precision", color="#1565C0")
    axes[1].axvline(best["t"], color="#B71C1C", ls="--", lw=2,
                    label=f"T_SPRAY={best['t']:.3f}")
    axes[1].axhline(TARGET_RECALL, color="#616161", ls=":", lw=1,
                    label=f"target recall {TARGET_RECALL:.0%}")
    axes[1].set_xlabel("threshold")
    axes[1].set_ylabel("score")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("T_SPRAY choice")
    axes[1].legend(fontsize=8)

    fig.suptitle("Thresholds chosen on validation only (field test untouched)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("results", exist_ok=True)
    os.makedirs("model", exist_ok=True)
    h, a, field = load_rows()
    print(f"lab healthy={len(h)} lab affected={len(a)} field val={len(field)}")

    scores = []
    skipped = []
    for rows, tag in ((h, "lab_healthy"), (a, "lab_affected"),
                      (field, "field_val")):
        s, sk = score_rows(rows, tag)
        scores.extend(s)
        skipped.extend(sk)
        print(f"{tag}: scored={len(s)} gate_skipped={len(sk)}")

    lab_healthy = [r for r in scores if r["split"] == "lab_healthy"]
    lab_affected = [r for r in scores if r["split"] == "lab_affected"]
    field_healthy = [r for r in scores if r["split"] == "field_val"
                     and not r["is_affected"]]
    field_affected = [r for r in scores if r["split"] == "field_val"
                      and r["is_affected"]]

    # T_SPRAY uses affected photos from lab + field validation, with false
    # positives counted across all healthy validation photos.
    best, t_low_all, _, _, aff, healthy = choose(scores)
    # T_LOW from the 100 lab healthy photos. Field healthy photos are reported
    # separately: most saturate at 1.0 (old model domain shift). Including them
    # sets T_LOW=1.0, which would make every photo Skip.
    lab_h_scores = np.array([r["affected_score"] for r in lab_healthy])
    t_low = float(np.quantile(lab_h_scores, HEALTHY_COVER, method="higher"))
    if t_low >= best["t"]:
        raise SystemExit(
            f"Threshold conflict: T_LOW={t_low:.3f} >= T_SPRAY={best['t']:.3f}. "
            "Do not tune on test; inspect validation distributions.")

    field_h_scores = [r["affected_score"] for r in field_healthy]
    field_h_at_one = int(sum(s >= 0.999 for s in field_h_scores))
    data = {
        "t_low": round(t_low, 6),
        "t_spray": round(best["t"], 6),
        "conf_min": config.CONF_MIN,
        "source": "choose_thresholds.py (validation only)",
        "sample": {
            "lab_healthy": len(lab_healthy),
            "lab_affected": len(lab_affected),
            "field_healthy": len(field_healthy),
            "field_affected": len(field_affected),
            "gate_skipped": len(skipped),
        },
        "selection": {
            "t_spray_rule": "highest precision while recall >= 90% on affected",
            "t_low_rule": "95th percentile of 100 lab healthy photos",
            "t_spray_recall": round(best["recall"], 4),
            "t_spray_precision": round(best["precision"], 4),
        },
        "field_healthy_conflict": {
            "n": len(field_h_scores),
            "at_or_above_0_999": field_h_at_one,
            "t_low_if_included": round(t_low_all, 6),
            "note": ("Field-domain healthy photos mostly saturate at 1.0. "
                     "Including them in T_LOW sets it to 1.0 and makes every "
                     "photo Skip, so T_LOW is fitted on lab healthy only. "
                     "This is reported as a known model limitation."),
        },
    }
    with open(OUT_JSON, "w") as f:
        json.dump(data, f, indent=2)

    with open(OUT_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "path", "class",
                                          "is_affected", "affected_score",
                                          "confidence", "plant_fraction"])
        w.writeheader()
        w.writerows(scores)

    make_plot(scores, best, t_low, t_low_all, OUT_PNG)

    print("\n=== chosen thresholds ===")
    print(f"T_LOW={t_low:.4f}  T_SPRAY={best['t']:.4f}  "
          f"recall={best['recall']:.3f} precision={best['precision']:.3f}")
    print(f"field healthy at >=0.999: {field_h_at_one}/{len(field_h_scores)}")
    print(f"T_LOW if field healthy included: {t_low_all:.4f} (would skip all)")
    print(f"saved {OUT_JSON}, {OUT_PNG}, {OUT_CSV}")


if __name__ == "__main__":
    main()
