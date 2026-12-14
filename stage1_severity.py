"""Stage 1: diagnose severity v1, build and validate severity v2.

Run:  .venv/bin/python stage1_severity.py
Outputs: results/severity_check.csv, results/severity_debug.png,
         results/severity_check_v2.csv, results/severity_hist_v2.png
"""
import csv
import os
import random

import cv2
import numpy as np

import severity

VAL_DIR = "data/tomato/val"
HEALTHY_CLASS = "Tomato___healthy"
N_HEALTHY = 100          # fixed by the Stage 1 spec
N_DISEASED = 100         # fixed by the Stage 1 spec
SEED = 42                # assumption: fixed seed so the sample is reproducible
DELTA_E_HEALTHY_PCT = 95  # spec: threshold below which 95% of healthy pixels fall


def list_images():
    healthy, diseased = [], []
    for cls in sorted(os.listdir(VAL_DIR)):
        folder = os.path.join(VAL_DIR, cls)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        if cls == HEALTHY_CLASS:
            healthy.extend((os.path.join(folder, f), cls) for f in files)
        else:
            diseased.extend((os.path.join(folder, f), cls) for f in files)
    return healthy, diseased


def sample_diseased(items, n, seed=SEED):
    """Spread the sample across disease classes, deterministic."""
    rng = random.Random(seed)
    by_cls = {}
    for path, cls in items:
        by_cls.setdefault(cls, []).append(path)
    picked = []
    classes = sorted(by_cls)
    # round-robin so every disease class is represented
    while len(picked) < n:
        for cls in classes:
            pool = by_cls[cls]
            if pool and len(picked) < n:
                idx = rng.randrange(len(pool))
                picked.append((pool.pop(idx), cls))
    return picked


def run_v1(images):
    rows = []
    for path, cls in images:
        img = cv2.imread(path)
        res = severity.estimate_severity_v1(img)
        rows.append({"file": path, "class": cls,
                     "pct": res["pct"], "level": res["level"]})
    return rows


def save_csv(rows, out_path):
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "class", "pct", "level"])
        w.writeheader()
        w.writerows(rows)


def stats(rows, group_name):
    vals = [r["pct"] for r in rows if r["pct"] is not None]
    if not vals:
        print(f"{group_name}: no valid rows")
        return
    print(f"{group_name}: n={len(vals)} mean={np.mean(vals):.1f}% "
          f"median={np.median(vals):.1f}% p10={np.percentile(vals, 10):.1f}% "
          f"p90={np.percentile(vals, 90):.1f}%")


def make_debug(healthy_rows, diseased_rows, out_path):
    """4 healthy, 4 mild-looking (lowest v1 pct), 4 severe-looking (highest)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    healthy_pick = healthy_rows[:4]
    ranked = sorted([r for r in diseased_rows if r["pct"] is not None],
                    key=lambda r: r["pct"])
    mild_pick = ranked[:4]
    severe_pick = ranked[-4:][::-1]
    picks = (healthy_pick, mild_pick, severe_pick)
    titles = ("healthy", "mild-looking", "severe-looking")

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for row_i, (group, label) in enumerate(zip(picks, titles)):
        for col_i, rec in enumerate(group):
            img = cv2.imread(rec["file"])
            res = severity.estimate_severity_v1(img)
            rgb = cv2.cvtColor(res["overlay"], cv2.COLOR_BGR2RGB)
            ax = axes[row_i, col_i]
            ax.imshow(rgb)
            short = os.path.basename(rec["file"])
            ax.set_title(f"{label}\n{short}\npct={rec['pct']}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def collect_healthy_deltae(healthy_images):
    """Per-pixel CIE76 distance from each healthy leaf's own colour reference."""
    vals = []
    for path, _ in healthy_images:
        img = cv2.imread(path)
        _, leaf = severity._clean_leaf(img)
        if np.count_nonzero(leaf) < 500:
            continue
        lab_px, exg_px, _, _ = severity._lab_exg(img, leaf)
        ref = severity._green_reference(lab_px, exg_px)
        vals.append(severity._delta_e(lab_px, ref))
    return np.concatenate(vals)


def level_counts(rows):
    counts = {}
    for r in rows:
        counts[r["level"]] = counts.get(r["level"], 0) + 1
    return counts


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    healthy, diseased = list_images()
    rng = random.Random(SEED)
    healthy_sample = rng.sample(healthy, min(N_HEALTHY, len(healthy)))
    diseased_sample = sample_diseased(diseased, N_DISEASED)

    print("=== severity v1 on lab validation ===")
    h_rows = run_v1(healthy_sample)
    d_rows = run_v1(diseased_sample)
    save_csv(h_rows + d_rows, "results/severity_check.csv")
    stats(h_rows, "healthy")
    stats(d_rows, "diseased")
    print("healthy levels:", level_counts(h_rows))
    print("diseased levels:", level_counts(d_rows))

    make_debug(h_rows, d_rows, "results/severity_debug.png")
    print("saved results/severity_debug.png")

    print("\n=== choose DELTA_E from healthy leaves ===")
    de = collect_healthy_deltae(healthy_sample)
    delta_e_const = float(np.percentile(de, DELTA_E_HEALTHY_PCT))
    print(f"healthy pixel delta-E p50={np.percentile(de, 50):.1f} "
          f"p90={np.percentile(de, 90):.1f} p95={delta_e_const:.1f} "
          f"p99={np.percentile(de, 99):.1f} (n={len(de)} px)")
    print(f"severity.py uses DELTA_E={severity.DELTA_E}")
    with open("results/severity_delta_e.txt", "w") as f:
        f.write(f"DELTA_E (p{DELTA_E_HEALTHY_PCT} of healthy leaf pixels) = "
                f"{delta_e_const:.2f}\n")
        f.write(f"severity.py DELTA_E = {severity.DELTA_E}\n")
        f.write(f"pixels={len(de)} healthy_images={len(healthy_sample)}\n")
        f.write("mask: leaf_mask, eroded 3 px, saturation>="
                f"{severity.BG_SAT_MIN}, value>={severity.SHADOW_VAL_MIN}\n")

    print("\n=== severity v2 on the same 200 photos ===")
    v2_h = []
    v2_d = []
    for path, cls in healthy_sample:
        res = severity.estimate_severity_v2(cv2.imread(path))
        v2_h.append({"file": path, "class": cls, "pct": res["pct"],
                     "level": res["level"]})
    for path, cls in diseased_sample:
        res = severity.estimate_severity_v2(cv2.imread(path))
        v2_d.append({"file": path, "class": cls, "pct": res["pct"],
                     "level": res["level"]})
    save_csv(v2_h + v2_d, "results/severity_check_v2.csv")
    stats(v2_h, "healthy v2")
    stats(v2_d, "diseased v2")
    print("healthy v2 levels:", level_counts(v2_h))
    print("diseased v2 levels:", level_counts(v2_d))

    # AUC healthy=0 vs diseased=1 using pct (higher pct -> diseased)
    from sklearn.metrics import roc_auc_score
    y = np.array([0] * len(v2_h) + [1] * len(v2_d))
    x = np.array([r["pct"] if r["pct"] is not None else 0.0
                  for r in v2_h + v2_d])
    auc = roc_auc_score(y, x)
    print(f"ROC AUC healthy-vs-diseased (pct): {auc:.3f}")

    # histogram
    fig, ax = plt.subplots(figsize=(8, 5))
    h_vals = [r["pct"] for r in v2_h if r["pct"] is not None]
    d_vals = [r["pct"] for r in v2_d if r["pct"] is not None]
    bins = np.arange(0, 101, 5)
    ax.hist(h_vals, bins=bins, alpha=0.6, label="healthy", color="#2E7D32")
    ax.hist(d_vals, bins=bins, alpha=0.6, label="diseased", color="#B71C1C")
    ax.set_xlabel("severity v2 (% of leaf area)")
    ax.set_ylabel("photos")
    ax.set_title("Severity v2 on 100 healthy + 100 diseased lab validation photos")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/severity_hist_v2.png", dpi=150)
    plt.close(fig)
    print("saved results/severity_hist_v2.png")


if __name__ == "__main__":
    main()
