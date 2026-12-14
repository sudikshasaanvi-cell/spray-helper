"""Stage 2: field-photo splits + honest baseline of the current model.

Split the 744 PlantDoc photos BY IMAGE into 60% train / 20% validation /
20% test (seed 42), de-duplicate by file hash, then evaluate the CURRENT
model without retraining.

Run: .venv/bin/python stage2_field_baseline.py
Outputs: data/splits/*.csv, data/splits/field_split_summary.txt,
         results/field_eval_before.txt,
         results/threshold_table_before.png,
         results/field_predictions_before.csv
"""
import csv
import hashlib
import json
import os
import random

import cv2
import numpy as np
import tensorflow as tf

SEED = 42                 # assumption: fixed seed for the split
TRAIN_FRAC = 0.60         # spec: 60% field-train
VAL_FRAC = 0.20           # spec: 20% field-validation
TEST_FRAC = 0.20          # spec: 20% field-test (remainder)
BATCH = 32                # inference batch size
IMG_SIZE = 160            # same input size as the trained model
AFFECTED_THRESH = 0.5     # spec: binary "affected" threshold
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]  # 0.50..0.95

FIELD_DIR = "field_test"
SPLIT_DIR = "data/splits"
RESULTS = "results"
MODEL_PATH = "model/tomato.keras"
NAMES_PATH = "model/class_names.json"
HEALTHY_CLASS = "Tomato___healthy"

tf.get_logger().setLevel("ERROR")


def list_class_files():
    """Return {class: [paths]} for the 8 mapped field classes."""
    out = {}
    for cls in sorted(os.listdir(FIELD_DIR)):
        folder = os.path.join(FIELD_DIR, cls)
        if not os.path.isdir(folder):
            continue
        files = sorted(f for f in os.listdir(folder)
                       if f.lower().endswith((".jpg", ".jpeg", ".png")))
        out[cls] = [os.path.join(folder, f) for f in files]
    return out


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def dedupe_by_hash(by_class):
    """Drop exact duplicate files so they cannot leak across splits."""
    seen = {}
    kept = {}
    dropped = []
    for cls, paths in by_class.items():
        for path in paths:
            h = file_hash(path)
            if h in seen:
                dropped.append((path, seen[h]))
            else:
                seen[h] = path
                kept.setdefault(cls, []).append(path)
    return kept, dropped


def build_splits(by_class):
    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    for cls in sorted(by_class):
        files = list(by_class[cls])
        rng.shuffle(files)
        n = len(files)
        n_train = int(n * TRAIN_FRAC)
        n_val = int(n * VAL_FRAC)
        for path in files[:n_train]:
            splits["train"].append((path, cls))
        for path in files[n_train:n_train + n_val]:
            splits["val"].append((path, cls))
        for path in files[n_train + n_val:]:
            splits["test"].append((path, cls))
    return splits


def save_split_csvs(splits):
    os.makedirs(SPLIT_DIR, exist_ok=True)
    for name, rows in splits.items():
        path = os.path.join(SPLIT_DIR, f"field_{name}.csv")
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["path", "class"])
            w.writerows(rows)


def check_duplicates_across_splits(splits):
    """Hash every split file and report hashes that appear in more than one split."""
    where = {}
    for name, rows in splits.items():
        for path, _ in rows:
            where.setdefault(file_hash(path), set()).add(name)
    bad = {h: s for h, s in where.items() if len(s) > 1}
    return bad


def load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE))


def predict_split(model, rows, class_names):
    """Return records with true/pred indices, confidence and affected score."""
    name_to_idx = {n: i for i, n in enumerate(class_names)}
    healthy_idx = class_names.index(HEALTHY_CLASS)
    records = []
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        batch = np.stack([load_rgb(p) for p, _ in chunk]).astype("float32")
        probs = model.predict(batch, verbose=0)
        for (path, true_name), prob in zip(chunk, probs):
            true_idx = name_to_idx[true_name]
            pred_idx = int(np.argmax(prob))
            records.append({
                "path": path,
                "true_class": true_name,
                "true_idx": true_idx,
                "pred_class": class_names[pred_idx],
                "pred_idx": pred_idx,
                "confidence": float(prob[pred_idx]),
                "affected_score": 1.0 - float(prob[healthy_idx]),
                "correct": pred_idx == true_idx,
                "affected_true": true_name != HEALTHY_CLASS,
            })
    return records


def eight_class_accuracy(records):
    if not records:
        return 0.0, 0, 0
    correct = sum(1 for r in records if r["correct"])
    return correct / len(records), correct, len(records)


def per_class_table(records, class_names):
    lines = ["class,photos,correct,accuracy"]
    for cls in class_names:
        sub = [r for r in records if r["true_class"] == cls]
        if not sub:
            continue
        correct = sum(1 for r in sub if r["correct"])
        lines.append(f"{cls},{len(sub)},{correct},{correct / len(sub):.4f}")
    return lines


def binary_metrics(records, thresh=AFFECTED_THRESH):
    tp = sum(1 for r in records if r["affected_true"] and r["affected_score"] >= thresh)
    fp = sum(1 for r in records if not r["affected_true"] and r["affected_score"] >= thresh)
    fn = sum(1 for r in records if r["affected_true"] and r["affected_score"] < thresh)
    tn = sum(1 for r in records if not r["affected_true"] and r["affected_score"] < thresh)
    n = len(records)
    acc = (tp + tn) / n if n else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n,
            "accuracy": acc, "recall": recall, "precision": precision}


def threshold_table(records):
    rows = []
    for thr in THRESHOLDS:
        answered = [r for r in records if r["confidence"] >= thr]
        acc = (sum(1 for r in answered if r["correct"]) / len(answered)
               if answered else 0.0)
        rows.append({"threshold": thr,
                     "answered_pct": 100.0 * len(answered) / len(records)
                     if records else 0.0,
                     "accuracy": acc,
                     "answered": len(answered)})
    return rows


def make_threshold_plot(rows, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["threshold"] for r in rows]
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(xs, [r["answered_pct"] for r in rows], "o-", color="#1976D2",
             label="% photos answered")
    ax1.set_xlabel("Confidence threshold")
    ax1.set_ylabel("% photos answered", color="#1976D2")
    ax1.set_ylim(0, 105)
    ax2 = ax1.twinx()
    ax2.plot(xs, [r["accuracy"] * 100 for r in rows], "s-", color="#2E7D32",
             label="accuracy on answered")
    ax2.set_ylabel("8-class accuracy on answered (%)", color="#2E7D32")
    ax2.set_ylim(0, 105)
    ax1.set_title("Field validation: confidence threshold vs coverage/accuracy (before)")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(SPLIT_DIR, exist_ok=True)

    by_class = list_class_files()
    total_raw = sum(len(v) for v in by_class.values())
    by_class, dropped = dedupe_by_hash(by_class)
    total_kept = sum(len(v) for v in by_class.values())
    splits = build_splits(by_class)
    save_split_csvs(splits)
    dup_across = check_duplicates_across_splits(splits)

    with open(os.path.join(SPLIT_DIR, "field_split_summary.txt"), "w") as f:
        f.write("PlantDoc field photos: 60/20/20 split by image, seed 42\n")
        f.write(f"Raw photos: {total_raw}\n")
        f.write(f"Duplicate files dropped: {len(dropped)}\n")
        f.write(f"Photos kept: {total_kept}\n")
        for name in ("train", "val", "test"):
            f.write(f"{name}: {len(splits[name])}\n")
        f.write(f"Duplicate hashes across splits: {len(dup_across)}\n")
        for cls in sorted(by_class):
            counts = [sum(1 for _, c in splits[n] if c == cls)
                      for n in ("train", "val", "test")]
            f.write(f"{cls}: {counts[0]}/{counts[1]}/{counts[2]}\n")
        for path, first in dropped:
            f.write(f"dropped {path} (same bytes as {first})\n")

    print("=== split ===")
    print(f"raw={total_raw} dropped_dupes={len(dropped)} kept={total_kept}")
    print({k: len(v) for k, v in splits.items()})
    print("duplicate hashes across splits:", len(dup_across))

    model = tf.keras.models.load_model(MODEL_PATH)
    with open(NAMES_PATH) as f:
        class_names = json.load(f)
    if HEALTHY_CLASS not in class_names:
        raise SystemExit(f"healthy class not in {NAMES_PATH}")

    records = {}
    for name in ("train", "val", "test"):
        records[name] = predict_split(model, splits[name], class_names)
        acc, correct, n = eight_class_accuracy(records[name])
        print(f"{name}: 8-class acc {acc:.4f} ({correct}/{n})")

    val_table = threshold_table(records["val"])
    make_threshold_plot(val_table, os.path.join(RESULTS, "threshold_table_before.png"))

    # raw predictions for later comparison
    with open(os.path.join(RESULTS, "field_predictions_before.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "path", "true_class", "pred_class",
                    "confidence", "affected_score", "correct", "affected_true"])
        for name in ("train", "val", "test"):
            for r in records[name]:
                w.writerow([name, r["path"], r["true_class"], r["pred_class"],
                            f"{r['confidence']:.6f}",
                            f"{r['affected_score']:.6f}",
                            int(r["correct"]), int(r["affected_true"])])

    lines = []
    lines.append("Field baseline BEFORE fine-tuning (current model)")
    lines.append(f"model: {MODEL_PATH}")
    lines.append("split: 60/20/20 by image, seed 42; exact duplicates removed by MD5")
    lines.append(f"raw photos={total_raw} dropped_duplicates={len(dropped)} "
                 f"kept={total_kept}")
    lines.append(f"duplicate hashes across splits={len(dup_across)}")
    for name in ("train", "val", "test"):
        lines.append(f"{name} photos={len(splits[name])}")
    lines.append("")
    lines.append("=== 8-class accuracy per split ===")
    for name in ("train", "val", "test"):
        acc, correct, n = eight_class_accuracy(records[name])
        lines.append(f"{name}: {acc:.4f} ({correct}/{n})")
    lines.append("")
    for name in ("train", "val", "test"):
        lines.append(f"=== per-class: {name} ===")
        lines.extend(per_class_table(records[name], class_names))
        lines.append("")
    lines.append("=== binary affected = 1 - P(healthy), threshold 0.5 ===")
    for name in ("train", "val", "test"):
        m = binary_metrics(records[name])
        lines.append(f"{name}: accuracy={m['accuracy']:.4f} recall={m['recall']:.4f} "
                     f"precision={m['precision']:.4f} "
                     f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} n={m['n']}")
    lines.append("")
    lines.append("=== validation confidence-threshold table ===")
    lines.append("threshold,answered_pct,accuracy_on_answered,answered")
    for r in val_table:
        lines.append(f"{r['threshold']:.2f},{r['answered_pct']:.1f},"
                     f"{r['accuracy']:.4f},{r['answered']}")
    lines.append("")
    lines.append("=== FINAL TEST NUMBERS (test split only) ===")
    acc, correct, n = eight_class_accuracy(records["test"])
    m = binary_metrics(records["test"])
    lines.append(f"8-class accuracy: {acc:.4f} ({correct}/{n})")
    lines.append(f"binary accuracy: {m['accuracy']:.4f}")
    lines.append(f"binary recall (affected): {m['recall']:.4f}")
    lines.append(f"binary precision (affected): {m['precision']:.4f}")
    lines.append(f"test photos: {n}")
    with open(os.path.join(RESULTS, "field_eval_before.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n=== binary (affected, 0.5) ===")
    for name in ("train", "val", "test"):
        m = binary_metrics(records[name])
        print(f"{name}: acc={m['accuracy']:.3f} recall={m['recall']:.3f} "
              f"precision={m['precision']:.3f}")
    print("\n=== validation threshold table ===")
    for r in val_table:
        print(f"{r['threshold']:.2f}: answered={r['answered_pct']:.1f}% "
              f"acc={r['accuracy']:.3f}")
    print("\n=== FINAL TEST ===")
    print(f"8-class acc={acc:.4f} ({correct}/{n})")
    print(f"binary acc={m['accuracy']:.4f} recall={m['recall']:.4f} "
          f"precision={m['precision']:.4f}")
    print("saved results/field_eval_before.txt and threshold_table_before.png")


if __name__ == "__main__":
    main()
