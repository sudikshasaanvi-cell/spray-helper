"""Build a 2-class YOLOv8 dataset from the PlantDoc object-detection boxes.

Classes: 0 healthy_leaf ("Tomato leaf"), 1 affected_leaf (all tomato diseases).
Split is by unique image (content hash) so the same photo cannot leak across
train/val/test. Run from the project folder:

    .venv/bin/python build_yolo_dataset.py
"""
import csv
import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2

SRC = Path("data/plantdoc_od")
OUT = Path("data/yolo_tomato")
SUMMARY = Path("results/yolo_dataset_summary.txt")
SEED = 42
CLASS_NAMES = ["healthy_leaf", "affected_leaf"]
HEALTHY_NAME = "tomato leaf"

LABEL_FILES = [
    ("train", SRC / "train_labels.csv", SRC / "TRAIN"),
    ("test", SRC / "test_labels.csv", SRC / "TEST"),
]


def _map_class(name):
    """Healthy only for the plain Tomato leaf class; everything else affected."""
    return 0 if name.strip().lower() == HEALTHY_NAME else 1


def _read_boxes():
    """Return {image_path: [(mapped, original, xmin, ymin, xmax, ymax, w, h)]}."""
    by_image = defaultdict(list)
    for split, label_csv, image_dir in LABEL_FILES:
        if not label_csv.exists():
            continue
        with open(label_csv, newline="") as fh:
            for row in csv.DictReader(fh):
                original = row["class"].strip()
                if not original.lower().startswith("tomato"):
                    continue
                path = image_dir / row["filename"]
                if not path.exists():
                    continue
                by_image[path].append({
                    "mapped": _map_class(original),
                    "original": original,
                    "xmin": float(row["xmin"]),
                    "ymin": float(row["ymin"]),
                    "xmax": float(row["xmax"]),
                    "ymax": float(row["ymax"]),
                    "csv_w": float(row["width"]),
                    "csv_h": float(row["height"]),
                })
    return by_image


def _dedupe(by_image):
    """Group identical files; keep one representative image and merge boxes."""
    groups = defaultdict(list)
    for path in by_image:
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        groups[digest].append(path)

    unique = []
    skipped = Counter()
    for digest, paths in groups.items():
        rep = sorted(paths)[0]
        img = cv2.imread(str(rep))
        if img is None:
            skipped["unreadable"] += 1
            continue
        h, w = img.shape[:2]
        boxes = []
        bad_dim = False
        for path in paths:
            for box in by_image[path]:
                # A swapped width/height means the file was rotated by EXIF;
                # box coordinates would no longer line up, so drop the image.
                if (abs(box["csv_w"] - h) < 2 and abs(box["csv_h"] - w) < 2):
                    bad_dim = True
                    break
                sx = w / box["csv_w"] if box["csv_w"] else 1.0
                sy = h / box["csv_h"] if box["csv_h"] else 1.0
                x0 = max(0.0, min(w - 1.0, box["xmin"] * sx))
                y0 = max(0.0, min(h - 1.0, box["ymin"] * sy))
                x1 = max(0.0, min(w - 1.0, box["xmax"] * sx))
                y1 = max(0.0, min(h - 1.0, box["ymax"] * sy))
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                boxes.append({**box, "xmin": x0, "ymin": y0,
                              "xmax": x1, "ymax": y1})
            if bad_dim:
                break
        if bad_dim:
            skipped["rotated_or_dim_mismatch"] += 1
            continue
        if not boxes:
            skipped["no_valid_boxes"] += 1
            continue
        unique.append({"hash": digest, "path": rep, "w": w, "h": h,
                       "boxes": boxes})
    return unique, skipped


def _split(unique):
    """Stratify by affected/healthy image, then split 70/15/15 with seed 42."""
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for item in unique:
        affected = any(b["mapped"] == 1 for b in item["boxes"])
        strata["affected" if affected else "healthy"].append(item)

    for key in strata:
        strata[key].sort(key=lambda x: x["hash"])
        rng.shuffle(strata[key])

    splits = {"train": [], "val": [], "test": []}
    for key, items in strata.items():
        n = len(items)
        n_val = max(1, round(n * 0.15)) if n >= 3 else 0
        n_test = max(1, round(n * 0.15)) if n >= 3 else 0
        if n_val + n_test >= n:
            n_val = max(0, n // 5)
            n_test = max(0, n // 5)
        splits["val"] += items[:n_val]
        splits["test"] += items[n_val:n_val + n_test]
        splits["train"] += items[n_val + n_test:]
    return splits


def _write(splits):
    if OUT.exists():
        shutil.rmtree(OUT)
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    original_rows = []
    counts = {s: Counter() for s in ("train", "val", "test")}
    for split, items in splits.items():
        for item in items:
            stem = f"{item['hash'][:10]}_{item['path'].stem}"[:120]
            ext = item["path"].suffix.lower()
            image_out = OUT / "images" / split / f"{stem}{ext}"
            shutil.copy2(item["path"], image_out)
            lines = []
            for box in item["boxes"]:
                w, h = item["w"], item["h"]
                cx = ((box["xmin"] + box["xmax"]) / 2) / w
                cy = ((box["ymin"] + box["ymax"]) / 2) / h
                bw = (box["xmax"] - box["xmin"]) / w
                bh = (box["ymax"] - box["ymin"]) / h
                lines.append(f"{box['mapped']} {cx:.6f} {cy:.6f} "
                             f"{bw:.6f} {bh:.6f}")
                counts[split][box["mapped"]] += 1
                original_rows.append({
                    "split": split,
                    "image": image_out.name,
                    "original_class": box["original"],
                    "mapped_class": CLASS_NAMES[box["mapped"]],
                    "xmin": round(box["xmin"], 2),
                    "ymin": round(box["ymin"], 2),
                    "xmax": round(box["xmax"], 2),
                    "ymax": round(box["ymax"], 2),
                })
            with open(OUT / "labels" / split / f"{stem}.txt", "w") as fh:
                fh.write("\n".join(lines) + "\n")

    with open(OUT / "original_boxes.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "split", "image", "original_class", "mapped_class",
            "xmin", "ymin", "xmax", "ymax"])
        writer.writeheader()
        writer.writerows(original_rows)

    yaml = (f"path: {OUT.resolve()}\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "names:\n"
            "  0: healthy_leaf\n"
            "  1: affected_leaf\n")
    (OUT / "data.yaml").write_text(yaml)
    return counts


def main():
    by_image = _read_boxes()
    unique, skipped = _dedupe(by_image)
    splits = _split(unique)
    counts = _write(splits)

    lines = ["PlantDoc tomato -> YOLO 2-class dataset",
             f"source: {SRC} (train_labels.csv + test_labels.csv)",
             f"output: {OUT}",
             f"unique images: {len(unique)}",
             f"skipped: {dict(skipped)}",
             ""]
    for split in ("train", "val", "test"):
        n_img = len(splits[split])
        h = counts[split][0]
        a = counts[split][1]
        lines.append(f"{split}: {n_img} images, {h} healthy_leaf boxes, "
                     f"{a} affected_leaf boxes")
    total_affected = sum(counts[s][1] for s in counts)
    lines.append("")
    if total_affected < 300:
        lines.append(f"WARNING: only {total_affected} affected_leaf boxes "
                     f"(target >= 300).")
    else:
        lines.append(f"affected_leaf boxes: {total_affected} (target >= 300) OK")
    text = "\n".join(lines) + "\n"
    SUMMARY.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY.write_text(text)
    print(text)
    print("data.yaml:", (OUT / "data.yaml").resolve())


if __name__ == "__main__":
    main()
