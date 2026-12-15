"""Build the curated demo set from held-out lab validation photos only.

Run once:
    .venv/bin/python make_demo_set.py

It never uses training photos and never changes a threshold. If a requested
category cannot be found, it says so instead of forcing an image.
"""
import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

import gate
import pipeline

SEED = 42
SIZE = 384
VAL_DIR = Path("data/tomato/val")
SCAN_CSV = Path("results/val_scan_demo.csv")
OUT = Path("samples/demo")
SINGLE = OUT / "single"
TILES = OUT / "tiles"
CLOSEUPS = OUT / "closeups"
HEALTHY = "Tomato___healthy"

LEVEL_PRIORITY = {"Severe": "Urgent", "Moderate": "Soon", "Mild": "Monitor"}
LAYOUT = [
    ("A1", "healthy_1"), ("A2", "mild_1"), ("A3", "severe_1"),
    ("B1", "healthy_2"), ("B2", "sand"), ("B3", "moderate_1"),
    ("C1", "blurry"), ("C2", "severe_2"), ("C3", "moderate_2"),
]


def _read_image(path):
    img = cv2.imread(str(path))
    if img is None:
        raise RuntimeError(f"Could not read {path}")
    return img


def _resize(img, size=SIZE):
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def _scan_validation():
    """Scan the validation split once and cache the table."""
    rows = []
    files = []
    for class_dir in sorted(VAL_DIR.iterdir()):
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.iterdir()):
            if path.is_file():
                files.append((path, class_dir.name))
    print(f"Scanning {len(files)} validation photos...")
    for i, (path, true_class) in enumerate(files, 1):
        img = _read_image(path)
        g = gate.check(img)
        row = {
            "file": str(path), "true_class": true_class,
            "action": "No plant found", "top_class": "",
            "confidence": "", "affected_score": "", "severity_pct": "",
            "level": "", "plant_fraction": g["plant_fraction"],
            "gate_ok": int(g["ok"]),
        }
        if g["ok"]:
            r = pipeline.analyze(img)
            sev = r.get("severity") or {}
            row.update({
                "action": r["action"], "top_class": r["class_name"] or "",
                "confidence": (round(float(r["confidence"]), 6)
                               if r["confidence"] is not None else ""),
                "affected_score": (round(float(r["affected_score"]), 6)
                                   if r["affected_score"] is not None else ""),
                "severity_pct": (sev.get("pct")
                                 if sev.get("pct") is not None else ""),
                "level": sev.get("level") or "",
            })
        rows.append(row)
        if i % 100 == 0:
            print(f"  {i}/{len(files)}")
    SCAN_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SCAN_CSV, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _load_scan():
    if SCAN_CSV.exists():
        with open(SCAN_CSV, newline="") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            print(f"Using cached scan {SCAN_CSV} ({len(rows)} photos)")
            return rows
    return _scan_validation()


def _candidate_rows(rows):
    healthy = []
    affected = {"Mild": [], "Moderate": [], "Severe": []}
    for row in rows:
        if row.get("gate_ok") != "1":
            continue
        if (row["true_class"] == HEALTHY and row["action"] == "Skip"
                and row["top_class"] == HEALTHY):
            healthy.append(row)
        elif (row["true_class"] != HEALTHY
              and row["action"] == "Spray"
              and row["top_class"] == row["true_class"]
              and row.get("level") in affected):
            affected[row["level"]].append(row)
    return healthy, affected


def _pick_matching(candidates, wanted_level=None, used=None):
    """Pick a photo that still gives the wanted decision after resizing."""
    used = used if used is not None else set()
    for row in candidates:
        if row["file"] in used:
            continue
        img = _resize(_read_image(row["file"]))
        r = pipeline.analyze(img)
        sev = r.get("severity") or {}
        level = sev.get("level")
        if wanted_level is None:
            ok = r["action"] == "Skip"
        else:
            ok = r["action"] == "Spray" and level == wanted_level
        if ok:
            used.add(row["file"])
            return row, img, r
    return None, None, None


def _make_blurry(candidates, used):
    """Blur a diseased leaf until the pipeline honestly says Check closer."""
    for row in candidates:
        if row["file"] in used:
            continue
        clean = _resize(_read_image(row["file"]))
        for sigma in (1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0):
            blurred = cv2.GaussianBlur(clean, (0, 0), sigma)
            if not gate.check(blurred)["ok"]:
                continue
            r = pipeline.analyze(blurred)
            if r["action"] == "Check closer":
                used.add(row["file"])
                return row, blurred, r, sigma
    return None, None, None, None


def _make_sand():
    """Sand-coloured noise that the plant gate must reject."""
    rng = np.random.default_rng(SEED)
    base = np.array([142, 180, 204], dtype=np.float32)  # BGR, dry sand
    noise = rng.normal(0, 14, (SIZE, SIZE, 3)).astype(np.float32)
    img = np.clip(base[None, None, :] + noise, 0, 255).astype(np.uint8)
    img = cv2.GaussianBlur(img, (5, 5), 0)
    r = pipeline.analyze(img)
    if r["action"] != "No plant found":
        raise RuntimeError(
            f"Sand demo did not pass the gate test: {r['action']}")
    return img, r


def _priority(decision, level):
    if decision == "Spray":
        return LEVEL_PRIORITY.get(level, "")
    return ""


def _save_image(path, img):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise RuntimeError(f"Could not save {path}")


def _record(row, img, result, note=""):
    sev = result.get("severity") or {}
    level = sev.get("level") if sev.get("pct") is not None else ""
    return {
        "img": img,
        "true_class": row["true_class"] if row else "missing",
        "decision": result["action"],
        "severity_pct": (sev.get("pct")
                         if sev.get("pct") is not None else ""),
        "level": level or "",
        "priority": _priority(result["action"], level),
        "note": note,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    SINGLE.mkdir(exist_ok=True)
    TILES.mkdir(exist_ok=True)
    CLOSEUPS.mkdir(exist_ok=True)

    rows = _load_scan()
    healthy, affected = _candidate_rows(rows)
    rng = random.Random(SEED)
    for group in list(affected.values()) + [healthy]:
        rng.shuffle(group)

    print("Validation candidates:",
          f"healthy={len(healthy)}",
          *(f"{k}={len(v)}" for k, v in affected.items()))

    used = set()
    picked = {}
    missing = []

    for key in ("healthy_1", "healthy_2"):
        row, img, r = _pick_matching(healthy, None, used)
        if row is None:
            missing.append("2 healthy Skip leaves")
            picked[key] = None
        else:
            picked[key] = _record(row, img, r)

    for key, level in (("mild_1", "Mild"), ("moderate_1", "Moderate"),
                       ("moderate_2", "Moderate"), ("severe_1", "Severe"),
                       ("severe_2", "Severe")):
        row, img, r = _pick_matching(affected[level], level, used)
        if row is None:
            missing.append(f"{level} Spray leaf for {key}")
            picked[key] = None
        else:
            picked[key] = _record(row, img, r)

    blur_row, blur_img, blur_r, blur_sigma = _make_blurry(
        [r for group in affected.values() for r in group], used)
    if blur_img is None:
        missing.append("1 blurred diseased leaf that says Check closer")
        picked["blurry"] = None
    else:
        picked["blurry"] = _record(
            blur_row, blur_img, blur_r, note=f"Gaussian blur sigma={blur_sigma}")

    sand_img, sand_r = _make_sand()
    picked["sand"] = {
        "img": sand_img, "true_class": "no plant",
        "decision": sand_r["action"], "severity_pct": "",
        "level": "", "priority": "", "note": "sand-coloured noise",
    }

    # Build the 3x3 mosaic in the required order and save every tile.
    tile_imgs = []
    manifest = []
    for square, key in LAYOUT:
        rec = picked.get(key)
        if rec is None:
            img = np.full((SIZE, SIZE, 3), 220, np.uint8)
            cv2.putText(img, "missing", (110, 200),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            rec = {"img": img, "true_class": "missing",
                   "decision": "missing", "severity_pct": "",
                   "priority": "", "note": ""}
        _save_image(TILES / f"{square}.png", rec["img"])
        tile_imgs.append(rec["img"])
        manifest.append({
            "square": square,
            "file": str(TILES / f"{square}.png"),
            "true class": rec["true_class"],
            "decision": rec["decision"],
            "severity %": rec["severity_pct"],
            "priority": rec["priority"],
        })

    sheet = np.vstack([np.hstack(tile_imgs[i:i + 3])
                       for i in range(0, 9, 3)])
    _save_image(OUT / "field_9leaves.png", sheet)

    # Single-leaf demo buttons.
    for name, key in (("healthy", "healthy_1"), ("mild", "mild_1"),
                      ("moderate", "moderate_1"), ("severe", "severe_2"),
                      ("blurry", "blurry"), ("sand", "sand")):
        if picked.get(key) is not None:
            _save_image(SINGLE / f"{name}.png", picked[key]["img"])

    # Three extra clear affected close-ups for the field tab.
    close_rows = []
    for row in [r for group in affected.values() for r in group]:
        if row["file"] in used:
            continue
        img = _resize(_read_image(row["file"]))
        r = pipeline.analyze(img)
        if r["action"] == "Spray":
            used.add(row["file"])
            close_rows.append(row)
            _save_image(CLOSEUPS / f"closeup_{len(close_rows)}.png", img)
            if len(close_rows) == 3:
                break

    # Wide real field photo for Demo 2.
    field = cv2.imread("samples/field_example.jpg")
    if field is not None:
        field = cv2.resize(field, (1200, 800), interpolation=cv2.INTER_AREA)
        _save_image(OUT / "field_photo.png", field)

    with open(OUT / "demo_manifest.csv", "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["square", "file", "true class", "decision",
                            "severity %", "priority"])
        writer.writeheader()
        writer.writerows(manifest)

    decisions = Counter(r["decision"] for r in manifest)
    priorities = Counter(r["priority"] for r in manifest if r["priority"])
    print("Mosaic decisions:", dict(decisions))
    print("Mosaic priorities:", dict(priorities))
    print("Close-ups saved:", len(close_rows))
    if missing:
        print("MISSING (not forced):")
        for item in missing:
            print(" -", item)
    else:
        print("All requested demo categories found.")


if __name__ == "__main__":
    main()
