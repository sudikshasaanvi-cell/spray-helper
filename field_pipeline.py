"""YOLOv8 field pipeline (Stage 5).

Uses model/yolo_best.pt (2 classes: 0 healthy_leaf, 1 affected_leaf). Each
affected box is cropped for the disease classifier and severity estimate, then
each grid square gets one decision: Spray / Check closer / Skip / No plant found.
If the YOLO weights are missing, falls back to the old tile method in field_map.
"""
import os

import cv2
import numpy as np

import field_map
import gate
import pipeline
import predict
from severity import estimate_severity, level_from_pct

YOLO_WEIGHTS = "model/yolo_best.pt"
YOLO_CONF = 0.25       # assumption: minimum box confidence to record a box
BOX_CONF = 0.40        # assumption: minimum confidence to trust an affected box
COV_SPRAY = 0.05       # assumption: affected box cover >= 5% of square -> Spray
VEG_MIN = 0.05         # assumption: 5% green pixels counts as a plant square
MAX_BOXES_SEVERITY = 3  # assumption: average severity of up to 3 top boxes
HEALTHY_CLS = 0
AFFECTED_CLS = 1

_model = None
_model_error = None


def yolo_available():
    return os.path.exists(YOLO_WEIGHTS)


def yolo_status():
    if yolo_available():
        return {"available": True, "weights": YOLO_WEIGHTS,
                "message": "YOLO detector active."}
    return {"available": False, "weights": YOLO_WEIGHTS,
            "message": "YOLO weights missing; using tile method."}


def load_yolo():
    """Load YOLO weights once."""
    global _model, _model_error
    if _model is not None:
        return _model
    if not yolo_available():
        return None
    try:
        from ultralytics import YOLO
        _model = YOLO(YOLO_WEIGHTS)
        return _model
    except Exception as exc:  # missing package/broken weights -> fallback
        _model_error = str(exc)
        return None


def _predict_boxes(img_bgr):
    model = load_yolo()
    if model is None:
        return []
    result = model.predict(img_bgr, conf=YOLO_CONF, verbose=False)[0]
    boxes = []
    if result.boxes is None:
        return boxes
    xyxy = result.boxes.xyxy.cpu().numpy()
    confs = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()
    h, w = img_bgr.shape[:2]
    for coords, conf, cls in zip(xyxy, confs, classes):
        x0, y0, x1, y1 = [float(v) for v in coords]
        x0, x1 = max(0.0, min(w, x0)), max(0.0, min(w, x1))
        y0, y1 = max(0.0, min(h, y0)), max(0.0, min(h, y1))
        if x1 - x0 < 2 or y1 - y0 < 2:
            continue
        boxes.append({
            "x0": x0, "y0": y0, "x1": x1, "y1": y1,
            "conf": float(conf), "cls": int(cls),
            "affected": int(cls) == AFFECTED_CLS,
        })
    return boxes


def _square_cells(rows, cols, h, w):
    for r in range(rows):
        for c in range(cols):
            y0 = round(r * h / rows)
            x0 = round(c * w / cols)
            y1 = round((r + 1) * h / rows)
            x1 = round((c + 1) * w / cols)
            name = chr(ord("A") + r) + str(c + 1)
            yield name, r, c, (x0, y0, x1, y1)


def _affected_cov(boxes, x0, y0, x1, y1):
    """Union cover of affected boxes inside this square."""
    sw, sh = x1 - x0, y1 - y0
    if sw <= 0 or sh <= 0:
        return 0.0
    mask = np.zeros((sh, sw), np.uint8)
    for b in boxes:
        if not b["affected"]:
            continue
        bx0 = int(max(x0, round(b["x0"]))) - x0
        by0 = int(max(y0, round(b["y0"]))) - y0
        bx1 = int(min(x1, round(b["x1"]))) - x0
        by1 = int(min(y1, round(b["y1"]))) - y0
        if bx1 > bx0 and by1 > by0:
            cv2.rectangle(mask, (bx0, by0), (bx1 - 1, by1 - 1), 1, -1)
    return float(np.count_nonzero(mask)) / float(sw * sh)


def _boxes_in_square(boxes, x0, y0, x1, y1):
    out = []
    for b in boxes:
        ix0, iy0 = max(x0, b["x0"]), max(y0, b["y0"])
        ix1, iy1 = min(x1, b["x1"]), min(y1, b["y1"])
        if ix1 > ix0 and iy1 > iy0:
            out.append(b)
    return out


def _crop_box(img, box, pad=8):
    h, w = img.shape[:2]
    x0 = max(0, int(box["x0"]) - pad)
    y0 = max(0, int(box["y0"]) - pad)
    x1 = min(w, int(box["x1"]) + pad)
    y1 = min(h, int(box["y1"]) + pad)
    return img[y0:y1, x0:x1]


def _severity_summary(img, affected_boxes, tile, show_levels):
    """Mean severity over the top affected boxes; fall back to the square."""
    pcts = []
    for box in sorted(affected_boxes, key=lambda b: b["conf"], reverse=True)[:MAX_BOXES_SEVERITY]:
        crop = _crop_box(img, box)
        if crop.size == 0:
            continue
        if not gate.check(crop)["ok"]:
            continue
        sev = estimate_severity(crop)
        if sev["pct"] is not None:
            pcts.append(float(sev["pct"]))
    if not pcts:
        sev = estimate_severity(tile)
        if sev["pct"] is None:
            return {"pct": None, "level": None,
                    "text": "Could not measure leaf area; take a closer photo."}
        pct = float(sev["pct"])
    else:
        pct = round(float(np.mean(pcts)), 1)
    level = level_from_pct(pct) if show_levels else None
    text = (f"{level}: about {pct}% of leaf area (rough colour estimate)."
            if show_levels else
            f"About {pct}% of leaf area (rough colour estimate).")
    return {"pct": pct, "level": level, "text": text}


def _classify_crop(img, affected_boxes):
    """Disease class from the best affected box (falls back to the square)."""
    for box in sorted(affected_boxes, key=lambda b: b["conf"], reverse=True):
        crop = _crop_box(img, box)
        if crop.size == 0 or not gate.check(crop)["ok"]:
            continue
        names, probs = predict.predict_probs(crop)
        idx = int(np.argmax(probs))
        return {
            "class_name": names[idx],
            "display_class": pipeline.clean_name(names[idx]),
            "confidence": float(probs[idx]),
            "class_index": idx,
        }
    return {"class_name": None, "display_class": "", "confidence": None,
            "class_index": None}


def analyze_field_v2(img_bgr, rows=3, cols=3, use_yolo=True,
                     strictness="balanced"):
    """Return (grid, cells, field_sim_result, info).

    Falls back to field_map.analyze_field when YOLO is off or weights/package
    are missing, with info["yolo_used"] = False and the reason.
    """
    if not use_yolo:
        grid, cells, result = field_map.analyze_field(
            img_bgr, rows, cols, strictness=strictness)
        return grid, cells, result, {
            "yolo_used": False, "mode": "tile",
            "message": "YOLO switch is off; using the tile method."}
    if not yolo_available():
        grid, cells, result = field_map.analyze_field(
            img_bgr, rows, cols, strictness=strictness)
        return grid, cells, result, {
            "yolo_used": False, "mode": "tile",
            "message": "model/yolo_best.pt missing; using the tile method."}
    if load_yolo() is None:
        grid, cells, result = field_map.analyze_field(
            img_bgr, rows, cols, strictness=strictness)
        return grid, cells, result, {
            "yolo_used": False, "mode": "tile",
            "message": (f"YOLO could not load ({_model_error}); using the "
                        f"tile method.")}

    h, w = img_bgr.shape[:2]
    boxes = _predict_boxes(img_bgr)
    quality = pipeline.severity_quality()
    show_levels = quality["show_levels"]
    grid, cells = [], []

    for name, r, c, (x0, y0, x1, y1) in _square_cells(rows, cols, h, w):
        tile = img_bgr[y0:y1, x0:x1]
        g = gate.check(tile)
        sq_boxes = _boxes_in_square(boxes, x0, y0, x1, y1)
        affected = [b for b in sq_boxes if b["affected"]]
        healthy = [b for b in sq_boxes if not b["affected"]]
        best_conf = max([b["conf"] for b in affected], default=0.0)
        cov = _affected_cov(affected, x0, y0, x1, y1)
        veg = g["plant_fraction"]

        gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
        blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        if cov >= COV_SPRAY and best_conf >= BOX_CONF:
            action = "Spray"
            status = "infected"
            reason = (f"Affected leaf boxes cover {cov * 100:.1f}% of this "
                      f"square (>= {COV_SPRAY * 100:.0f}%) with confidence "
                      f"{best_conf:.2f} (>= {BOX_CONF:.2f}).")
        elif affected:
            action = "Check closer"
            status = "retake"
            if cov >= COV_SPRAY:
                reason = (f"Affected box confidence {best_conf:.2f} is below "
                          f"the spray confidence {BOX_CONF:.2f}.")
            else:
                reason = (f"Small affected area ({cov * 100:.1f}% < "
                          f"{COV_SPRAY * 100:.0f}% of the square); check closer.")
        elif healthy or veg >= VEG_MIN:
            action = "Skip"
            status = "healthy"
            reason = (f"No affected boxes; {len(healthy)} healthy box(es), "
                      f"plant cover {veg * 100:.0f}%.")
        else:
            action = "No plant found"
            status = "healthy"
            reason = g["reason"]

        cell = {
            "name": name, "row": r, "col": c, "bbox": (x0, y0, x1, y1),
            "status": status, "display_status": action, "reason": reason,
            "class": None, "confidence": None, "affected_score": None,
            "severity": None, "level": None, "severity_text": None,
            "veg_fraction": veg, "subcrops_used": len(affected),
            "f": round(float(cov), 3), "blur_var": round(blur_var, 1),
            "next_step": "", "spray_votes": 1 if action == "Spray" else 0,
            "check_votes": 1 if action == "Check closer" else 0,
            "skip_votes": 1 if action == "Skip" else 0,
            "n_boxes": len(sq_boxes), "n_affected_boxes": len(affected),
            "n_healthy_boxes": len(healthy), "affected_cov": round(cov, 4),
            "best_affected_conf": round(best_conf, 4),
        }

        if action in ("Spray", "Check closer"):
            info = _classify_crop(img_bgr, affected)
            cell.update({
                "class": info["class_name"],
                "confidence": round(info["confidence"], 6)
                if info["confidence"] is not None else None,
                "affected_score": round(best_conf, 6),
                "severity_text": info["display_class"],
            })
            sev = _severity_summary(img_bgr, affected, tile, show_levels)
            cell.update({
                "severity": sev["pct"], "level": sev["level"],
                "severity_text": sev["text"],
            })
            if action == "Spray":
                cell["next_step"] = "Spray this square."
            else:
                cell["next_step"] = ("Take a closer photo of the affected "
                                     "leaf in this square.")

        if action == "Spray":
            grid_row_val = ("infected", cell["level"])
        elif action == "Check closer":
            grid_row_val = ("retake", None)
        else:
            grid_row_val = ("healthy", None)
        # Build grid row-by-row below; keep temporary mapping by (r, c).
        cell["_grid"] = grid_row_val
        cells.append(cell)

    for r in range(rows):
        row = []
        for c in range(cols):
            cell = next(x for x in cells if x["row"] == r and x["col"] == c)
            row.append(cell.pop("_grid"))
        grid.append(row)

    result = field_map.field_sim.compare(grid)
    info = {"yolo_used": True, "mode": "yolo",
            "message": f"YOLO detector active ({len(boxes)} boxes).",
            "boxes": boxes}
    return grid, cells, result, info


def draw_field_map_v2(img_bgr, cells, rows, cols, boxes=None):
    """Old coloured map + YOLO boxes (red affected, green healthy)."""
    out = field_map.draw_field_map(img_bgr, cells, rows, cols)
    if boxes:
        for b in boxes:
            color = (0, 0, 255) if b["affected"] else (0, 200, 0)
            cv2.rectangle(out, (int(b["x0"]), int(b["y0"])),
                          (int(b["x1"]), int(b["y1"])), color, 2)
    return out
