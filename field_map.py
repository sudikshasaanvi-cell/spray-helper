"""Whole-field mode: split one photo into a grid and decide per cell.

Every cell uses the same pipeline as a single-leaf photo:
gate -> classify -> decision -> severity (only for Spray / Check closer).
A cell is never marked Spray just because it contains vegetation.
"""
import os
import sys

import cv2
import numpy as np

import decision
import field_sim
import gate
import pipeline
import predict
from severity import estimate_severity

BLUR_SOFT_NOTE = 60.0  # assumption: soft squares are reported, not rejected
SUBGRID = 3            # assumption: 3x3 close-ups inside each field square
F_CHECK_MIN = 0.25     # assumption: 25% of close-ups asking for a closer look

# Strictness presets: (F_SPRAY, F_CHECK)
STRICTNESS = {
    "cautious": (0.60, 0.40),
    "balanced": (0.50, 0.25),
    "fewer": (0.30, 0.10),
}


def _sub_boxes(h, w, n=SUBGRID):
    """Split a tile into n x n boxes without dropping the last row/column."""
    ys = [round(i * h / n) for i in range(n + 1)]
    xs = [round(i * w / n) for i in range(n + 1)]
    for r in range(n):
        for c in range(n):
            yield r, c, xs[c], ys[r], xs[c + 1], ys[r + 1]


def _severity_for(tile, sub_results, show_levels):
    """Measure severity on the tile; fall back to the strongest sub-crop."""
    sev = estimate_severity(tile)
    if sev["pct"] is None and sub_results:
        best = max(sub_results, key=lambda x: x["affected_score"])
        sev = estimate_severity(best["img"])
    return {
        "pct": sev["pct"],
        "level": sev["level"] if show_levels else None,
        "text": pipeline.severity_text(sev, show_levels),
    }


def _analyze_tile(tile, name, bbox, strictness="balanced"):
    """Run the one pipeline on a field square and return a cell record."""
    F_SPRAY, F_CHECK = STRICTNESS.get(strictness, STRICTNESS["balanced"])
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    g = gate.check(tile)

    cell = {
        "name": name,
        "row": bbox[1],
        "col": bbox[0],
        "bbox": (bbox[0], bbox[1], bbox[2], bbox[3]),
        "status": "healthy",
        "display_status": "No plant found",
        "reason": g["reason"],
        "class": None,
        "confidence": None,
        "severity": None,
        "level": None,
        "severity_text": None,
        "veg_fraction": g["plant_fraction"],
        "subcrops_used": 0,
        "f": None,
        "blur_var": round(blur_var, 1),
        "next_step": "",
        "spray_votes": 0,
        "check_votes": 0,
        "skip_votes": 0,
    }
    if not g["ok"]:
        return cell

    # Clarity is recorded for diagnostics only. A soft photo never blocks a
    # decision by itself: the model already asks for a closer look when unsure.

    # Whole-square decision first. Close-ups can confirm it, but a disagreement
    # becomes "Check closer" instead of turning into a false Spray.
    names, probs = predict.predict_probs_batch([tile])
    tile_d = decision.decide(probs[0], names)

    # Gate every close-up first, then classify them as one batch.
    specs, imgs = [], []
    for r, c, x0, y0, x1, y1 in _sub_boxes(tile.shape[0], tile.shape[1]):
        sub = tile[y0:y1, x0:x1]
        if sub.size == 0 or not gate.check(sub)["ok"]:
            continue
        specs.append((r, c, x0, y0, x1, y1, sub))
        imgs.append(sub)

    if not imgs:
        # No close-up had enough leaf. Use the whole-square decision, but never
        # spray without close-up confirmation.
        action = "Skip" if tile_d["action"] == "Skip" else "Check closer"
        cell.update({
            "status": "healthy" if action == "Skip" else "retake",
            "display_status": action,
            "reason": ("Whole square is below the skip threshold; close-ups "
                       "had too little leaf to confirm."
                       if action == "Skip" else
                       "Whole square needs a closer look; close-ups had too "
                       "little leaf to confirm a spray."),
            "confidence": tile_d["confidence"],
            "affected_score": tile_d["affected_score"],
            "subcrops_used": 0,
            "next_step": ("Take a close-up of a leaf in this square."
                          if action == "Check closer" else ""),
        })
        if action == "Check closer":
            quality = pipeline.severity_quality()
            sev = _severity_for(tile, [], quality["show_levels"])
            cell.update({"severity": sev["pct"], "level": sev["level"],
                         "severity_text": sev["text"]})
        return cell

    class_names, probs = predict.predict_probs_batch(imgs)
    results = []
    for spec, p in zip(specs, probs):
        d = decision.decide(p, class_names)
        r, c, x0, y0, x1, y1, sub = spec
        results.append({
            "row": r, "col": c, "img": sub,
            "action": d["action"], "reason": d["reason"],
            "affected_score": d["affected_score"],
            "confidence": d["confidence"],
            "class": d["top_class"],
        })

    spray = [x for x in results if x["action"] == "Spray"]
    check = [x for x in results if x["action"] == "Check closer"]
    skip = [x for x in results if x["action"] == "Skip"]
    used = len(results)
    f_spray = len(spray) / used
    f_check = len(check) / used

    # Spray only when the whole square and enough close-ups both say Spray.
    if tile_d["action"] == "Spray" and f_spray >= F_SPRAY:
        action = "Spray"
        status = "infected"
        reason = (f"Whole square and {len(spray)} of {used} close-ups say "
                  f"Spray ({f_spray * 100:.0f}% >= {F_SPRAY * 100:.0f}%).")
        next_step = "Spray this square."
    elif tile_d["action"] != "Skip" or spray or f_check >= F_CHECK:
        action = "Check closer"
        status = "retake"
        reason = (f"Whole square says {tile_d['action']}; {len(spray)} of "
                  f"{used} close-ups say Spray. Taking a closer look.")
        next_step = "Take a close-up of a leaf in this square."
    else:
        action = "Skip"
        status = "healthy"
        reason = (f"Whole square and all {used} close-ups are below the skip "
                  f"threshold; no clear disease.")
        next_step = ""

    # A soft photo no longer becomes Retake. If the model wants a closer look,
    # the normal decision above already says Check closer.

    best = max(results, key=lambda x: x["affected_score"])
    cell.update({
        "status": status,
        "display_status": action,
        "reason": reason,
        "class": best["class"] if action != "Skip" else None,
        "confidence": round(float(max(best["confidence"],
                                      tile_d["confidence"])), 6),
        "affected_score": round(float(max(best["affected_score"],
                                          tile_d["affected_score"])), 6),
        "tile_action": tile_d["action"],
        "subcrops_used": used,
        "f": round(float(f_spray), 3),
        "next_step": next_step,
        "spray_votes": len(spray),
        "check_votes": len(check),
        "skip_votes": len(skip),
    })

    if action in ("Spray", "Check closer"):
        quality = pipeline.severity_quality()
        sev = _severity_for(tile, results, quality["show_levels"])
        cell.update({
            "severity": sev["pct"],
            "level": sev["level"],
            "severity_text": sev["text"],
        })
    return cell


def analyze_field(img_bgr, rows=3, cols=3, strictness="balanced"):
    h, w = img_bgr.shape[:2]
    grid, cells = [], []
    for r in range(rows):
        g_row = []
        for c in range(cols):
            y0 = round(r * h / rows)
            x0 = round(c * w / cols)
            y1 = round((r + 1) * h / rows)
            x1 = round((c + 1) * w / cols)
            tile = img_bgr[y0:y1, x0:x1]
            name = chr(ord("A") + r) + str(c + 1)
            cell = _analyze_tile(tile, name, (x0, y0, x1, y1),
                                 strictness=strictness)
            cell["row"] = r
            cell["col"] = c
            if cell["display_status"] == "Spray":
                g_row.append(("infected", cell["level"]))
            elif cell["display_status"] in ("Check closer", "Retake"):
                g_row.append(("retake", None))
            else:
                g_row.append(("healthy", None))
            cells.append(cell)
        grid.append(g_row)
    result = field_sim.compare(grid)
    return grid, cells, result


def draw_field_map(img_bgr, cells, rows, cols):
    out = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    th = h // rows
    tw = w // cols

    overlay = out.copy()
    color_map = {
        "Spray": (0, 0, 255),
        "Retake": (0, 255, 255),
        "Skip": (0, 255, 0),
        "Check closer": (0, 165, 255),
        "No plant found": (180, 180, 180),
    }
    for cell in cells:
        x0, y0, x1, y1 = cell["bbox"]
        color = color_map.get(cell["display_status"], (200, 200, 200))
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    out = cv2.addWeighted(overlay, 0.35, out, 0.65, 0)

    for r in range(1, rows):
        y = r * th
        cv2.line(out, (0, y), (w, y), (255, 255, 255), 2)
    for c in range(1, cols):
        x = c * tw
        cv2.line(out, (x, 0), (x, h), (255, 255, 255), 2)

    short = {"No plant found": "No plant", "Check closer": "Check",
             "Retake": "Retake", "Spray": "Spray", "Skip": "Skip"}
    for cell in cells:
        x0, y0, x1, y1 = cell["bbox"]
        cx = x0 + 8
        cy = y0 + 22
        label = f"{cell['name']} {short.get(cell['display_status'], '')}"
        cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, label, (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out


def recommendation_text(cells, result):
    groups = {"Spray": [], "Skip": [], "Check closer": [],
              "Retake": [], "No plant found": []}
    for cell in cells:
        groups.setdefault(cell["display_status"], []).append(cell["name"])
    lines = []
    for key in ("Spray", "Skip", "Check closer", "Retake", "No plant found"):
        names = groups.get(key, [])
        lines.append(f"{key}: " + (", ".join(names) if names else "none"))
    lines.append(f"Pesticide: Mode A {result['A']['litres']} L, "
                 f"Mode B {result['B']['litres']} L, saved "
                 f"{result['litres_saved_pct']}% (assumptions shown)")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python field_map.py image.jpg")
        sys.exit(0)
    path = sys.argv[1]
    img = cv2.imread(path)
    if img is None:
        print("could not read", path)
        sys.exit(1)
    grid, cells, result = analyze_field(img)
    out = draw_field_map(img, cells, 3, 3)
    os.makedirs("results", exist_ok=True)
    cv2.imwrite("results/field_map.png", out)
    for c in cells:
        print(f"{c['name']}: green={c['veg_fraction']} "
              f"spray={c['spray_votes']} check={c['check_votes']} "
              f"skip={c['skip_votes']} decision={c['display_status']} "
              f"reason={c['reason']}")
    print()
    print(recommendation_text(cells, result))
    print("Saved results/field_map.png")
