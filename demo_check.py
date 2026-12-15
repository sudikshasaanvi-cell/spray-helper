"""Headless check for the two field demos.

Run:
    .venv/bin/python demo_check.py
"""
from collections import Counter

import cv2
import pandas as pd

import config
import field_sim
import pipeline

DEMOS = {
    "Demo 1: virtual field": "samples/demo/field_9leaves.png",
    "Demo 2: real field photo": "samples/demo/field_photo.png",
}
LEVEL_PRIORITY = {"Severe": "Urgent", "Moderate": "Soon", "Mild": "Monitor"}


def analyze(path):
    img = cv2.imread(path)
    if img is None:
        raise RuntimeError(f"Could not read {path}")
    h, w = img.shape[:2]
    rows = []
    grid = []
    for r in range(3):
        grid_row = []
        for c in range(3):
            x0, x1 = round(c * w / 3), round((c + 1) * w / 3)
            y0, y1 = round(r * h / 3), round((r + 1) * h / 3)
            res = pipeline.analyze(img[y0:y1, x0:x1])
            sev = res.get("severity") or {}
            level = (sev.get("level")
                     if config.SHOW_LEVELS and res.get("show_levels") else None)
            priority = (LEVEL_PRIORITY.get(level, "")
                        if res["action"] == "Spray" else "")
            rows.append({
                "square": chr(ord("A") + r) + str(c + 1),
                "decision": res["action"],
                "priority": priority,
                "severity %": sev.get("pct"),
                "confidence": (round(res["confidence"], 3)
                               if res.get("confidence") is not None else None),
            })
            if res["action"] == "Spray":
                grid_row.append(("infected", level))
            elif res["action"] == "Check closer":
                grid_row.append(("retake", None))
            else:
                grid_row.append(("healthy", None))
        grid.append(grid_row)
    result = field_sim.compare(grid, sec_move=10, sec_spray=15,
                               litres_per_cell=0.5)
    return pd.DataFrame(rows), result


def main():
    all_ok = True
    for name, path in DEMOS.items():
        df, result = analyze(path)
        a, b = result["A"], result["B"]
        print(f"\n{name} ({path})")
        print(df.to_string(index=False))
        print(f"Mode A: 9 squares, {a['litres']:.2f} L, {a['seconds'] / 60:.1f} min")
        print(f"Mode B: {int(sum(b['nozzle_on']))} squares sprayed, "
              f"{b['litres']:.2f} L, {b['seconds'] / 60:.1f} min")
        counts = Counter(df["decision"])
        print("Decisions:", dict(counts))
        print("Priorities:", dict(Counter(df["priority"]) - Counter({""})))

        if name.startswith("Demo 1"):
            needed = {"Spray", "Skip", "Check closer", "No plant found"}
            missing = needed - set(counts)
            needed_prio = {"Urgent", "Soon", "Monitor"}
            missing_prio = needed_prio - set(df["priority"])
            if missing:
                all_ok = False
                print("MISSING DECISIONS:", sorted(missing))
            if missing_prio:
                all_ok = False
                print("MISSING PRIORITIES:", sorted(missing_prio))
            if not missing and not missing_prio:
                print("Demo 1 has all four outputs and all three priorities.")

    if not all_ok:
        raise SystemExit("Demo 1 is incomplete.")
    print("\nAll demo checks passed.")


if __name__ == "__main__":
    main()
