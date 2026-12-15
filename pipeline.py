"""One decision pipeline used by every app mode.

gate -> classify -> decision -> severity (only for Spray / Check closer).
"""
import json
import os

import numpy as np

import decision
import gate
import predict
from severity import estimate_severity

SEVERITY_QUALITY_JSON = "model/severity_quality.json"
CLEAN_PREFIX = "Tomato___"


def clean_name(name):
    """Turn Tomato___Late_blight into Late blight for display."""
    if not name:
        return ""
    return str(name).split(CLEAN_PREFIX)[-1].replace("_", " ").strip()


def severity_quality():
    """Whether Mild/Moderate/Severe labels are supported by validation."""
    if os.path.exists(SEVERITY_QUALITY_JSON):
        with open(SEVERITY_QUALITY_JSON) as f:
            data = json.load(f)
        return {
            "auc": data.get("auc"),
            "show_levels": bool(data.get("show_levels", False)),
            "source": SEVERITY_QUALITY_JSON,
        }
    # No validation file -> do not claim a severity level.
    return {"auc": None, "show_levels": False,
            "source": "missing (run validate_severity_quality.py)"}


def severity_text(severity, show_levels):
    """Plain-English severity sentence, with levels only if AUC >= 0.8."""
    if severity is None or severity.get("pct") is None:
        return "Could not measure leaf area; take a closer photo."
    pct = severity["pct"]
    if show_levels:
        return f"{severity['level']}: about {pct}% of leaf area (rough colour estimate)."
    return f"About {pct}% of leaf area (rough colour estimate)."


def analyze(img_bgr, with_severity=True):
    """Run the full pipeline on one photo.

    Returns a dict with action, reason, model numbers, optional severity, and
    an overlay. action is one of: No plant found, Skip, Check closer, Spray.
    """
    g = gate.check(img_bgr)
    result = {
        "action": "No plant found",
        "reason": g["reason"],
        "plant_fraction": g["plant_fraction"],
        "exg_fraction": g.get("exg_fraction"),
        "class_name": None,
        "display_class": "",
        "class_index": None,
        "confidence": None,
        "affected_score": None,
        "severity": None,
        "severity_text": None,
        "show_levels": False,
        "overlay": img_bgr,
    }
    if not g["ok"]:
        return result

    class_names, probs = predict.predict_probs(img_bgr)
    d = decision.decide(probs, class_names)
    quality = severity_quality()
    result.update({
        "action": d["action"],
        "reason": d["reason"],
        "class_name": d["top_class"],
        "display_class": clean_name(d["top_class"]),
        "class_index": d["class_index"],
        "confidence": d["confidence"],
        "affected_score": d["affected_score"],
        "show_levels": quality["show_levels"],
        "severity_auc": quality["auc"],
    })

    # Severity is measured only when the decision is Spray or Check closer.
    if with_severity and d["action"] in ("Spray", "Check closer"):
        sev = estimate_severity(img_bgr)
        result["severity"] = sev
        result["severity_text"] = severity_text(sev, quality["show_levels"])
        result["overlay"] = sev["overlay"]
    return result


def analyze_file(path, with_severity=True):
    import cv2
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read {path}")
    return analyze(img, with_severity=with_severity)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python pipeline.py image.jpg")
        sys.exit(0)
    r = analyze_file(sys.argv[1])
    print(json.dumps({k: v for k, v in r.items()
                      if k not in ("overlay", "severity")}, indent=2))
    if r["severity"]:
        print("severity:", r["severity"]["pct"], r["severity"]["level"])
