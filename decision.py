"""Turn model probabilities into Skip / Check closer / Spray.

affected_score = 1 - P(healthy). The two cut-offs come from validation photos
only (never the test split) and are saved by choose_thresholds.py.

Decision order:
1. affected_score <= T_LOW          -> Skip
2. top class confidence < CONF_MIN -> Check closer (retake/close-up)
3. affected_score >= T_SPRAY        -> Spray
4. otherwise                        -> Check closer
"""
import json
import os

import numpy as np

import config

THRESHOLDS_JSON = "model/decision_thresholds.json"
HEALTHY_NAME = "Tomato___healthy"

# assumption: fallbacks are only used if the validation file is missing.
T_LOW_FALLBACK = 0.05
T_SPRAY_FALLBACK = 0.50

CONF_MIN = config.CONF_MIN


def load_thresholds(path=THRESHOLDS_JSON):
    """Read the validation-derived cut-offs, or safe fallbacks."""
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        return {
            "t_low": float(data["t_low"]),
            "t_spray": float(data["t_spray"]),
            "source": data.get("source", path),
        }
    return {
        "t_low": T_LOW_FALLBACK,
        "t_spray": T_SPRAY_FALLBACK,
        "source": "fallback (run choose_thresholds.py)",
    }


def healthy_index(class_names):
    """Index of the healthy class in the model output."""
    if HEALTHY_NAME in class_names:
        return class_names.index(HEALTHY_NAME)
    for i, name in enumerate(class_names):
        if "healthy" in str(name).lower():
            return i
    raise ValueError("healthy class not found in class_names")


def affected_score(probs, class_names):
    """1 - P(healthy), in [0, 1]."""
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    return 1.0 - float(probs[healthy_index(class_names)])


def decide(probs, class_names, thresholds=None):
    """Return action, one-line reason, and the numbers used."""
    thresholds = thresholds or load_thresholds()
    t_low = float(thresholds["t_low"])
    t_spray = float(thresholds["t_spray"])
    probs = np.asarray(probs, dtype=np.float64).reshape(-1)
    idx = int(np.argmax(probs))
    confidence = float(probs[idx])
    score = float(1.0 - probs[healthy_index(class_names)])
    top_class = class_names[idx]

    if score <= t_low:
        action = "Skip"
        reason = (f"Disease score {score * 100:.1f}% is at or below the "
                  f"skip threshold {t_low * 100:.1f}%.")
    elif confidence < CONF_MIN:
        action = "Check closer"
        reason = (f"Top guess confidence {confidence * 100:.0f}% is below "
                  f"{CONF_MIN * 100:.0f}%; take a closer photo.")
    elif score >= t_spray:
        action = "Spray"
        reason = (f"Disease score {score * 100:.1f}% is at or above the "
                  f"spray threshold {t_spray * 100:.1f}%.")
    else:
        action = "Check closer"
        reason = (f"Disease score {score * 100:.1f}% is between the skip "
                  f"({t_low * 100:.1f}%) and spray ({t_spray * 100:.1f}%) "
                  f"thresholds.")

    return {
        "action": action,
        "reason": reason,
        "affected_score": round(score, 6),
        "confidence": round(confidence, 6),
        "top_class": top_class,
        "class_index": idx,
        "t_low": t_low,
        "t_spray": t_spray,
    }
