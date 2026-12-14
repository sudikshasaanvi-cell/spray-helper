"""Leaf severity estimation: % of leaf area that looks diseased.

Two methods, no training needed:
- v1 (kept for comparison): count pixels outside a fixed healthy-green hue.
- v2 (used by the app): find the leaf, drop its edge/background/shadow, learn
  the leaf's own healthy Lab colour, and count pixels far from it (CIE76).

Best on single-leaf photos with a plain background (PlantVillage style).
Field photos will be noisier.

Cut-offs follow Horsfall-Barratt class boundaries (12% and 50% of leaf area).
Grouping those classes into 3 levels is OUR simplification - say so in review.
"""
import cv2
import numpy as np

MILD_MAX = 12.0      # % leaf area (Horsfall-Barratt class boundary)
MODERATE_MAX = 50.0  # above this = Severe

EDGE_SHRINK_PX = 3        # spec: ignore 3 px at the leaf edge (veins/shadows)
GREEN_REF_FRACTION = 0.40  # spec: greenest 40% of leaf pixels = healthy reference
BG_SAT_MIN = 55           # assumption: below this saturation is grey background, not leaf
SHADOW_VAL_MIN = 70       # assumption: below this brightness is deep shadow, not leaf colour
# DELTA_E is the 95th percentile of CIE76 distance of healthy leaf pixels from
# their own green reference, on 100 PlantVillage validation healthy photos.
# Measured value saved in results/severity_delta_e.txt (p95 = 23.75).
DELTA_E = 23.75


def leaf_mask(img_bgr):
    """Binary mask of the leaf: Otsu threshold on saturation, biggest blob, holes filled."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (5, 5), 0)
    _, m = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return out


def lesion_mask(img_bgr, leaf, healthy_hue=(35, 85), sat_min=40, val_min=40):
    """Pixels inside the leaf that are not healthy green (hue range configurable)."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    healthy = cv2.inRange(hsv, (healthy_hue[0], sat_min, val_min),
                          (healthy_hue[1], 255, 255))
    les = cv2.bitwise_and(leaf, cv2.bitwise_not(healthy))
    return cv2.morphologyEx(les, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def level_from_pct(pct):
    if pct <= MILD_MAX:
        return "Mild"
    return "Moderate" if pct <= MODERATE_MAX else "Severe"


def estimate_severity_v1(img_bgr, healthy_hue=(35, 85), sat_min=40, val_min=40, mask=None):
    """Original method: count pixels outside a fixed healthy-green hue range."""
    leaf = mask if mask is not None else leaf_mask(img_bgr)
    leaf_px = int(np.count_nonzero(leaf))
    if leaf_px < 500:  # nothing leaf-like found -> do not guess
        return {"pct": None, "level": "Retake photo", "overlay": img_bgr}
    les = lesion_mask(img_bgr, leaf, healthy_hue=healthy_hue, sat_min=sat_min, val_min=val_min)
    pct = 100.0 * np.count_nonzero(les) / leaf_px
    overlay = img_bgr.copy()
    overlay[les > 0] = (0, 0, 255)  # lesions in red
    overlay = cv2.addWeighted(overlay, 0.6, img_bgr, 0.4, 0)
    cnts = cv2.findContours(leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if cnts:
        cv2.drawContours(overlay, cnts, -1, (255, 0, 0), 2)
    return {"pct": round(pct, 1), "level": level_from_pct(pct), "overlay": overlay}


def _lab_exg(img_bgr, leaf):
    """Lab pixels and Excess Green for the pixels inside the leaf mask."""
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    b, g, r = [img_bgr[:, :, i].astype(np.float32) for i in range(3)]
    exg = 2.0 * g - r - b
    ys, xs = np.nonzero(leaf)
    return lab[ys, xs], exg[ys, xs], ys, xs


def _green_reference(lab_px, exg_px):
    """Median Lab colour of the greenest GREEN_REF_FRACTION of leaf pixels."""
    k = max(1, int(len(exg_px) * GREEN_REF_FRACTION))
    idx = np.argpartition(exg_px, -k)[-k:]
    return np.median(lab_px[idx], axis=0)


def _delta_e(lab_px, ref):
    """CIE76 distance: L in 0-100 and a,b centred at 0 (proper Lab units)."""
    ref = np.array([ref[0] * 100.0 / 255.0, ref[1] - 128.0, ref[2] - 128.0],
                   np.float32)
    px = np.stack([lab_px[:, 0] * 100.0 / 255.0,
                   lab_px[:, 1] - 128.0,
                   lab_px[:, 2] - 128.0], axis=1)
    d = px - ref[None, :]
    return np.sqrt((d ** 2).sum(axis=1))


def _clean_leaf(img_bgr, mask=None):
    """Leaf mask minus its edge, grey background and deep shadow pixels."""
    orig_leaf = mask if mask is not None else leaf_mask(img_bgr)
    leaf = cv2.erode(orig_leaf, np.ones((3, 3), np.uint8), iterations=EDGE_SHRINK_PX)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    keep = ((hsv[:, :, 1] >= BG_SAT_MIN) &
            (hsv[:, :, 2] >= SHADOW_VAL_MIN)).astype(np.uint8) * 255
    return orig_leaf, cv2.bitwise_and(leaf, keep)


def estimate_severity_v2(img_bgr, mask=None):
    """Colour-reference method: compare leaf pixels with the leaf's own green.

    Fixes v1 counting veins, shadows, highlights and background as lesions:
    shrink the leaf edge, drop grey background and deep shadow, learn a healthy
    Lab colour from the greenest pixels, and call only far colours lesions.
    """
    # Shrink the leaf and drop background/shadow so they cannot inflate severity.
    orig_leaf, leaf = _clean_leaf(img_bgr, mask=mask)
    leaf_px = int(np.count_nonzero(leaf))
    if leaf_px < 500:  # nothing leaf-like found -> do not guess
        return {"pct": None, "level": "Retake photo", "overlay": img_bgr}

    lab_px, exg_px, ys, xs = _lab_exg(img_bgr, leaf)
    ref = _green_reference(lab_px, exg_px)
    far = _delta_e(lab_px, ref) > DELTA_E

    les = np.zeros(leaf.shape, np.uint8)
    les[ys[far], xs[far]] = 255
    # Opening removes thin vein lines and isolated speckles.
    les = cv2.morphologyEx(les, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    pct = 100.0 * np.count_nonzero(les) / leaf_px
    overlay = img_bgr.copy()
    overlay[les > 0] = (0, 0, 255)  # lesions in red
    overlay = cv2.addWeighted(overlay, 0.6, img_bgr, 0.4, 0)
    cnts = cv2.findContours(orig_leaf, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if cnts:
        cv2.drawContours(overlay, cnts, -1, (255, 0, 0), 2)
    return {"pct": round(pct, 1), "level": level_from_pct(pct), "overlay": overlay}


# App and other callers use v2; v1 is kept for comparison.
estimate_severity = estimate_severity_v2


if __name__ == "__main__":  # python severity.py photo.jpg
    import sys
    r = estimate_severity(cv2.imread(sys.argv[1]))
    print(r["pct"], r["level"])
    cv2.imwrite("severity_overlay.png", r["overlay"])
