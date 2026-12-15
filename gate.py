"""Plant gate: stop soil, sand, sky and walls before the classifier.

The classifier has no "not a plant" class, so every photo used to be forced
into a disease. This gate runs first and returns "No plant found" when there
is not enough green vegetation in the picture.

Spec formula: ExG = 2G - R - B. Two guards make it robust to textured sand and
grey walls: a light blur before ExG, and a relative-green test. A plant pixel
must also have green as the dominant channel.
"""
import cv2
import numpy as np

EXG_MIN = 20          # spec: Excess Green above 20 counts as vegetation-like
PLANT_MIN = 0.10      # spec: under 10% plant pixels -> "No plant found"
# assumption: textured sand/wall noise can cross ExG=20; blur first.
BLUR_KSIZE = 7
# assumption: plants have a strong green excess relative to total brightness.
EXG_RATIO_MIN = 0.10
# assumption: bright sand can have ExG>20 when blue is low; require green to
# be at least as strong as red and blue.
GREEN_MUST_DOMINATE = True
# assumption: remove isolated noisy pixels before taking the fraction.
MORPH_KSIZE = 3


def plant_mask(img_bgr):
    """Boolean mask of pixels that look like green plant tissue."""
    if img_bgr is None or img_bgr.size == 0:
        return np.zeros((0, 0), dtype=bool)
    smooth = cv2.GaussianBlur(img_bgr, (BLUR_KSIZE, BLUR_KSIZE), 0)
    b = smooth[:, :, 0].astype(np.float32)
    g = smooth[:, :, 1].astype(np.float32)
    r = smooth[:, :, 2].astype(np.float32)
    total = r + g + b + 1e-6
    exg = 2.0 * g - r - b
    mask = (exg > EXG_MIN) & (exg > EXG_RATIO_MIN * total)
    if GREEN_MUST_DOMINATE:
        mask = mask & (g >= r) & (g >= b)
    m = mask.astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                         np.ones((MORPH_KSIZE, MORPH_KSIZE), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         np.ones((MORPH_KSIZE + 2, MORPH_KSIZE + 2), np.uint8))
    return m > 0


def check(img_bgr):
    """Return gate result and the numbers behind it.

    ok=False means the caller must stop and show "No plant found".
    """
    mask = plant_mask(img_bgr)
    if mask.size == 0:
        return {"ok": False, "plant_fraction": 0.0, "exg_fraction": 0.0,
                "reason": "No plant found: the image is empty."}

    # Report raw ExG share and the guarded plant share separately.
    smooth = cv2.GaussianBlur(img_bgr, (BLUR_KSIZE, BLUR_KSIZE), 0)
    b = smooth[:, :, 0].astype(np.float32)
    g = smooth[:, :, 1].astype(np.float32)
    r = smooth[:, :, 2].astype(np.float32)
    exg_fraction = _fraction((2.0 * g - r - b) > EXG_MIN)
    plant_fraction = _fraction(mask)

    if plant_fraction < PLANT_MIN:
        return {
            "ok": False,
            "plant_fraction": round(float(plant_fraction), 4),
            "exg_fraction": round(float(exg_fraction), 4),
            "reason": (f"No plant found: only {plant_fraction * 100:.1f}% of "
                       f"pixels look green (needs {PLANT_MIN * 100:.0f}%)."),
        }
    return {
        "ok": True,
        "plant_fraction": round(float(plant_fraction), 4),
        "exg_fraction": round(float(exg_fraction), 4),
        "reason": (f"Plant detected: {plant_fraction * 100:.1f}% of pixels "
                   f"look green."),
    }


def _fraction(mask):
    if mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("usage: python gate.py image.jpg")
        sys.exit(0)
    img = cv2.imread(sys.argv[1])
    print(check(img))
