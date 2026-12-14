"""Stage 3: fine-tune on field photos, calibrate, and only switch if better.

Uses the Stage 2 60/20/20 splits. Trains a NEW model at model/tomato_ft.keras
(the old model/tomato.keras is never overwritten), fits one temperature on the
field VALIDATION split, then reports field TEST numbers. The app is pointed at
the new model only if field-test binary recall AND accuracy on answered photos
are not worse than the old model.

Run: .venv/bin/python stage3_finetune.py
Outputs: model/tomato_ft.keras, model/temperature.json, model/active_model.json,
         results/field_eval_after.txt, results/before_after.png,
         results/field_predictions_after.csv, results/stage3_train_log.csv
"""
import csv
import json
import os
import random

import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

SEED = 42
IMG_SIZE = 160            # same input size as the old model
BATCH = 32
LAB_ROOT = "data/tomato/train"
LAB_VAL_ROOT = "data/tomato/val"
SPLIT_DIR = "data/splits"
BASE_MODEL = "model/tomato.keras"
FT_MODEL = "model/tomato_ft.keras"
ACTIVE_JSON = "model/active_model.json"
TEMP_JSON = "model/temperature.json"
RESULTS = "results"
HEALTHY_CLASS = "Tomato___healthy"

FIELD_OVERSAMPLE = 3      # spec: field photos x3
UNFREEZE_LAYERS = 40      # spec: last 40 base layers
LR = 1e-5                 # spec: learning rate
MAX_EPOCHS = 8            # spec: up to 8 epochs
PATIENCE = 2              # spec: early stopping patience
CROP_MIN = 0.75           # assumption: random resized crop keeps 75-100% of the image
ROTATION = 0.05           # assumption: up to +-18 degrees
BRIGHTNESS = 0.20         # assumption: +-20% brightness
CONTRAST = 0.20           # assumption: +-20% contrast
SATURATION = 0.20         # assumption: +-20% saturation
HUE = 0.02                # assumption: small hue jitter
BLUR_FACTOR = (0.0, 1.0)  # assumption: random Gaussian blur strength
TEMP_MIN = 0.5            # assumption: search range for one temperature
TEMP_MAX = 5.0
CONF_MIN = 0.6            # same confidence gate as the app
AFFECTED_THRESH = 0.5     # spec: binary affected threshold
THRESHOLDS = [round(0.50 + 0.05 * i, 2) for i in range(10)]

tf.get_logger().setLevel("ERROR")


def read_split(name):
    rows = []
    with open(os.path.join(SPLIT_DIR, f"field_{name}.csv"), newline="") as f:
        for r in csv.DictReader(f):
            rows.append((r["path"], r["class"]))
    return rows


def list_lab(root):
    rows = []
    for cls in sorted(os.listdir(root)):
        folder = os.path.join(root, cls)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append((os.path.join(folder, f), cls))
    return rows


def load_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (IMG_SIZE, IMG_SIZE)).astype("float32")


def random_resized_crop(x):
    """Crop a random 75-100% square then resize back (per image)."""
    scale = tf.random.uniform([], CROP_MIN, 1.0)
    side = tf.cast(tf.round(scale * IMG_SIZE), tf.int32)
    y0 = tf.random.uniform([], 0, IMG_SIZE - side + 1, dtype=tf.int32)
    x0 = tf.random.uniform([], 0, IMG_SIZE - side + 1, dtype=tf.int32)
    crop = x[y0:y0 + side, x0:x0 + side, :]
    return tf.image.resize(crop, (IMG_SIZE, IMG_SIZE))


def augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal", seed=SEED),
        layers.RandomRotation(ROTATION, fill_mode="reflect", seed=SEED),
        layers.RandomBrightness(BRIGHTNESS, value_range=(0, 255), seed=SEED),
        layers.RandomContrast(CONTRAST, value_range=(0, 255), seed=SEED),
        layers.RandomSaturation(SATURATION, value_range=(0, 255), seed=SEED),
        layers.RandomHue(HUE, value_range=(0, 255), seed=SEED),
        layers.RandomGaussianBlur(factor=BLUR_FACTOR, kernel_size=3, sigma=1.0,
                                  value_range=(0, 255), seed=SEED),
    ])


def make_ds(rows, name_to_idx, train=False):
    paths = [p for p, _ in rows]
    labels = np.array([name_to_idx[c] for _, c in rows], dtype="int32")

    def gen():
        for p, y in zip(paths, labels):
            yield load_rgb(p), y

    ds = tf.data.Dataset.from_generator(
        gen, output_signature=(
            tf.TensorSpec(shape=(IMG_SIZE, IMG_SIZE, 3), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32)))
    if train:
        ds = ds.shuffle(3000, seed=SEED)
    ds = ds.batch(BATCH)
    if train:
        aug = augmentation()
        ds = ds.map(lambda x, y: (random_resized_crop(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.map(lambda x, y: (aug(x, training=True), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def predict_probs(model, rows, name_to_idx):
    """Raw model probabilities, batch by batch (no temperature yet)."""
    out = []
    for start in range(0, len(rows), BATCH):
        chunk = rows[start:start + BATCH]
        batch = np.stack([load_rgb(p) for p, _ in chunk]).astype("float32")
        out.append(model.predict(batch, verbose=0))
    return np.concatenate(out, axis=0)


def metrics_from_probs(probs, rows, name_to_idx, class_names, temperature=1.0):
    y = np.array([name_to_idx[c] for _, c in rows])
    pred = np.argmax(probs, axis=1)
    conf = np.max(probs, axis=1)
    healthy_idx = class_names.index(HEALTHY_CLASS)
    affected = 1.0 - probs[:, healthy_idx]
    return {"y": y, "pred": pred, "conf": conf, "affected": affected,
            "correct": pred == y, "affected_true": y != healthy_idx}


def eight_class(m):
    return float(np.mean(m["correct"])), int(np.sum(m["correct"])), len(m["y"])


def binary(m, thresh=AFFECTED_THRESH):
    p = m["affected"] >= thresh
    t = m["affected_true"]
    tp = int(np.sum(p & t)); fp = int(np.sum(p & ~t))
    fn = int(np.sum(~p & t)); tn = int(np.sum(~p & ~t))
    n = len(t)
    return {"accuracy": (tp + tn) / n if n else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n}


def answered_at(m, thresh):
    keep = m["conf"] >= thresh
    n = int(np.sum(keep))
    correct = int(np.sum(m["correct"][keep]))
    return {"coverage": n / len(m["y"]) if len(m["y"]) else 0.0,
            "accuracy": correct / n if n else 0.0, "n": n}


def threshold_rows(m):
    rows = []
    for thr in THRESHOLDS:
        a = answered_at(m, thr)
        rows.append({"threshold": thr, "coverage": a["coverage"],
                     "accuracy": a["accuracy"], "n": a["n"]})
    return rows


def fit_temperature(probs, y):
    from scipy.optimize import minimize_scalar

    logp = np.log(np.clip(probs, 1e-12, 1.0))

    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def nll(t):
        p = softmax(logp / t)
        return -np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))

    res = minimize_scalar(nll, bounds=(TEMP_MIN, TEMP_MAX), method="bounded")
    return float(res.x)


def apply_temperature(probs, t):
    if t == 1.0:
        return probs
    logp = np.log(np.clip(probs, 1e-12, 1.0))
    logp = logp / t
    logp = logp - logp.max(axis=1, keepdims=True)
    e = np.exp(logp)
    return e / e.sum(axis=1, keepdims=True)


def load_before_csv(path):
    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != "test":
                continue
            rows.append({
                "correct": int(r["correct"]),
                "affected_true": int(r["affected_true"]),
                "confidence": float(r["confidence"]),
                "affected_score": float(r["affected_score"]),
            })
    test = [r for r in rows]
    correct = np.array([r["correct"] for r in test], bool)
    conf = np.array([r["confidence"] for r in test])
    affected = np.array([r["affected_score"] for r in test])
    at = np.array([r["affected_true"] for r in test], bool)
    keep = conf >= CONF_MIN
    return {
        "8class": float(correct.mean()),
        "binary": binary({"affected": affected, "affected_true": at}),
        "answered": {"coverage": float(keep.mean()),
                     "accuracy": float(correct[keep].mean()) if keep.any() else 0.0,
                     "n": int(keep.sum())},
    }


def make_before_after(before, after, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["8-class\nacc", "binary\nacc", "binary\nrecall", "binary\nprecision",
              f"answered acc\n@ {CONF_MIN:.2f}"]
    b = [before["8class"], before["binary"]["accuracy"],
         before["binary"]["recall"], before["binary"]["precision"],
         before["answered"]["accuracy"]]
    a = [after["8class"], after["binary"]["accuracy"],
         after["binary"]["recall"], after["binary"]["precision"],
         after["answered"]["accuracy"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - 0.2, np.array(b) * 100, 0.4, label="old model", color="#90A4AE")
    ax.bar(x + 0.2, np.array(a) * 100, 0.4, label="fine-tuned", color="#2E7D32")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("% on held-out field TEST")
    ax.set_ylim(0, 105)
    ax.set_title("Field test: before vs after fine-tuning (calibrated)")
    for i, v in enumerate(b):
        ax.text(i - 0.2, v * 100 + 2, f"{v * 100:.1f}", ha="center", fontsize=8)
    for i, v in enumerate(a):
        ax.text(i + 0.2, v * 100 + 2, f"{v * 100:.1f}", ha="center", fontsize=8)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs(RESULTS, exist_ok=True)
    lab_train = list_lab(LAB_ROOT)
    lab_val = list_lab(LAB_VAL_ROOT)
    field_train = read_split("train")
    field_val = read_split("val")
    field_test = read_split("test")

    with open(os.path.join("model", "class_names.json")) as f:
        class_names = json.load(f)
    name_to_idx = {n: i for i, n in enumerate(class_names)}

    # field oversampling: repeat the field-train rows
    combined = list(lab_train) + field_train * FIELD_OVERSAMPLE
    print(f"lab train={len(lab_train)} field train={len(field_train)} "
          f"x{FIELD_OVERSAMPLE} -> {len(combined)} rows")

    from sklearn.utils.class_weight import compute_class_weight
    y_all = np.array([name_to_idx[c] for _, c in combined])
    classes = np.unique(y_all)
    weights = compute_class_weight("balanced", classes=classes, y=y_all)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}
    print("class weights:", {class_names[k]: round(v, 3) for k, v in class_weight.items()})

    train_ds = make_ds(combined, name_to_idx, train=True)
    val_ds = make_ds(field_val, name_to_idx, train=False)
    test_ds = make_ds(field_test, name_to_idx, train=False)

    # old model metrics on held-out lab val
    old_model = tf.keras.models.load_model(BASE_MODEL)
    old_lab_probs = predict_probs(old_model, lab_val, name_to_idx)
    old_lab = metrics_from_probs(old_lab_probs, lab_val, name_to_idx, class_names)

    model = tf.keras.models.load_model(BASE_MODEL)
    base = model.get_layer("mobilenetv2_1.00_160")
    base.trainable = True
    for layer in base.layers[:-UNFREEZE_LAYERS]:
        layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(LR),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE,
                                         restore_best_weights=True, mode="max",
                                         verbose=1),
        tf.keras.callbacks.ModelCheckpoint(FT_MODEL, monitor="val_accuracy",
                                           save_best_only=True, mode="max",
                                           verbose=1),
        tf.keras.callbacks.CSVLogger(os.path.join(RESULTS, "stage3_train_log.csv")),
    ]
    model.fit(train_ds, validation_data=val_ds, epochs=MAX_EPOCHS,
              class_weight=class_weight, callbacks=callbacks, verbose=1)

    ft_model = tf.keras.models.load_model(FT_MODEL)
    ft_lab_probs = predict_probs(ft_model, lab_val, name_to_idx)
    ft_lab = metrics_from_probs(ft_lab_probs, lab_val, name_to_idx, class_names)

    # temperature scaling on field VALIDATION only
    val_probs = predict_probs(ft_model, field_val, name_to_idx)
    y_val = np.array([name_to_idx[c] for _, c in field_val])
    temperature = fit_temperature(val_probs, y_val)
    with open(TEMP_JSON, "w") as f:
        json.dump({"temperature": temperature, "fitted_on": "field_val",
                   "n": len(field_val), "model": FT_MODEL}, f, indent=2)

    # field TEST evaluation after calibration
    test_probs = predict_probs(ft_model, field_test, name_to_idx)
    test_probs_cal = apply_temperature(test_probs, temperature)
    after = metrics_from_probs(test_probs_cal, field_test, name_to_idx, class_names)
    after_8, after_correct, after_n = eight_class(after)
    after_bin = binary(after)
    after_ans = answered_at(after, CONF_MIN)
    after_table = threshold_rows(after)

    before = load_before_csv(os.path.join(RESULTS, "field_predictions_before.csv"))
    before_8 = before["8class"]
    before_bin = before["binary"]
    before_ans = before["answered"]

    # switch rule: both binary recall and answered accuracy must not get worse
    pass_switch = (after_bin["recall"] >= before_bin["recall"] and
                   after_ans["accuracy"] >= before_ans["accuracy"])
    reason = ("field TEST binary recall and answered accuracy are not worse"
              if pass_switch else
              "field TEST binary recall or answered accuracy got worse, kept old model")
    active = {
        "model": FT_MODEL if pass_switch else BASE_MODEL,
        "temperature": temperature if pass_switch else 1.0,
        "decision": "use_tomato_ft" if pass_switch else "keep_tomato",
        "reason": reason,
        "field_test_8class": after_8,
        "field_test_binary_recall": after_bin["recall"],
        "field_test_answered_accuracy": after_ans["accuracy"],
    }
    with open(ACTIVE_JSON, "w") as f:
        json.dump(active, f, indent=2)

    make_before_after(before, {"8class": after_8, "binary": after_bin,
                               "answered": after_ans},
                      os.path.join(RESULTS, "before_after.png"))

    # save calibrated test predictions for Stage 6
    with open(os.path.join(RESULTS, "field_predictions_after.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "true_class", "pred_class", "confidence",
                    "affected_score", "correct", "affected_true"])
        for (path, cls), p, pred_i in zip(field_test, test_probs_cal, after["pred"]):
            w.writerow([path, cls, class_names[pred_i], f"{p.max():.6f}",
                        f"{1.0 - p[class_names.index(HEALTHY_CLASS)]:.6f}",
                        int(class_names[pred_i] == cls), int(cls != HEALTHY_CLASS)])

    lines = []
    lines.append("Field fine-tune AFTER (model/tomato_ft.keras)")
    lines.append(f"lab train={len(lab_train)} field train={len(field_train)} "
                 f"oversample=x{FIELD_OVERSAMPLE} combined={len(combined)}")
    lines.append(f"unfreeze last {UNFREEZE_LAYERS} base layers; lr={LR}; "
                 f"max epochs={MAX_EPOCHS}; patience={PATIENCE}")
    lines.append("augmentation: random resized crop, rotation, flip, brightness, "
                 "contrast, saturation, hue, Gaussian blur")
    lines.append(f"temperature={temperature:.4f} (fitted on field VALIDATION, "
                 f"n={len(field_val)})")
    lines.append("")
    lines.append("=== held-out LAB validation (1,000 photos) ===")
    ol, oc, on = eight_class(old_lab)
    fl, fc, fn = eight_class(ft_lab)
    lines.append(f"before: {ol:.4f} ({oc}/{on})")
    lines.append(f"after:  {fl:.4f} ({fc}/{fn})")
    lines.append("")
    lines.append("=== field TEST (155 photos, calibrated) ===")
    lines.append(f"8-class accuracy: {after_8:.4f} ({after_correct}/{after_n})")
    lines.append(f"binary accuracy: {after_bin['accuracy']:.4f}")
    lines.append(f"binary recall (affected): {after_bin['recall']:.4f}")
    lines.append(f"binary precision (affected): {after_bin['precision']:.4f}")
    lines.append(f"answered at {CONF_MIN:.2f}: {after_ans['coverage']*100:.1f}% "
                 f"({after_ans['n']}/{after_n}), accuracy on answered "
                 f"{after_ans['accuracy']:.4f}")
    lines.append("")
    lines.append("=== field TEST threshold table (calibrated) ===")
    lines.append("threshold,answered_pct,accuracy_on_answered,answered")
    for r in after_table:
        lines.append(f"{r['threshold']:.2f},{r['coverage']*100:.1f},"
                     f"{r['accuracy']:.4f},{r['n']}")
    lines.append("")
    lines.append("=== old model on the same field TEST (from Stage 2) ===")
    lines.append(f"8-class accuracy: {before_8:.4f}")
    lines.append(f"binary accuracy: {before_bin['accuracy']:.4f}")
    lines.append(f"binary recall (affected): {before_bin['recall']:.4f}")
    lines.append(f"binary precision (affected): {before_bin['precision']:.4f}")
    lines.append(f"answered at {CONF_MIN:.2f}: {before_ans['coverage']*100:.1f}% "
                 f"({before_ans['n']}/{after_n}), accuracy on answered "
                 f"{before_ans['accuracy']:.4f}")
    lines.append("")
    lines.append(f"SWITCH DECISION: {active['decision']} - {reason}")
    with open(os.path.join(RESULTS, "field_eval_after.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n=== FINAL ===")
    print(f"temperature={temperature:.3f}")
    print(f"field test 8-class {after_8:.4f} ({after_correct}/{after_n}); "
          f"binary acc={after_bin['accuracy']:.3f} recall={after_bin['recall']:.3f} "
          f"precision={after_bin['precision']:.3f}")
    print(f"answered@{CONF_MIN}: {after_ans['coverage']*100:.1f}% "
          f"acc={after_ans['accuracy']:.3f}")
    print(f"old answered@{CONF_MIN}: {before_ans['coverage']*100:.1f}% "
          f"acc={before_ans['accuracy']:.3f}")
    print(f"lab val before={ol:.4f} after={fl:.4f}")
    print(f"switch: {active['decision']} ({reason})")


if __name__ == "__main__":
    main()
