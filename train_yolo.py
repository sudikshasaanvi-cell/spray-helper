"""Train YOLOv8n on the 2-class PlantDoc tomato leaf dataset.

    .venv/bin/python train_yolo.py            # full run (auto CPU/GPU settings)
    .venv/bin/python train_yolo.py --quick    # 1 epoch timing check

Saves best weights to model/yolo_best.pt and reports TEST metrics honestly.
"""
import argparse
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

DATA_YAML = Path("data/yolo_tomato/data.yaml")
WEIGHTS = Path("model/yolo_best.pt")
METRICS = Path("results/yolo_metrics.txt")
SAMPLES = Path("results/yolo_samples.png")
RUN_DIR = Path("results/yolo_runs")


def _device():
    import torch
    if torch.cuda.is_available():
        return "0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _draw(path, result, names):
    img = cv2.imread(str(path))
    if img is None:
        return None
    for box in result.boxes:
        x0, y0, x1, y1 = [int(v) for v in box.xyxy[0].tolist()]
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        color = (0, 0, 255) if names[cls] == "affected_leaf" else (0, 180, 0)
        cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
        cv2.putText(img, f"{names[cls]} {conf:.2f}", (x0 + 3, max(14, y0 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    return img


def _sample_sheet(model, names):
    test_dir = Path("data/yolo_tomato/images/test")
    images = sorted(test_dir.glob("*"))[:8]
    if not images:
        return
    tiles = []
    for path in images:
        res = model.predict(str(path), conf=0.25, verbose=False)[0]
        drawn = _draw(path, res, names)
        if drawn is not None:
            tiles.append(cv2.resize(drawn, (320, 320)))
    if not tiles:
        return
    while len(tiles) < 8:
        tiles.append(np.full((320, 320, 3), 240, np.uint8))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, 8, 4)]
    sheet = np.vstack(rows)
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(SAMPLES), sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true",
                    help="1 epoch only, to measure speed")
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    if not DATA_YAML.exists():
        raise SystemExit("Run build_yolo_dataset.py first; data.yaml missing.")
    data = yaml.safe_load(DATA_YAML.read_text())
    names = [data["names"][i] for i in sorted(data["names"])]

    from ultralytics import YOLO

    device = _device()
    if args.quick:
        epochs, imgsz = 1, args.imgsz or 640
    elif device == "cpu":
        epochs = args.epochs or 20
        imgsz = args.imgsz or 512
        print("WARNING: CPU training. If one epoch takes >10 minutes, stop and "
              "use the Colab steps in results/yolo_colab_steps.txt.")
    else:
        epochs = args.epochs or 50
        imgsz = args.imgsz or 640
    print(f"device={device} epochs={epochs} imgsz={imgsz} batch={args.batch}")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n.pt")
    start = time.time()
    model.train(
        data=str(DATA_YAML.resolve()), epochs=epochs, imgsz=imgsz,
        patience=15, batch=args.batch, device=device, workers=2, seed=42,
        project=str(RUN_DIR.resolve()), name="tomato", exist_ok=True,
        plots=True, verbose=True,
    )
    elapsed = time.time() - start
    print(f"training seconds: {elapsed:.1f} "
          f"({elapsed / max(1, epochs):.1f} s/epoch)")

    save_dir = Path(model.trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"best.pt not found under {save_dir}")
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, WEIGHTS)
    shutil.copy2(save_dir / "results.csv", "results/yolo_train_log.csv")
    print("saved", WEIGHTS)

    if args.quick:
        print("Quick run only; not evaluating test metrics.")
        return

    # TEST split only, after training.
    best_model = YOLO(str(WEIGHTS))
    metrics = best_model.val(data=str(DATA_YAML.resolve()), split="test",
                             imgsz=imgsz, device=device, verbose=False)
    box = metrics.box
    maps = box.maps.tolist() if hasattr(box.maps, "tolist") else list(box.maps)
    lines = [
        "YOLOv8n tomato leaf detector - TEST split",
        f"weights: {WEIGHTS}",
        f"device: {device}, imgsz: {imgsz}, epochs: {epochs}",
        f"precision: {box.mp:.4f}",
        f"recall: {box.mr:.4f}",
        f"mAP50: {box.map50:.4f}",
        f"mAP50-95: {box.map:.4f}",
        "",
        "per class mAP50-95:",
    ]
    for name, value in zip(names, maps):
        lines.append(f"  {name}: {value:.4f}")
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    METRICS.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    _sample_sheet(best_model, names)
    print("saved", SAMPLES)


if __name__ == "__main__":
    main()
