#!/usr/bin/env python3
"""Fine-tune YOLOv8n (320x320, single class 'trash') locally on M3 Mac (Apple Silicon MPS).

Uses online Ultralytics augmentations (HSV jitter, flips, scale, translate, mosaic, erasing)
so we never leak duplicated images across train/val.

Usage:
  python tools/train_local.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8n 320x320 on Apple Silicon MPS")
    parser.add_argument("--data", type=str, default=str(ROOT / "data" / "dataset" / "data.yaml"))
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--freeze", type=int, default=10, help="Freeze early backbone layers to prevent overfitting")
    parser.add_argument("--device", type=str, default="mps", help="mps | cpu | 0")
    parser.add_argument("--name", type=str, default="trash_yolov8n_320")
    args = parser.parse_args()

    from ultralytics import YOLO

    data_yaml = Path(args.data)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}. Run tools/autolabel_and_split.py first.")

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        freeze=args.freeze,
        project=str(ROOT / "runs"),
        name=args.name,
        exist_ok=True,
        patience=20,
        # Online augmentations tailored for low-angle floor robotics
        hsv_h=0.025,
        hsv_s=0.5,
        hsv_v=0.45,
        degrees=10.0,
        translate=0.15,
        scale=0.5,
        fliplr=0.5,
        flipud=0.0,      # Floor is always at the bottom!
        mosaic=0.8,
        close_mosaic=15,
        erasing=0.2,
    )

    best_pt = ROOT / "runs" / args.name / "weights" / "best.pt"
    print(f"\nTraining complete! Best weights: {best_pt}")
    print("Next step: compile to INT8 Edge TPU (.tflite) via:")
    print("  bash scripts/export_edgetpu_docker.sh")
    return results


if __name__ == "__main__":
    main()
