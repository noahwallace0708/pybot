#!/usr/bin/env python3
"""Fast Pi Camera dataset capture tool for low-angle RaspTank training images.

Examples:
  # Auto-burst 150 frames (1 every 0.5s) while moving robot/props around:
  python tools/capture_data.py --label trash --burst 0.5 --count 150

  # Capture empty-floor / negative background images (~20% of dataset):
  python tools/capture_data.py --label background --burst 0.5 --count 50

  # Manual trigger mode (press Enter for each photo, 'q' to quit):
  python tools/capture_data.py --label trash --manual
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import PiCamera, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture low-angle dataset images from Pi Camera")
    parser.add_argument("--label", type=str, default="trash", help="Subfolder name under data/raw/ (e.g. trash, background)")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "raw"), help="Base output directory")
    parser.add_argument("--burst", type=float, default=0.5, help="Seconds between frames in burst mode (default 0.5)")
    parser.add_argument("--count", type=int, default=100, help="Number of frames to capture in burst mode")
    parser.add_argument("--manual", action="store_true", help="Press Enter to capture each frame instead of burst")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality (1..100)")
    args = parser.parse_args()

    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    cam = PiCamera(cfg)
    saved = 0

    try:
        if args.manual:
            print(f"Manual capture into {out_dir}. Press Enter to snap, type 'q' + Enter to stop.")
            while True:
                cmd = input(f"[saved={saved}] Enter=snap, q=quit> ").strip().lower()
                if cmd == "q":
                    break
                frame = cam.read_bgr()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                fname = out_dir / f"{args.label}_{ts}.jpg"
                cv2.imwrite(str(fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
                saved += 1
                print(f"  Saved {fname.name}")
        else:
            print(f"Starting burst capture into {out_dir}: {args.count} frames @ {args.burst}s interval.")
            print("Starting in 3 seconds — move the robot/props around slowly (Ctrl+C to stop early)...")
            time.sleep(3.0)
            for i in range(args.count):
                t0 = time.perf_counter()
                frame = cam.read_bgr()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                fname = out_dir / f"{args.label}_{ts}.jpg"
                cv2.imwrite(str(fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
                saved += 1
                print(f"  [{saved}/{args.count}] {fname.name}")
                remaining = args.burst - (time.perf_counter() - t0)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        cam.close()
        print(f"Finished! Saved {saved} images to {out_dir}")


if __name__ == "__main__":
    main()
