#!/usr/bin/env python3
"""Fast Pi Camera dataset capture tool for low-angle RaspTank training images.

Supports holding calibrated arm/head poses cleanly out of the lens while bursting frames,
plus periodic battery voltage monitoring for unprotected 18650 cells.

Examples:
  # 1) Patrol POV (arm tucked, head at 5 deg):
  python tools/capture_data.py --label trash_patrol --pose patrol --burst 0.6 --count 150

  # 2) Close-up Grab POV (arm tucked out of lens, head tilted down to 30 deg):
  python tools/capture_data.py --label trash_grab --pose patrol --head 30 --burst 0.6 --count 100

  # 3) Empty arena / hard negatives + green tape + red drop-off box calibration shots:
  python tools/capture_data.py --label background --pose patrol --burst 0.5 --count 60

  # Manual trigger mode (press Enter per shot):
  python tools/capture_data.py --label red_dropoff --pose patrol --manual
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

from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture low-angle dataset images from Pi Camera")
    parser.add_argument("--label", type=str, default="trash", help="Subfolder name under data/raw/")
    parser.add_argument("--out", type=str, default=str(ROOT / "data" / "raw"), help="Base output directory")
    parser.add_argument(
        "--pose",
        type=str,
        default="none",
        choices=["none", "patrol", "grab", "readydrop"],
        help="Optional arm pose to hold during capture (default: none)",
    )
    parser.add_argument(
        "--head",
        type=float,
        default=None,
        help="Optional override for camera head servo ch4 angle (e.g. --pose patrol --head 30)",
    )
    parser.add_argument("--burst", type=float, default=0.6, help="Seconds between frames in burst mode (default 0.6)")
    parser.add_argument("--count", type=int, default=100, help="Number of frames to capture in burst mode")
    parser.add_argument("--manual", action="store_true", help="Press Enter to capture each frame instead of burst")
    parser.add_argument("--quality", type=int, default=92, help="JPEG quality (1..100)")
    args = parser.parse_args()

    out_dir = Path(args.out) / args.label
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    drv: DriveAndArm | None = None
    bat: BatteryMonitor | None = None
    cam: PiCamera | None = None
    saved = 0

    try:
        try:
            bat = BatteryMonitor(cfg)
            v = bat.read_voltage()
            print(f"Battery: {v:.2f} V")
            if bat.is_critical(v):
                print(f"ERROR: Battery critically low ({v:.2f} V < {bat.cutoff_voltage:.2f} V). Recharge first!")
                return
        except Exception:
            bat = None

        if args.pose != "none" or args.head is not None:
            drv = DriveAndArm(cfg)
            if args.pose == "patrol":
                print("Moving arm to 'patrol' pose (tucked cleanly out of lens)...")
                drv.init_arm_patrol(open_claw=True)
            elif args.pose != "none":
                print(f"Moving arm to '{args.pose}' pose...")
                drv.move_named_pose(args.pose, sequential=True, verbose=True)
            if args.head is not None:
                final_h = drv.move_servo_smooth(4, args.head)
                print(f"Head ch4 set -> {final_h:.0f} deg")
            time.sleep(0.3)

        cam = PiCamera(cfg)

        if args.manual:
            print(f"Manual capture into {out_dir}. Press Enter to snap, 'q' + Enter to stop.")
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
            print("Starting in 3 seconds — slide/turn the robot smoothly around the arena (Ctrl+C to stop early)...")
            time.sleep(3.0)
            for i in range(args.count):
                t0 = time.perf_counter()
                frame = cam.read_bgr()
                ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                fname = out_dir / f"{args.label}_{ts}.jpg"
                cv2.imwrite(str(fname), frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
                saved += 1
                if saved % 20 == 0 and bat is not None:
                    v = bat.read_voltage(samples=3)
                    print(f"  [{saved}/{args.count}] {fname.name}  (bat: {v:.2f} V)")
                    if bat.is_critical(v):
                        print(f"STOPPING EARLY: Battery critical ({v:.2f} V)!")
                        break
                else:
                    print(f"  [{saved}/{args.count}] {fname.name}")
                remaining = args.burst - (time.perf_counter() - t0)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        if cam is not None:
            cam.close()
        if drv is not None:
            drv.close()
        if bat is not None:
            bat.close()
        print(f"Finished! Saved {saved} images to {out_dir} (servos relaxed).")


if __name__ == "__main__":
    main()
