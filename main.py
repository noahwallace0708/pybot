#!/usr/bin/env python3
"""Main entry point for the RaspTank V4 + Google Coral Edge TPU Autonomous Collector.

Examples:
  # 1) Live sensor + Coral + HSV dry-run (NO motors or servos moved — great for calibration!):
  python main.py --dry-run --save-debug

  # 2) Live autonomous collection run (collect up to 5 items and stop):
  python main.py --max-items 5 --save-debug

  # 3) Continuous autonomous run (Ctrl+C to stop cleanly & relax servos):
  python main.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.coral_detector import CoralYoloDetector
from src.fsm import GarbageCollectorFSM
from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, Ultrasonic, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="RaspTank V4 + Coral Autonomous Trash Collector")
    parser.add_argument("--config", type=str, default=str(ROOT / "config" / "robot_config.json"))
    parser.add_argument("--model", type=str, default=None, help="Override path to *_edgetpu.tflite model")
    parser.add_argument("--cpu", action="store_true", help="Run TFLite on CPU instead of Coral Edge TPU")
    parser.add_argument("--dry-run", action="store_true", help="Print live Coral/HSV/ultrasonic readings without moving")
    parser.add_argument("--max-items", type=int, default=0, help="Stop after collecting N items (0 = unlimited)")
    parser.add_argument("--no-ultra", action="store_true", help="Disable HC-SR04 ultrasonic sensor")
    parser.add_argument("--save-debug", action="store_true", help="Save annotated frames to debug_frames/")
    args = parser.parse_args()

    cfg = load_config(args.config)
    vcfg = cfg["vision"]
    model_path = Path(args.model) if args.model else (ROOT / vcfg["model_path"])

    print(f"Loading model: {model_path} ({'CPU' if args.cpu else 'Coral Edge TPU'})")
    detector = CoralYoloDetector(
        model_path=model_path,
        conf_threshold=float(vcfg.get("conf_threshold", 0.45)),
        iou_threshold=float(vcfg.get("iou_threshold", 0.45)),
        use_tpu=not args.cpu,
    )
    print(f"Detector ready ({detector.runtime_name}, input={detector.in_w}x{detector.in_h}, dtype={detector.in_dtype})")

    drv = None
    bat = None
    ultra = None
    cam = None

    try:
        try:
            bat = BatteryMonitor(cfg)
            v = bat.read_voltage()
            print(f"Battery: {v:.2f} V")
            if not args.dry_run and bat.is_critical(v):
                print(f"ABORT: Battery critically low ({v:.2f} V < {bat.cutoff_voltage:.2f} V).")
                return
        except Exception as e:
            print(f"[WARN] Battery monitor unavailable: {e}")

        if not args.no_ultra:
            try:
                ultra = Ultrasonic(cfg)
                print(f"Ultrasonic ready ({ultra.read_cm():.1f} cm)")
            except Exception as e:
                print(f"[WARN] Ultrasonic unavailable (falling back to visual stop only): {e}")

        if not args.dry_run:
            drv = DriveAndArm(cfg)

        cam = PiCamera(cfg)
        debug_dir = (ROOT / "debug_frames") if args.save_debug else None

        fsm = GarbageCollectorFSM(
            cfg=cfg,
            drv=drv,
            cam=cam,
            detector=detector,
            bat=bat,
            ultra=ultra,
            dry_run=args.dry_run,
            max_items=args.max_items,
            debug_dir=debug_dir,
        )
        fsm.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user — halting safely.")
    finally:
        # Stop motors and relax servos first so a camera/sensor error cannot leave actuators live
        for name, obj in (("drive/arm", drv), ("camera", cam), ("ultrasonic", ultra), ("battery", bat)):
            if obj is not None:
                try:
                    obj.close()
                except Exception as e:
                    print(f"[WARN] Error closing {name}: {e}")
        print("Shutdown complete (motors stopped, servos relaxed).")


if __name__ == "__main__":
    main()
