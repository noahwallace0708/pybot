#!/usr/bin/env python3
"""Center all arm/camera servos to 90 degrees on demand (replaces Adeept WebServer.py boot centering)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import DriveAndArm, load_config


def main() -> None:
    cfg = load_config()
    drv = DriveAndArm(cfg)
    try:
        print("Centering servos (channels 0..4) sequentially to 90 degrees...")
        for ch in sorted(drv.servos.keys()):
            drv.set_servo_immediate(ch, 90)
            print(f"  Channel {ch} -> 90 deg")
            time.sleep(0.25)
        print("Servos centered and holding. Press Ctrl+C to relax and exit.")
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nRelaxing servos and exiting.")
    finally:
        drv.close()


if __name__ == "__main__":
    main()
