#!/usr/bin/env python3
"""Modular hardware & Coral Edge TPU verification CLI for RaspTank V4.

Examples:
  # Safe bench checks on wall USB-C power (no motors/servos):
  python tools/test_hardware.py --i2c --coral --camera --throttled

  # Battery & sensor checks (with 18650 cells installed, HAT switch ON):
  python tools/test_hardware.py --battery --ir --ultra

  # Actuator checks (lift robot off table first!):
  python tools/test_hardware.py --motors --servos --throttled

  # Benchmark a compiled Edge TPU model:
  python tools/test_hardware.py --coral --model models/trash_yolov8n_320_edgetpu.tflite
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import BatteryMonitor, DriveAndArm, LineTracker, PiCamera, Ultrasonic, load_config


def check_i2c() -> None:
    print("\n--- [I2C Bus Scan] ---")
    res = subprocess.run(["i2cdetect", "-y", "1"], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"FAIL: i2cdetect error: {res.stderr.strip()}")
        return
    print(res.stdout.strip())
    found_pca = "5f" in res.stdout.lower()
    found_adc = "48" in res.stdout.lower()
    print(f"PCA9685 (0x5f motors/servos): {'OK' if found_pca else 'NOT FOUND'}")
    print(f"ADS7830 (0x48 battery ADC):   {'OK' if found_adc else 'NOT FOUND'}")


def check_throttled() -> None:
    print("\n--- [Pi Power / Under-Voltage Status] ---")
    res = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True)
    if res.returncode != 0:
        print(f"vcgencmd unavailable: {res.stderr.strip()}")
        return
    raw = res.stdout.strip()
    print(raw)
    try:
        val = int(raw.split("=")[1], 16)
        if val == 0:
            print("OK: No under-voltage or thermal throttling detected.")
        else:
            if val & 0x1:
                print("WARNING: Under-voltage detected RIGHT NOW!")
            if val & 0x10000:
                print("WARNING: Under-voltage occurred since boot!")
            if val & 0x4:
                print("WARNING: Currently throttled!")
            if val & 0x40000:
                print("WARNING: Throttling occurred since boot!")
    except Exception:
        pass


def check_battery(cfg: dict) -> None:
    print("\n--- [Battery Voltage (ADS7830 @ 0x48)] ---")
    mon = BatteryMonitor(cfg)
    try:
        v = mon.read_voltage(samples=9)
        status = "CRITICAL" if mon.is_critical(v) else ("LOW" if mon.is_low(v) else "OK")
        print(f"Pack voltage: {v:.2f} V  ({v / 2.0:.2f} V/cell avg) -> {status}")
    finally:
        mon.close()


def check_coral(model_path: str | None) -> None:
    print("\n--- [Google Coral USB Edge TPU] ---")
    lsusb = subprocess.run(["lsusb"], capture_output=True, text=True)
    coral_lines = [
        line for line in lsusb.stdout.splitlines()
        if any(k in line.lower() for k in ("1a6e:089a", "18d1:9302", "google", "unichip"))
    ]
    if coral_lines:
        for line in coral_lines:
            print("USB:", line)
    else:
        print("WARNING: Coral USB device not visible in lsusb (check USB 3.0 cable/port).")

    try:
        from src.coral_detector import _import_litert

        _, load_delegate, runtime_name = _import_litert()
        print(f"Runtime imported: {runtime_name}")
        delegate = load_delegate("libedgetpu.so.1")
        print(f"Delegate libedgetpu.so.1 loaded: OK ({delegate})")
    except Exception as e:
        print(f"FAIL loading Edge TPU delegate: {e}")
        return

    if model_path:
        import numpy as np
        from src.coral_detector import CoralYoloDetector

        print(f"Benchmarking model on Coral: {model_path}")
        det = CoralYoloDetector(model_path, use_tpu=True)
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        # Warmup
        for _ in range(5):
            det.detect(dummy)
        t0 = time.perf_counter()
        n = 30
        for _ in range(n):
            det.detect(dummy)
        dt = (time.perf_counter() - t0) / n
        print(f"Avg inference + postprocess: {dt * 1000:.1f} ms ({1.0 / dt:.1f} FPS)")


def check_camera(cfg: dict) -> None:
    print("\n--- [Pi Camera (picamera2)] ---")
    import cv2

    cam = PiCamera(cfg)
    try:
        frame = cam.read_bgr()
        out_path = ROOT / "test_frame.jpg"
        cv2.imwrite(str(out_path), frame)
        print(f"Captured frame shape={frame.shape}, dtype={frame.dtype} -> saved {out_path}")
    finally:
        cam.close()


def check_ir(cfg: dict) -> None:
    print("\n--- [3-CH IR Line Tracker (5 readings)] ---")
    lt = LineTracker(cfg)
    try:
        for i in range(5):
            l, m, r = lt.read()
            print(f"  [{i + 1}/5] left={l}  mid={m}  right={r}")
            time.sleep(0.25)
    finally:
        lt.close()


def check_ultra(cfg: dict) -> None:
    print("\n--- [HC-SR04 Ultrasonic (5 readings)] ---")
    u = Ultrasonic(cfg)
    try:
        for i in range(5):
            print(f"  [{i + 1}/5] distance={u.read_cm():.1f} cm")
            time.sleep(0.25)
    finally:
        u.close()


def check_motors(cfg: dict, scan_all: bool = False, speed: float = 0.6) -> None:
    from adafruit_motor import motor
    from src.hardware import MOTOR_CHANNELS

    print("\n--- [DC Track Motors (MAKE SURE TRACKS ARE OFF THE TABLE!)] ---")
    drv = DriveAndArm(cfg)
    try:
        if scan_all:
            print(f"Scanning all 4 motor ports (M1..M4) individually at speed={speed}...")
            for port_num, (in1, in2) in sorted(MOTOR_CHANNELS.items()):
                m = motor.DCMotor(drv.pca.channels[in1], drv.pca.channels[in2])
                m.decay_mode = motor.SLOW_DECAY
                print(f"  Testing M{port_num} (PCA channels {in1}/{in2}) forward...")
                m.throttle = speed
                time.sleep(0.7)
                m.throttle = 0.0
                time.sleep(0.4)
            print("Motor port scan complete. Update left_channel/right_channel in config/robot_config.json if needed.")
            return

        for label, fn in [
            (f"Forward ({speed})", lambda: drv.drive_forward(speed)),
            (f"Backward ({speed})", lambda: drv.drive_backward(speed)),
            (f"Turn Left ({speed})", lambda: drv.turn_left(speed)),
            (f"Turn Right ({speed})", lambda: drv.turn_right(speed)),
        ]:
            print(f"  {label}...")
            fn()
            time.sleep(0.7)
            drv.stop_motors()
            time.sleep(0.4)
        print("Motors test complete.")
    finally:
        drv.close()


def check_servos(cfg: dict, channel: int | None = None, angle: float = 90.0, nudge: float = 5.0) -> None:
    print("\n--- [Servos Safe Low-Range Test] ---")
    drv = DriveAndArm(cfg)
    try:
        channels = [channel] if channel is not None else sorted(drv.servos.keys())
        for ch in channels:
            if ch not in drv.servos:
                print(f"  Skipping invalid channel {ch}")
                continue
            lo = max(0.0, angle - nudge)
            hi = min(180.0, angle + nudge)
            print(f"  Channel {ch}: gentle pulse {angle:.0f} -> {hi:.0f} -> {lo:.0f} -> {angle:.0f} then RELAX")
            drv.set_servo_immediate(ch, angle)
            time.sleep(0.25)
            drv.move_servo_smooth(ch, hi, step_deg=1, step_delay=0.02)
            drv.move_servo_smooth(ch, lo, step_deg=1, step_delay=0.02)
            drv.move_servo_smooth(ch, angle, step_deg=1, step_delay=0.02)
            drv.relax_servos([ch])
            time.sleep(0.25)
        print("Servos test complete (all channels relaxed).")
    finally:
        drv.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="RaspTank V4 + Coral hardware verifier")
    parser.add_argument("--i2c", action="store_true", help="Scan I2C bus for 0x5f and 0x48")
    parser.add_argument("--battery", action="store_true", help="Read battery voltage via ADS7830")
    parser.add_argument("--coral", action="store_true", help="Verify Coral USB & libedgetpu delegate")
    parser.add_argument("--model", type=str, default=None, help="Optional .tflite model to benchmark with --coral")
    parser.add_argument("--camera", action="store_true", help="Capture a test frame via picamera2")
    parser.add_argument("--ir", action="store_true", help="Read 3-CH IR line tracker")
    parser.add_argument("--ultra", action="store_true", help="Read HC-SR04 ultrasonic sensor")
    parser.add_argument("--motors", action="store_true", help="Pulse left/right track motors")
    parser.add_argument("--scan-motors", action="store_true", help="Test all 4 HAT motor ports (M1..M4) individually")
    parser.add_argument("--motor-speed", type=float, default=0.6, help="Motor test throttle 0.0..1.0 (default 0.6)")
    parser.add_argument("--servos", action="store_true", help="Gently nudge servos one at a time and immediately relax")
    parser.add_argument("--servo-ch", type=int, default=None, help="Test only one servo channel (0..4)")
    parser.add_argument("--servo-angle", type=float, default=90.0, help="Center angle for --servos test (default 90)")
    parser.add_argument("--servo-nudge", type=float, default=5.0, help="Safe +/- degree nudge for --servos (default 5)")
    parser.add_argument("--throttled", action="store_true", help="Check Pi under-voltage / throttling flags")
    args = parser.parse_args()

    if not any([
        args.i2c, args.battery, args.coral, args.camera,
        args.ir, args.ultra, args.motors, args.scan_motors, args.servos, args.throttled,
    ]):
        parser.print_help()
        return

    cfg = load_config()
    if args.i2c:
        check_i2c()
    if args.battery:
        check_battery(cfg)
    if args.coral:
        check_coral(args.model)
    if args.camera:
        check_camera(cfg)
    if args.ir:
        check_ir(cfg)
    if args.ultra:
        check_ultra(cfg)
    if args.scan_motors:
        check_motors(cfg, scan_all=True, speed=args.motor_speed)
    elif args.motors:
        check_motors(cfg, scan_all=False, speed=args.motor_speed)
    if args.servos:
        check_servos(cfg, channel=args.servo_ch, angle=args.servo_angle, nudge=args.servo_nudge)
    if args.throttled:
        check_throttled()


if __name__ == "__main__":
    main()
