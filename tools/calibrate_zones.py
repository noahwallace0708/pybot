#!/usr/bin/env python3
"""Physical 60-second calibrator for Grab Zone (y2_norm) and Drop-Off Zone (ultrasonic + red area).

How it works:
  1) Grab Zone: moves arm to 'grab' position with CLAW OPEN so you can place a blue ball
     right between the jaws on the floor -> retracts arm out of view -> tilts head to 30 deg ->
     measures exact Coral YOLO y2_norm and saves it to config/robot_config.json!
  2) Drop-Off Zone: moves arm to 'readydrop' so you can position the robot with the claw
     hanging directly over the cardboard tray -> retracts arm -> measures exact ultrasonic cm
     and red backplate area_ratio and saves them to config/robot_config.json!

Usage:
  python tools/calibrate_zones.py
"""

from __future__ import annotations

import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.coral_detector import CoralYoloDetector
from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, Ultrasonic, load_config, save_config
from src.vision_nav import detect_red_dropoff, select_closest_trash


def main() -> None:
    cfg = load_config()
    vcfg = cfg["vision"]
    scfg = cfg["servos"]

    model_path = ROOT / vcfg["model_path"]
    print(f"Loading Coral model: {model_path}")
    detector = CoralYoloDetector(
        model_path=model_path,
        conf_threshold=float(vcfg.get("conf_threshold", 0.45)),
        iou_threshold=float(vcfg.get("iou_threshold", 0.45)),
        use_tpu=True,
    )

    drv = DriveAndArm(cfg)
    cam = PiCamera(cfg)
    bat = None
    ultra = None
    try:
        bat = BatteryMonitor(cfg)
        print(f"Battery: {bat.read_voltage():.2f} V")
    except Exception:
        pass
    try:
        ultra = Ultrasonic(cfg)
    except Exception as e:
        print(f"[WARN] Ultrasonic unavailable: {e}")

    head_patrol = float(scfg["poses"]["patrol"]["4"])
    head_grab = float(scfg["poses"]["grab"]["4"])

    try:
        # Start safely in patrol
        drv.init_arm_patrol(open_claw=True)

        # === STEP 1: GRAB ZONE ===
        ans = input("\n[1/2] Calibrate GRAB ZONE? (Enter=yes, s=skip): ").strip().lower()
        if ans != "s":
            print("Moving arm to GRAB position with CLAW OPEN (4 -> 1 -> 0, claw stays 90 deg)...")
            grab_pose = scfg["poses"]["grab"]
            drv.ensure_locked_servos()
            drv.open_claw()
            for ch in (4, 1, 0):
                drv.move_servo_smooth(ch, float(grab_pose[str(ch)]))
                time.sleep(0.15)

            input("\n>>> Place a blue ball right inside the OPEN claw jaws on the floor, DO NOT move the robot, then press Enter... ")

            print("Retracting arm to patrol (0 -> 4 -> 1) so camera has a clear view...")
            drv.move_named_pose("patrol", sequential=True, verbose=True)
            print(f"Tilting head down to Grab POV (ch4 -> {head_grab:.0f} deg)...")
            drv.move_servo_smooth(4, head_grab)
            time.sleep(0.4)

            y1_vals = []
            y2_vals = []
            cx_vals = []
            for i in range(8):
                bgr = cam.read_bgr()
                dets = detector.detect(bgr)
                tgt = select_closest_trash(dets)
                if tgt is not None:
                    y1_vals.append(tgt.y1_norm)
                    y2_vals.append(tgt.y2_norm)
                    cx_vals.append(tgt.cx_norm)
                    print(
                        f"  [{i + 1}/8] detected: cx={tgt.cx_norm:.3f}  "
                        f"y1={tgt.y1_norm:.3f}  y2={tgt.y2_norm:.3f}  conf={tgt.conf:.2f}"
                    )
                else:
                    print(f"  [{i + 1}/8] no detection")
                time.sleep(0.15)

            if y1_vals:
                med_y1 = round(statistics.median(y1_vals), 3)
                med_y2 = round(statistics.median(y2_vals), 3)
                med_cx = round(statistics.median(cx_vals), 3)
                print(f"\nMeasured Grab Zone (at exact open-claw spot): median y1={med_y1:.3f}, y2={med_y2:.3f}, cx={med_cx:.3f}")
                print(f"Recommended grab_y1_target_norm = {med_y1:.3f} (closed-loop +/-{cfg['vision'].get('grab_y1_tolerance', 0.04):.3f}, ZERO blind nudge)")
                if input("Save grab_y1_target_norm to config/robot_config.json? (Enter=yes, n=no): ").strip().lower() != "n":
                    cfg["vision"]["grab_y1_target_norm"] = med_y1
                    save_config(cfg)
                    print("Saved grab_y1_target_norm!")
            else:
                print("WARNING: Coral did not see the ball at Grab POV (check if it's below the bottom edge of frame!).")

            drv.move_servo_smooth(4, head_patrol)

        # === STEP 2: DROP-OFF ZONE ===
        ans = input("\n[2/2] Calibrate RED DROP-OFF ZONE? (Enter=yes, s=skip): ").strip().lower()
        if ans != "s":
            print("Moving arm to READYDROP (1 -> 0 -> 3 open)...")
            drv.move_named_pose("readydrop", sequential=True, verbose=True)

            input("\n>>> Slide the robot in front of the RED box so the open claw hangs cleanly OVER the tray, then press Enter... ")

            print("Retracting arm to patrol (0 -> 4 -> 1) to measure unobstructed sensors...")
            drv.move_named_pose("patrol", sequential=True, verbose=True)
            time.sleep(0.4)

            red_areas = []
            ultra_vals = []
            for i in range(8):
                bgr = cam.read_bgr()
                red = detect_red_dropoff(bgr, cfg)
                u_cm = ultra.read_cm() if ultra is not None else None
                if red is not None:
                    red_areas.append(red.area_ratio)
                if u_cm is not None:
                    ultra_vals.append(u_cm)
                r_str = f"area={red.area_ratio:.3f} cx={red.cx_norm:.2f}" if red else "none"
                u_str = f"{u_cm:.1f} cm" if u_cm is not None else "n/a"
                print(f"  [{i + 1}/8] RED={r_str}  |  ultra={u_str}")
                time.sleep(0.15)

            if red_areas:
                med_area = round(statistics.median(red_areas) * 0.92, 3)
                print(f"\nRecommended dropoff_stop_area_ratio = {med_area:.3f}")
                cfg["vision"]["dropoff_stop_area_ratio"] = med_area
            if ultra_vals:
                med_ultra = round(statistics.median(ultra_vals) + 1.5, 1)
                print(f"Recommended dropoff_ultrasonic_stop_cm = {med_ultra:.1f} cm")
                cfg["vision"]["dropoff_ultrasonic_stop_cm"] = med_ultra

            if (red_areas or ultra_vals) and input("Save drop-off thresholds to config/robot_config.json? (Enter=yes, n=no): ").strip().lower() != "n":
                save_config(cfg)
                print("Saved drop-off thresholds!")

        print("\nCalibration complete! Returning to patrol and relaxing.")
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        cam.close()
        drv.close()
        if ultra is not None:
            ultra.close()
        if bat is not None:
            bat.close()


if __name__ == "__main__":
    main()
