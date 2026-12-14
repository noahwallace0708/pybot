#!/usr/bin/env python3
"""Interactive pose-cycle & camera-POV verifier for RaspTank V4.

Tests the exact mission transitions with your calibrated collision-free servo orders:
  1. patrol (empty)  : ch2=120 locked, ch3=90 open, then 0->10, 4->5, 1->50
  2. grab            : ensures ch3=90 open, then 4->30, 1->80, 0->100, 3->115 (close)
  3. patrol (carry)  : 0->10, 4->5, 1->50 (leaves ch3 CLOSED at 115!)
  4. readydrop       : 1->120, 0->70, 3->90 (open; leaves ch4 at 5!)
  5. patrol (empty)  : 0->10, 4->5, 1->50 (leaves ch3 OPEN at 90!)

Also includes 'snap [label]' to capture grid-overlaid Pi Camera photos at each pose.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, load_config

MISSION_CYCLE = [
    ("patrol", "Patrol (empty — head up, arm tucked, claw open)"),
    ("grab", "Grab (head down, unfold, lower, close claw)"),
    ("patrol", "Carry / Return (arm tucked, head up, claw STAYS CLOSED)"),
    ("readydrop", "ReadyDrop (unfold, lower, open claw, head STAYS UP)"),
]

HELP_TEXT = """
Commands:
  Enter / n        Advance to the next step in the mission cycle
  patrol           Execute 'patrol' (order: 0 -> 4 -> 1; does NOT touch claw ch3)
  grab             Execute 'grab' (pre-opens ch3 if closed, then 4 -> 1 -> 0 -> 3)
  readydrop        Execute 'readydrop' (order: 1 -> 0 -> 3; does NOT touch head ch4)
  head <angle>     Test a camera head angle (ch4 only) while holding current arm pose
  snap [label]     Save a Pi-Cam photo with crosshair + y2 grid lines to cal_shots/
  bat              Check battery voltage
  r / relax        Emergency relax (cuts PWM to all servos)
  q                Quit (relaxes servos)
"""


def _save_snap(cam: PiCamera, angles: dict[int, float], label: str) -> Path:
    import cv2

    out_dir = ROOT / "cal_shots"
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = cam.read_bgr().copy()
    h, w = frame.shape[:2]

    cx = w // 2
    dz = int(round(w * 0.08))
    cv2.line(frame, (cx, 0), (cx, h), (0, 255, 0), 1)
    cv2.line(frame, (cx - dz, 0), (cx - dz, h), (0, 180, 0), 1)
    cv2.line(frame, (cx + dz, 0), (cx + dz, h), (0, 180, 0), 1)

    for y_norm in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        y = int(round(y_norm * h))
        color = (0, 255, 255) if y_norm in (0.75, 0.80, 0.85) else (200, 200, 200)
        cv2.line(frame, (0, y), (w, y), color, 1)
        cv2.putText(frame, f"y={y_norm:.2f}", (6, max(14, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    ang_text = f"{label} | " + " ".join(f"ch{c}:{int(round(a))}" for c, a in sorted(angles.items()))
    cv2.rectangle(frame, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(frame, ang_text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    ts = datetime.now().strftime("%H%M%S")
    safe = "".join(c if (c.isalnum() or c in "-_") else "_" for c in label)
    out_path = out_dir / f"{safe}_{ts}.jpg"
    cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def main() -> None:
    cfg = load_config()
    drv = DriveAndArm(cfg)
    bat = None
    try:
        bat = BatteryMonitor(cfg)
    except Exception:
        pass
    cam: PiCamera | None = None

    print("=== RaspTank Pose Cycle Tester ===")
    print("Locked servos:", drv.locked_servos)
    print("Pose orders:  ", drv.pose_orders)
    print(HELP_TEXT)

    step_idx = 0
    initialized = False

    try:
        while True:
            next_pose, next_desc = MISSION_CYCLE[step_idx]
            ang_str = " ".join(
                f"{c}:{int(round(a))}{'' if c in drv.energized else '?'}"
                for c, a in sorted(drv.current_angles.items())
            )
            prompt = f"[{ang_str}] Next -> {next_pose} (Enter) > "
            raw = input(prompt).strip()
            parts = raw.split()
            cmd = parts[0].lower() if parts else "n"

            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("h", "help", "?"):
                print(HELP_TEXT)
            elif cmd in ("r", "relax"):
                drv.relax_servos()
                initialized = False
                print("All servos relaxed (PWM off).")
            elif cmd == "bat":
                print(f"Battery: {bat.read_voltage():.2f} V" if bat else "Battery monitor unavailable.")
            elif cmd in ("n", "next"):
                print(f"Step {step_idx + 1}/{len(MISSION_CYCLE)}: {next_desc}")
                if not initialized:
                    drv.init_arm_patrol(open_claw=True)
                    initialized = True
                else:
                    drv.move_named_pose(next_pose, sequential=True, verbose=True)
                step_idx = (step_idx + 1) % len(MISSION_CYCLE)
            elif cmd in ("patrol", "grab", "readydrop"):
                if not initialized and cmd == "patrol":
                    drv.init_arm_patrol(open_claw=True)
                    initialized = True
                else:
                    drv.move_named_pose(cmd, sequential=True, verbose=True)
                    initialized = True
            elif cmd == "head" and len(parts) == 2:
                angle = float(parts[1])
                final = drv.move_servo_smooth(4, angle)
                print(f"Head ch4 -> {final:.0f} deg")
            elif cmd == "snap":
                label = parts[1] if len(parts) >= 2 else f"pose_{MISSION_CYCLE[(step_idx - 1) % len(MISSION_CYCLE)][0]}"
                if cam is None:
                    print("Starting Pi Camera...")
                    cam = PiCamera(cfg)
                path = _save_snap(cam, drv.current_angles, label)
                print(f"Saved -> {path}")
            else:
                print("Unknown command. Type 'help' or press Enter to advance cycle.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if cam is not None:
            cam.close()
        drv.close()
        if bat:
            bat.close()
        print("Done (all servos relaxed).")


if __name__ == "__main__":
    main()
