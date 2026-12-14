#!/usr/bin/env python3
"""Interactive SSH arm & camera-head pose tuner with live Pi-Cam calibration snapshots.

Features:
  - Starts with all servos RELAXED (PWM off) so nothing jumps on startup.
  - Moves slowly & smoothly (default: 1 deg every 0.035s ~= 28 deg/s) to avoid throwing the arm.
  - Lets you save/recall named poses (patrol, pre_grab, grab_open, grab_close, grab_near, grab_far, carry, release)
    directly in config/robot_config.json.
  - Built-in 'snap [label]' captures a Pi Camera frame with a center crosshair, horizontal y2 grid lines
    (0.50..0.90), and current servo angles stamped on the image for easy POV + grab-zone calibration.
"""

from __future__ import annotations

import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, load_config, save_config

SPEED_PRESETS = {
    "crawl": (1, 0.060),  # ~17 deg/s
    "slow": (1, 0.035),   # ~28 deg/s (default)
    "med": (1, 0.020),    # ~50 deg/s
    "fast": (2, 0.015),   # ~133 deg/s
}

HELP_TEXT = """
Commands:
  <ch> <angle>       Slowly move servo channel (0..4) to angle (e.g. '0 90')
  +<deg> / -<deg>    Nudge currently selected channel (e.g. '+5' or '-5')
  sel <ch>           Select active channel for +/- nudging
  speed <preset>     Set servo speed: crawl | slow (default) | med | fast
  pose <name>        Slowly move to a saved pose (patrol, grab_open, grab_close, grab_near, grab_far, carry, release, center)
  save <name>        Save current servo angles as pose <name> in config/robot_config.json
  snap [label]       Capture Pi-Cam photo with crosshair + y2 grid + angles into cal_shots/
  grab               Run full pickup sequence: pre_grab -> grab_open -> grab_close -> carry
  drop               Run release sequence: release -> patrol
  r / relax          Immediately cut PWM to all servos (emergency limp mode)
  bat                Read battery voltage
  status             Print current angles, speed, and saved poses
  q                  Quit (relaxes all servos)
"""


def _save_calibration_snap(cam: PiCamera, angles: dict[int, float], label: str | None) -> Path:
    import cv2

    out_dir = ROOT / "cal_shots"
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = cam.read_bgr().copy()
    h, w = frame.shape[:2]

    # Vertical center crosshair + deadzone guides (+/- 8% of width)
    cx = w // 2
    dz = int(round(w * 0.08))
    cv2.line(frame, (cx, 0), (cx, h), (0, 255, 0), 1)
    cv2.line(frame, (cx - dz, 0), (cx - dz, h), (0, 180, 0), 1)
    cv2.line(frame, (cx + dz, 0), (cx + dz, h), (0, 180, 0), 1)

    # Horizontal y2_norm distance grid lines (0.50 .. 0.90)
    for y_norm in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        y = int(round(y_norm * h))
        color = (0, 255, 255) if y_norm in (0.75, 0.80, 0.85) else (200, 200, 200)
        cv2.line(frame, (0, y), (w, y), color, 1)
        cv2.putText(
            frame,
            f"y={y_norm:.2f}",
            (6, max(14, y - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    # Stamp servo angles at top-left
    ang_text = "  ".join(f"ch{ch}:{int(round(a))}" for ch, a in sorted(angles.items()))
    cv2.rectangle(frame, (0, 0), (w, 26), (0, 0, 0), -1)
    cv2.putText(
        frame,
        ang_text,
        (8, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )

    ts = datetime.now().strftime("%H%M%S")
    safe_label = "".join(c if (c.isalnum() or c in "-_") else "_" for c in (label or "snap"))
    out_path = out_dir / f"{safe_label}_{ts}.jpg"
    cv2.imwrite(str(out_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    return out_path


def main() -> None:
    cfg = load_config()
    drv = DriveAndArm(cfg)
    drv.step_deg, drv.step_delay = SPEED_PRESETS["slow"]
    current_speed_name = "slow"

    bat = None
    try:
        bat = BatteryMonitor(cfg)
    except Exception:
        pass

    cam: PiCamera | None = None
    selected = 0
    ch_names = {int(v): k for k, v in cfg["servos"]["channels"].items()}
    energized: set[int] = set()

    print("Starting with all servos RELAXED (PWM off) and speed='slow' (1 deg / 0.035s).")
    print("Note: The very first command to a relaxed servo sets its initial PWM angle directly")
    print("      (servos have no position feedback while limp); all moves after that ramp slowly.")
    print("Type 'r' anytime to relax all servos, or 'snap <name>' to capture a grid photo.")
    drv.relax_servos()
    print(HELP_TEXT)

    try:
        while True:
            ang_str = " ".join(
                f"{ch}:{int(round(a))}{'' if ch in energized else '?'}"
                for ch, a in sorted(drv.current_angles.items())
            )
            raw = input(f"[{current_speed_name} | ch={selected} ({ch_names.get(selected, '?')}) | {ang_str}]> ").strip()
            if not raw:
                continue
            parts = raw.split()
            cmd = parts[0].lower()

            if cmd in ("q", "quit", "exit"):
                break
            elif cmd in ("h", "help", "?"):
                print(HELP_TEXT)
            elif cmd == "status":
                print("Current angles:", {ch: int(round(a)) for ch, a in sorted(drv.current_angles.items())})
                print("Energized channels:", sorted(energized))
                print(f"Speed preset: {current_speed_name} (step={drv.step_deg} deg, delay={drv.step_delay}s)")
                print("Saved poses:", list(cfg["servos"]["poses"].keys()))
            elif cmd == "speed" and len(parts) == 2:
                preset = parts[1].lower()
                if preset in SPEED_PRESETS:
                    drv.step_deg, drv.step_delay = SPEED_PRESETS[preset]
                    current_speed_name = preset
                    print(f"Speed set to '{preset}' (step={drv.step_deg} deg, delay={drv.step_delay}s).")
                else:
                    print(f"Unknown speed '{preset}'. Options: {list(SPEED_PRESETS.keys())}")
            elif cmd == "bat":
                if bat:
                    print(f"Battery: {bat.read_voltage():.2f} V")
                else:
                    print("Battery monitor unavailable.")
            elif cmd in ("r", "relax"):
                drv.relax_servos()
                energized.clear()
                print("Servos relaxed (PWM off).")
            elif cmd == "sel" and len(parts) == 2:
                ch = int(parts[1])
                if ch in drv.servos:
                    selected = ch
                else:
                    print(f"Invalid channel {ch}. Valid: {list(drv.servos.keys())}")
            elif (cmd.startswith("+") or cmd.startswith("-")) and len(parts) == 1:
                delta = float(cmd)
                target = drv.current_angles[selected] + delta
                final = drv.move_servo_smooth(selected, target)
                energized.add(selected)
                print(f"Channel {selected} -> {final:.0f} deg")
            elif cmd.isdigit() and len(parts) == 2:
                ch = int(parts[0])
                angle = float(parts[1])
                if ch in drv.servos:
                    selected = ch
                    if ch not in energized:
                        final = drv.set_servo_immediate(ch, angle)
                        energized.add(ch)
                        print(f"Channel {ch} initialized -> {final:.0f} deg (subsequent moves will ramp slowly)")
                    else:
                        final = drv.move_servo_smooth(ch, angle)
                        print(f"Channel {ch} -> {final:.0f} deg")
                else:
                    print(f"Invalid channel {ch}.")
            elif cmd == "pose" and len(parts) == 2:
                name = parts[1]
                if name in cfg["servos"]["poses"]:
                    drv.move_named_pose(name, sequential=True, verbose=True)
                    energized.update(drv.energized)
                    print(f"Moved slowly to pose '{name}'.")
                else:
                    print(f"Unknown pose '{name}'. Saved: {list(cfg['servos']['poses'].keys())}")
            elif cmd == "save" and len(parts) == 2:
                name = parts[1]
                order = cfg["servos"].get("pose_orders", {}).get(name)
                target_chs = order if order is not None else sorted(drv.current_angles.keys())
                cfg["servos"]["poses"][name] = {
                    str(ch): int(round(drv.current_angles[ch])) for ch in target_chs if ch in drv.current_angles
                }
                save_config(cfg)
                print(f"Saved pose '{name}' -> {cfg['servos']['poses'][name]} to config/robot_config.json")
            elif cmd == "snap":
                label = parts[1] if len(parts) >= 2 else "snap"
                if cam is None:
                    print("Starting Pi Camera...")
                    cam = PiCamera(cfg)
                out_path = _save_calibration_snap(cam, drv.current_angles, label)
                print(f"Saved calibration photo -> {out_path}")
            elif cmd == "grab":
                for step in ("grab", "patrol"):
                    drv.move_named_pose(step, sequential=True, verbose=True)
                    energized.update(drv.energized)
                    time.sleep(0.4)
            elif cmd == "drop":
                for step in ("readydrop", "patrol"):
                    drv.move_named_pose(step, sequential=True, verbose=True)
                    energized.update(drv.energized)
                    time.sleep(0.4)
            else:
                print("Unrecognized command. Type 'help' for options.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        if cam is not None:
            cam.close()
        drv.close()
        if bat:
            bat.close()
        print("Done (servos relaxed).")


if __name__ == "__main__":
    main()
