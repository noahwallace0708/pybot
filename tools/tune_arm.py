#!/usr/bin/env python3
"""Interactive SSH arm & claw pose tuner.

Lets you jog each servo (0..4) smoothly over SSH, test grab/drop sequences on your
chosen trash props, and save calibrated poses straight into config/robot_config.json.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hardware import BatteryMonitor, DriveAndArm, load_config, save_config

HELP_TEXT = """
Commands:
  <ch> <angle>      Smoothly move servo channel (0..4) to angle (e.g. '3 130')
  +<deg> / -<deg>   Nudge currently selected channel (e.g. '+5' or '-10')
  sel <ch>          Select active channel for +/- nudging (default 0)
  pose <name>       Move to a saved pose (patrol, pre_grab, grab_open, grab_close, carry, release, center)
  save <name>       Save current servo angles as pose <name> in config/robot_config.json
  grab              Run full test sequence: pre_grab -> grab_open -> grab_close -> carry
  drop              Run release test sequence: release -> patrol
  relax             Turn off servo PWM (limp)
  bat               Read battery voltage
  status            Print current angles & saved poses
  q                 Quit (relaxes servos)
"""


def main() -> None:
    cfg = load_config()
    drv = DriveAndArm(cfg)
    bat = None
    try:
        bat = BatteryMonitor(cfg)
    except Exception:
        pass

    selected = 0
    ch_names = {int(v): k for k, v in cfg["servos"]["channels"].items()}

    print("Starting with all servos RELAXED (PWM off) so nothing snaps unexpectedly.")
    print("Tip: jog ONE channel at a time (e.g. '0 90', then '+5' / '-5'), and type 'r' anytime to relax!")
    drv.relax_servos()
    print(HELP_TEXT)

    try:
        while True:
            ang_str = " ".join(f"{ch}:{int(round(a))}" for ch, a in sorted(drv.current_angles.items()))
            raw = input(f"[ch={selected} ({ch_names.get(selected, '?')}) | {ang_str}]> ").strip()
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
                print("Saved poses:", list(cfg["servos"]["poses"].keys()))
            elif cmd == "bat":
                if bat:
                    print(f"Battery: {bat.read_voltage():.2f} V")
                else:
                    print("Battery monitor unavailable.")
            elif cmd in ("r", "relax"):
                drv.relax_servos()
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
                print(f"Channel {selected} -> {final:.0f} deg")
            elif cmd.isdigit() and len(parts) == 2:
                ch = int(parts[0])
                angle = float(parts[1])
                if ch in drv.servos:
                    selected = ch
                    final = drv.move_servo_smooth(ch, angle)
                    print(f"Channel {ch} -> {final:.0f} deg")
                else:
                    print(f"Invalid channel {ch}.")
            elif cmd == "pose" and len(parts) == 2:
                name = parts[1]
                if name in cfg["servos"]["poses"]:
                    drv.move_named_pose(name, sequential=True)
                    print(f"Moved to pose '{name}'.")
                else:
                    print(f"Unknown pose '{name}'. Saved: {list(cfg['servos']['poses'].keys())}")
            elif cmd == "save" and len(parts) == 2:
                name = parts[1]
                cfg["servos"]["poses"][name] = {
                    str(ch): int(round(a)) for ch, a in sorted(drv.current_angles.items())
                }
                save_config(cfg)
                print(f"Saved pose '{name}' -> {cfg['servos']['poses'][name]} to config/robot_config.json")
            elif cmd == "grab":
                for step in ("pre_grab", "grab_open", "grab_close", "carry"):
                    print(f"  -> {step}")
                    drv.move_named_pose(step, sequential=True)
                    time.sleep(0.3)
            elif cmd == "drop":
                for step in ("release", "patrol"):
                    print(f"  -> {step}")
                    drv.move_named_pose(step, sequential=True)
                    time.sleep(0.3)
            else:
                print("Unrecognized command. Type 'help' for options.")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        drv.close()
        if bat:
            bat.close()
        print("Done (servos relaxed).")


if __name__ == "__main__":
    main()
