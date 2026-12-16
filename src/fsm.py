"""Autonomous Free-Roam Garbage Collector Finite State Machine (FSM) for RaspTank V4 + Coral.

States:
  1. SEARCH         : Step-and-pause 360 scan + short forward bursts inside green painter's tape bounds.
  2. APPROACH       : 2-stage closest-first centering & advance:
                        - Stage A (head=5 patrol POV): center & advance until object approaches bottom
                        - Stage B (head=30 grab POV, arm still tucked): fine-center & creep into Grab Zone
  3. GRASP          : Tracks halted -> execute calibrated 'grab' pose -> lift into 'patrol' (claw stays closed!).
  4. RETURN_TO_BASE : Spin-scan for bright red drop-off backplate -> drive straight toward it -> stop via
                      ultrasonic distance OR red box area threshold.
  5. RELEASE        : Tracks halted -> 'readydrop' (opens claw over tray) -> 'patrol' -> back up & turn around.
"""

from __future__ import annotations

import enum
import statistics
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2

from src.coral_detector import CoralYoloDetector, Detection
from src.hardware import BatteryMonitor, DriveAndArm, PiCamera, Ultrasonic
from src.vision_nav import (
    RedBox,
    TapeStatus,
    annotate_debug_frame,
    detect_green_tape_boundary,
    detect_red_dropoff,
    select_closest_trash,
)


class State(enum.Enum):
    SEARCH = "SEARCH"
    APPROACH_FAR = "APPROACH_FAR"
    APPROACH_NEAR = "APPROACH_NEAR"
    GRASP = "GRASP"
    RETURN_TO_BASE = "RETURN_TO_BASE"
    RELEASE = "RELEASE"


class GarbageCollectorFSM:
    def __init__(
        self,
        cfg: dict,
        drv: Optional[DriveAndArm],
        cam: PiCamera,
        detector: CoralYoloDetector,
        bat: Optional[BatteryMonitor] = None,
        ultra: Optional[Ultrasonic] = None,
        dry_run: bool = False,
        max_items: int = 0,
        debug_dir: Optional[Path] = None,
    ):
        self.cfg = cfg
        self.drv = drv
        self.cam = cam
        self.detector = detector
        self.bat = bat
        self.ultra = ultra
        self.dry_run = dry_run
        self.max_items = max_items
        self.debug_dir = debug_dir
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        vcfg = cfg["vision"]
        mcfg = cfg["motors"]
        scfg = cfg["servos"]

        self.drive_speed = float(mcfg.get("default_speed", 0.55))
        self.turn_speed = float(mcfg.get("turn_speed", 0.55))
        self.creep_speed = max(0.38, self.drive_speed * 0.78)
        self.fine_speed = max(0.36, self.creep_speed * 0.85)

        self.head_patrol = float(scfg["poses"]["patrol"]["4"])
        self.head_grab = float(scfg["poses"]["grab"]["4"])

        self.center_deadzone = float(vcfg.get("center_deadzone_norm", 0.08))
        self.far_to_near_y2 = float(vcfg.get("far_to_near_y2_norm", 0.76))
        self.grab_y1_target = float(vcfg.get("grab_y1_target_norm", 0.68))
        self.grab_y1_tol = float(vcfg.get("grab_y1_tolerance", 0.04))
        self.grab_extra_creep = float(vcfg.get("grab_extra_creep_sec", 0.065))
        self.dropoff_stop_area = float(vcfg.get("dropoff_stop_area_ratio", 0.28))
        self.dropoff_ultra_cm = float(vcfg.get("dropoff_ultrasonic_stop_cm", 4.5))
        self.dropoff_final_nudge = float(vcfg.get("dropoff_final_nudge_sec", 0.0))

        self.state = State.SEARCH
        self.collected_count = 0
        self.locked_pos: Optional[Tuple[float, float]] = None
        self.lost_frames = 0
        self.confirm_frames = 0
        self.scan_steps = 0
        self.near_reversals = 0
        self.near_last_dir: Optional[int] = None
        self.near_last_y1: Optional[float] = None
        self.near_last_y2: Optional[float] = None
        self.near_last_err_x: float = 0.0
        self.near_recovery_backed_up = False
        self.grab_retries = 0
        self.max_grab_retries = int(vcfg.get("max_grab_retries", 2))
        self.verify_backup_sec = float(vcfg.get("post_grab_backup_sec", 0.42))
        self.verify_y2_min = float(vcfg.get("post_grab_verify_y2_min", 0.65))
        self.verify_max_err_x = float(vcfg.get("post_grab_verify_max_err_x", 0.30))
        self.last_bat_check = 0.0
        self.last_voltage: Optional[float] = None
        self.bat_read_errors = 0
        self.tick_count = 0

    # --- Safe actuation helpers (respect --dry-run) ---

    def _stop(self) -> None:
        if not self.dry_run and self.drv is not None:
            self.drv.stop_motors()

    def _pulse_drive(self, forward: bool, duration: float, speed: Optional[float] = None) -> None:
        if self.dry_run or self.drv is None:
            time.sleep(0.05)
            return
        spd = self.drive_speed if speed is None else speed
        if forward:
            self.drv.drive_forward(spd)
        else:
            self.drv.drive_backward(spd)
        time.sleep(duration)
        self.drv.stop_motors()
        time.sleep(0.12)  # Brief settle so next camera frame is crisp (no motion blur)

    def _pulse_turn(self, turn_right: bool, duration: float, speed: Optional[float] = None) -> None:
        if self.dry_run or self.drv is None:
            time.sleep(0.05)
            return
        spd = self.turn_speed if speed is None else speed
        if turn_right:
            self.drv.turn_right(spd)
        else:
            self.drv.turn_left(spd)
        time.sleep(duration)
        self.drv.stop_motors()
        time.sleep(0.14)

    def _set_head(self, angle: float) -> None:
        if self.dry_run or self.drv is None:
            return
        self.drv.stop_motors()
        self.drv.move_servo_smooth(4, angle)
        time.sleep(0.2)

    def _read_ultra_cm(self) -> Optional[float]:
        if self.ultra is None:
            return None
        try:
            return self.ultra.read_cm()
        except Exception:
            return None

    def _check_battery_ok(self) -> bool:
        if self.bat is None:
            return True
        now = time.monotonic()
        if now - self.last_bat_check < 5.0:
            return True
        self.last_bat_check = now
        try:
            v = self.bat.read_voltage(samples=5)
        except Exception as e:
            self.bat_read_errors += 1
            print(f"[WARN] Battery I2C read failed ({self.bat_read_errors}/3): {e}")
            if self.bat_read_errors >= 3:
                print("[SAFETY] Battery monitor failed 3 consecutive times — HALTING!")
                return False
            return True
        self.bat_read_errors = 0
        self.last_voltage = v
        if self.bat.is_critical(v):
            print(f"[SAFETY] CRITICAL BATTERY {v:.2f} V (< {self.bat.cutoff_voltage:.2f} V) — HALTING!")
            return False
        if self.bat.is_low(v):
            print(f"[WARN] Low battery: {v:.2f} V")
        return True

    def _maybe_save_debug(
        self,
        bgr,
        detections,
        target,
        tape: TapeStatus,
        red_box: Optional[RedBox],
        ultra_cm: Optional[float],
        force: bool = False,
    ) -> None:
        if self.debug_dir is None:
            return
        if not force and (self.tick_count % 5 != 0):
            return
        vis = annotate_debug_frame(
            bgr,
            self.state.value,
            detections,
            target,
            tape,
            red_box,
            ultra_cm,
            self.last_voltage,
            self.cfg,
        )
        ts = datetime.now().strftime("%H%M%S_%f")[:-3]
        cv2.imwrite(str(self.debug_dir / f"{self.tick_count:04d}_{self.state.value}_{ts}.jpg"), vis)

    # --- State Transitions ---

    def _enter_search(self) -> None:
        self._stop()
        self._set_head(self.head_patrol)
        self.state = State.SEARCH
        self.locked_pos = None
        self.lost_frames = 0
        self.confirm_frames = 0
        self.scan_steps = 0
        self.grab_retries = 0
        print(f"\n[FSM] -> SEARCH (collected={self.collected_count})")

    def run(self) -> None:
        if not self.dry_run and self.drv is not None:
            print("[INIT] Locking wrist ch2=120, opening claw ch3=90, moving to patrol pose...")
            self.drv.init_arm_patrol(open_claw=True)
            time.sleep(0.3)

        self._enter_search()

        while True:
            self.tick_count += 1
            if not self._check_battery_ok():
                break
            if self.max_items > 0 and self.collected_count >= self.max_items:
                print(f"[FSM] Reached target count ({self.collected_count}/{self.max_items}). Mission complete!")
                break

            bgr = self.cam.read_bgr()
            tape = detect_green_tape_boundary(bgr, self.cfg)
            ultra_cm = self._read_ultra_cm()

            # Dry-run mode: live sensor/detector readout without moving motors/servos
            if self.dry_run:
                dets = self.detector.detect(bgr)
                tgt = select_closest_trash(dets, self.locked_pos)
                red = detect_red_dropoff(bgr, self.cfg)
                self._maybe_save_debug(bgr, dets, tgt, tape, red, ultra_cm, force=(self.tick_count % 3 == 0))
                t_info = f"cx={tgt.cx_norm:.2f} y1={tgt.y1_norm:.2f} y2={tgt.y2_norm:.2f} conf={tgt.conf:.2f}" if tgt else "none"
                r_info = f"cx={red.cx_norm:.2f} area={red.area_ratio:.2f}" if red else "none"
                u_info = f"{ultra_cm:.1f}cm" if ultra_cm is not None else "n/a"
                print(
                    f"[DRY #{self.tick_count:03d}] trash({len(dets)}): {t_info} | "
                    f"tape={tape.detected}({tape.area_ratio:.2f}) | red={r_info} | ultra={u_info}"
                )
                time.sleep(0.25)
                continue

            if self.state == State.SEARCH:
                self._step_search(bgr, tape, ultra_cm)
            elif self.state == State.APPROACH_FAR:
                self._step_approach_far(bgr, tape, ultra_cm)
            elif self.state == State.APPROACH_NEAR:
                self._step_approach_near(bgr, tape, ultra_cm)
            elif self.state == State.GRASP:
                self._step_grasp()
            elif self.state == State.RETURN_TO_BASE:
                self._step_return_to_base(bgr, tape, ultra_cm)
            elif self.state == State.RELEASE:
                self._step_release()

    # --- Individual States ---

    def _step_search(self, bgr, tape: TapeStatus, ultra_cm: Optional[float]) -> None:
        dets = self.detector.detect(bgr)
        tgt = select_closest_trash(dets)
        self._maybe_save_debug(bgr, dets, tgt, tape, None, ultra_cm)

        if tgt is not None:
            self.confirm_frames += 1
            print(f"  [SEARCH] Spotted trash ({self.confirm_frames}/2): cx={tgt.cx_norm:.2f} y2={tgt.y2_norm:.2f} conf={tgt.conf:.2f}")
            if self.confirm_frames >= 2:
                self.locked_pos = (tgt.cx_norm, tgt.y2_norm)
                self.lost_frames = 0
                self.state = State.APPROACH_FAR
                print("[FSM] -> APPROACH_FAR")
            return

        self.confirm_frames = 0

        # Full 360-deg step-and-pause scan in place (18 steps x 0.32s ~= 360 deg).
        # Spinning in place cannot cross the green tape, so we do NOT let tape/ultra
        # interrupt mid-sweep — we only check boundaries when repositioning forward.
        if self.scan_steps < 18:
            self.scan_steps += 1
            self._pulse_turn(turn_right=True, duration=0.32)
            return

        # Full 360 scan came up empty -> reposition cleanly inside the arena on a new heading
        if tape.detected:
            turn_right = tape.cx_norm < 0.5  # Tape on left -> turn right away from it
            print(f"  [SEARCH] 360 scan clear, green tape ahead (ratio={tape.area_ratio:.2f}, cx={tape.cx_norm:.2f}) -> backing up & turning inward")
            self._pulse_drive(forward=False, duration=0.45)
            self._pulse_turn(turn_right=turn_right, duration=0.85)
        elif ultra_cm is not None and ultra_cm < 22.0:
            print(f"  [SEARCH] 360 scan clear, obstacle ahead ({ultra_cm:.1f} cm) -> backing up & turning")
            self._pulse_drive(forward=False, duration=0.35)
            self._pulse_turn(turn_right=True, duration=0.85)
        else:
            print("  [SEARCH] Full 360 scan clear -> turning to new heading & repositioning forward")
            self._pulse_turn(turn_right=True, duration=0.60)
            # Re-check boundary on the new heading before driving forward
            check_bgr = self.cam.read_bgr()
            check_tape = detect_green_tape_boundary(check_bgr, self.cfg)
            check_ultra = self._read_ultra_cm()
            if check_tape.detected or (check_ultra is not None and check_ultra < 20.0):
                print("  [SEARCH] New heading blocked by tape/obstacle -> turning further inward")
                self._pulse_turn(turn_right=(check_tape.cx_norm < 0.5 if check_tape.detected else True), duration=0.75)
            else:
                self._pulse_drive(forward=True, duration=0.50)
        self.scan_steps = 0

    def _step_approach_far(self, bgr, tape: TapeStatus, ultra_cm: Optional[float]) -> None:
        dets = self.detector.detect(bgr)
        tgt = select_closest_trash(dets, self.locked_pos)
        self._maybe_save_debug(bgr, dets, tgt, tape, None, ultra_cm)

        if tgt is None:
            self.lost_frames += 1
            if self.lost_frames >= 5:
                print("  [APPROACH_FAR] Lost target -> back to SEARCH")
                self._enter_search()
            return

        self.lost_frames = 0
        self.locked_pos = (tgt.cx_norm, tgt.y2_norm)
        err_x = tgt.cx_norm - 0.5
        print(f"  [APPROACH_FAR] cx={tgt.cx_norm:.2f} (err={err_x:+.2f}) y2={tgt.y2_norm:.2f}")

        # 1. Center horizontally first
        if abs(err_x) > self.center_deadzone:
            dur = min(0.28, max(0.10, abs(err_x) * 0.55))
            self._pulse_turn(turn_right=(err_x > 0), duration=dur, speed=self.creep_speed)
            return

        # 2. If close enough to transition to Grab POV (head=30), switch stage!
        if tgt.y2_norm >= self.far_to_near_y2:
            print(f"  [APPROACH_FAR] Reached switch y2={tgt.y2_norm:.2f} -> tilting head down to {self.head_grab:.0f} deg")
            self._set_head(self.head_grab)
            self.locked_pos = None
            self.lost_frames = 0
            self.near_reversals = 0
            self.near_last_dir = None
            self.near_last_y1 = None
            self.near_last_y2 = None
            self.near_last_err_x = 0.0
            self.near_recovery_backed_up = False
            self.state = State.APPROACH_NEAR
            print("[FSM] -> APPROACH_NEAR")
            return

        # 3. Advance toward target (respecting green tape so we don't leave the box chasing outside clutter)
        if tape.detected and tgt.y2_norm < 0.72:
            print("  [APPROACH_FAR] Target appears outside green tape border -> aborting back to SEARCH")
            self._pulse_drive(forward=False, duration=0.40)
            self._pulse_turn(turn_right=(tape.cx_norm < 0.5), duration=0.70)
            self._enter_search()
            return

        step_dur = 0.32 if tgt.y2_norm < 0.62 else 0.20
        self._pulse_drive(forward=True, duration=step_dur, speed=self.creep_speed)

    def _step_approach_near(self, bgr, tape: TapeStatus, ultra_cm: Optional[float]) -> None:
        # 3-frame median while stationary eliminates single-frame YOLO bbox jitter
        frames = [bgr, self.cam.read_bgr(), self.cam.read_bgr()]
        samples = []
        last_dets = []
        last_tgt = None
        track_pos = self.locked_pos
        for f in frames:
            dets = self.detector.detect(f)
            tgt = select_closest_trash(dets, track_pos, closer_override_delta=0.30)
            if tgt is not None:
                samples.append(tgt)
                track_pos = (tgt.cx_norm, tgt.y2_norm)
                last_dets = dets
                last_tgt = tgt

        self._maybe_save_debug(frames[-1], last_dets, last_tgt, tape, None, ultra_cm, force=True)

        if not samples:
            self.lost_frames += 1
            # Commit to grasp if lost in bottom blind spot
            was_close = (
                (self.near_last_y1 is not None and self.near_last_y1 >= 0.50)
                or (self.near_last_y2 is not None and self.near_last_y2 >= 0.90)
            )
            if self.lost_frames >= 2 and was_close and abs(self.near_last_err_x) <= 0.22:
                print(
                    f"  [APPROACH_NEAR] Target entered bottom blind spot (last y1={self.near_last_y1}, "
                    f"y2={self.near_last_y2}, err_x={self.near_last_err_x:+.3f}) -> extra creep {self.grab_extra_creep:.3f}s & COMMITTING TO GRASP!"
                )
                if self.grab_extra_creep > 0:
                    self._pulse_drive(forward=True, duration=self.grab_extra_creep, speed=self.fine_speed)
                self._stop()
                self.state = State.GRASP
                print("[FSM] -> GRASP")
                return
            # If lost right after tilting down, back up once keeping head down to pull ball back into view
            if self.lost_frames == 2 and not self.near_recovery_backed_up:
                self.near_recovery_backed_up = True
                print("  [APPROACH_NEAR] Target missing -> backing up 0.22s to re-acquire (keeping head down)")
                self._pulse_drive(forward=False, duration=0.22, speed=self.fine_speed)
                return
            if self.lost_frames >= 5:
                print("  [APPROACH_NEAR] Lost close target -> tilting up & back to SEARCH")
                self._enter_search()
            return

        self.lost_frames = 0
        self.near_recovery_backed_up = False
        med_cx = float(statistics.median(s.cx_norm for s in samples))
        med_y1 = float(statistics.median(s.y1_norm for s in samples))
        med_y2 = float(statistics.median(s.y2_norm for s in samples))
        self.locked_pos = (med_cx, med_y2)

        err_x = med_cx - 0.5
        self.near_last_y1 = med_y1
        self.near_last_y2 = med_y2
        self.near_last_err_x = err_x
        err_y1 = med_y1 - self.grab_y1_target  # negative = too far, positive = overshot (too close)
        print(
            f"  [APPROACH_NEAR] cx={med_cx:.3f} (err_x={err_x:+.3f}) "
            f"y1={med_y1:.3f} (tgt={self.grab_y1_target:.3f} +/-{self.grab_y1_tol:.3f}, err_y1={err_y1:+.3f}) "
            f"y2={med_y2:.2f}"
        )

        # 1. Center horizontally first (slightly wider deadzone once right in front of jaws)
        x_tol = 0.075 if abs(err_y1) <= self.grab_y1_tol else 0.055
        if abs(err_x) > x_tol:
            dur = min(0.16, max(0.06, abs(err_x) * 0.34))
            self._pulse_turn(turn_right=(err_x > 0), duration=dur, speed=self.creep_speed)
            return

        # 2. Pure closed-loop y1_norm band check (backs up automatically if overshot!)
        effective_tol = self.grab_y1_tol if self.near_reversals < 3 else (self.grab_y1_tol * 1.75)
        if abs(err_y1) <= effective_tol:
            print(
                f"  [APPROACH_NEAR] LOCKED ON y1={med_y1:.3f} (within +/-{effective_tol:.3f}) -> GRASP!"
            )
            if self.grab_extra_creep > 0:
                self._pulse_drive(forward=True, duration=self.grab_extra_creep, speed=self.fine_speed)
            self._stop()
            self.state = State.GRASP
            print("[FSM] -> GRASP")
            return

        # 3. Closed-loop forward OR backward micro-correction
        move_dir = 1 if err_y1 < 0 else -1  # +1 = creep forward, -1 = back up slightly
        if self.near_last_dir is not None and move_dir != self.near_last_dir:
            self.near_reversals += 1
        self.near_last_dir = move_dir

        # Smaller pulse & softer speed when very close to target band to avoid overshooting
        if abs(err_y1) > 0.14:
            step_dur, step_spd = 0.090, self.creep_speed
        elif abs(err_y1) > 0.07:
            step_dur, step_spd = 0.065, self.creep_speed
        else:
            step_dur, step_spd = 0.045, self.fine_speed

        direction_lbl = "FORWARD" if move_dir > 0 else "BACKWARD (overshot)"
        print(f"  [APPROACH_NEAR] Closed-loop nudge {direction_lbl} {step_dur:.3f}s (reversals={self.near_reversals})")
        self._pulse_drive(forward=(move_dir > 0), duration=step_dur, speed=step_spd)

    def _check_dropped_ball_ahead(self) -> Optional[Detection]:
        """Back up gently after lifting and check if a missed/dropped ball is right in front of the tracks.

        Only matches very close, centered balls (y2 >= verify_y2_min, |err_x| <= verify_max_err_x)
        across at least 2 of 3 frames so distant balls across the arena are ignored.
        """
        if self.verify_backup_sec > 0:
            self._pulse_drive(forward=False, duration=self.verify_backup_sec, speed=self.fine_speed)

        hits: list[Detection] = []
        for _ in range(3):
            bgr = self.cam.read_bgr()
            dets = self.detector.detect(bgr)
            close_centered = [
                d for d in dets
                if d.y2_norm >= self.verify_y2_min and abs(d.cx_norm - 0.5) <= self.verify_max_err_x
            ]
            if close_centered:
                hits.append(max(close_centered, key=lambda d: d.y2_norm))

        if len(hits) >= 2:
            return max(hits, key=lambda d: d.y2_norm)
        return None

    def _step_grasp(self) -> None:
        assert self.drv is not None
        self._stop()
        print("  [GRASP] Executing calibrated grab sequence (4 -> 1 -> 0 -> 3 close)...")
        self.drv.move_named_pose("grab", sequential=True, verbose=True)
        time.sleep(0.30)

        print("  [GRASP] Lifting gently to patrol/carry pose (0 -> 4 -> 1 eased; claw stays CLOSED)...")
        self.drv.move_named_pose("patrol", sequential=True, verbose=True, step_delay=0.045, ease=True)
        time.sleep(0.25)

        # Post-grab verification: gently back up and check if the ball is still on the floor right ahead
        dropped = self._check_dropped_ball_ahead()
        if dropped is not None:
            self.grab_retries += 1
            if self.grab_retries <= self.max_grab_retries:
                print(
                    f"  [GRASP] Missed/dropped ball detected right ahead "
                    f"(cx={dropped.cx_norm:.2f}, y2={dropped.y2_norm:.2f}) -> "
                    f"re-opening claw & RETRYING ({self.grab_retries}/{self.max_grab_retries})!"
                )
                self.drv.open_claw()
                # Give extra runway to re-center cleanly if the ball is still very close
                if dropped.y2_norm >= 0.78:
                    self._pulse_drive(forward=False, duration=0.25, speed=self.creep_speed)
                self.locked_pos = (dropped.cx_norm, dropped.y2_norm)
                self.lost_frames = 0
                self.state = State.APPROACH_FAR
                print("[FSM] -> APPROACH_FAR (grab retry)")
                return
            print(
                f"  [GRASP] Ball still on floor after {self.max_grab_retries} retries -> "
                f"opening claw & moving on to SEARCH"
            )
            self.drv.open_claw()
            self._pulse_drive(forward=False, duration=0.35)
            self._pulse_turn(turn_right=True, duration=0.75)
            self._enter_search()
            return

        print("  [GRASP] Post-grab check clear -> ball secured!")
        self.grab_retries = 0
        self.lost_frames = 0
        self.state = State.RETURN_TO_BASE
        print("[FSM] -> RETURN_TO_BASE (homing on RED drop-off backplate)")

    def _step_return_to_base(self, bgr, tape: TapeStatus, ultra_cm: Optional[float]) -> None:
        red = detect_red_dropoff(bgr, self.cfg)
        self._maybe_save_debug(bgr, [], None, tape, red, ultra_cm)

        if red is None:
            print("  [RETURN] Scanning for RED drop-off backplate...")
            self._pulse_turn(turn_right=True, duration=0.30)
            return

        err_x = red.cx_norm - 0.5
        u_str = f"{ultra_cm:.1f}cm" if ultra_cm is not None else "n/a"
        print(f"  [RETURN] RED cx={red.cx_norm:.2f} (err={err_x:+.2f}) area={red.area_ratio:.2f} ultra={u_str}")

        # 1. Center on the red backplate first
        if abs(err_x) > 0.10:
            dur = min(0.26, max(0.10, abs(err_x) * 0.50))
            self._pulse_turn(turn_right=(err_x > 0), duration=dur, speed=self.creep_speed)
            return

        # 2. Dual stop check: ultrasonic distance OR red backplate fill ratio
        ultra_reached = (ultra_cm is not None) and (ultra_cm <= self.dropoff_ultra_cm)
        visual_reached = red.area_ratio >= self.dropoff_stop_area
        if ultra_reached or visual_reached:
            reason = f"ultra={u_str}" if ultra_reached else f"red_area={red.area_ratio:.2f}"
            print(f"  [RETURN] Reached drop-off box ({reason}) -> final nudge {self.dropoff_final_nudge:.2f}s & RELEASE!")
            if self.dropoff_final_nudge > 0:
                self._pulse_drive(forward=True, duration=self.dropoff_final_nudge, speed=self.creep_speed)
            self._stop()
            self.state = State.RELEASE
            print("[FSM] -> RELEASE")
            return

        # 3. Drive straight toward the red box (ignoring the green line directly in front of the box!)
        step_dur = 0.35 if red.area_ratio < 0.08 else 0.18
        self._pulse_drive(forward=True, duration=step_dur, speed=self.creep_speed)

    def _step_release(self) -> None:
        assert self.drv is not None
        self._stop()
        print("  [RELEASE] Lowering & opening claw over drop-off tray (1 -> 0 -> 3 open)...")
        self.drv.move_named_pose("readydrop", sequential=True, verbose=True)
        time.sleep(0.35)

        print("  [RELEASE] Retracting arm to patrol (0 -> 4 -> 1; claw stays OPEN)...")
        self.drv.move_named_pose("patrol", sequential=True, verbose=True)
        time.sleep(0.25)

        self.collected_count += 1
        print(f"  [RELEASE] Item #{self.collected_count} deposited! Backing out & turning ~180 deg back into arena...")
        self._pulse_drive(forward=False, duration=0.65)
        self._pulse_turn(turn_right=True, duration=0.85)
        self._pulse_turn(turn_right=True, duration=0.85)
        self._enter_search()
