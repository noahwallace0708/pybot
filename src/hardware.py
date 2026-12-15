"""Hardware abstraction layer for Adeept RaspTank V4 (Robot HAT V3.1) on Pi OS Bookworm.

Uses:
  - Single shared PCA9685 @ I2C 0x5f (50 Hz) for both DC track motors and arm/camera servos
  - ADS7830 @ I2C 0x48 (via smbus2) for live 2S Li-ion battery voltage monitoring
  - gpiozero for 3-CH IR line tracker (BCM 17/27/22) and HC-SR04 ultrasonic (BCM 23/24)
  - picamera2 for native Bookworm libcamera capture returning OpenCV BGR frames
"""

from __future__ import annotations

import json
import math
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "robot_config.json"

# Adeept Robot HAT V3.1 PCA9685 motor channel wiring (from move.py)
MOTOR_CHANNELS = {
    1: (15, 14),
    2: (12, 13),
    3: (11, 10),
    4: (8, 9),
}


def load_config(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_config(cfg: dict, path: Path | str = DEFAULT_CONFIG_PATH) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")


def _parse_hex_addr(val: int | str) -> int:
    return int(val, 16) if isinstance(val, str) else int(val)


class BatteryMonitor:
    """Reads 2S Li-ion pack voltage from the HAT's onboard ADS7830 ADC (I2C 0x48)."""

    def __init__(self, cfg: dict):
        import smbus2

        self.bus = smbus2.SMBus(1)
        self.address = _parse_hex_addr(cfg["i2c"]["ads7830_address"])
        bat = cfg["battery"]
        self.channel = int(bat["adc_channel"])
        self.vref = float(bat["adc_vref"])
        r_top = float(bat["r_top_ohms"])
        r_bot = float(bat["r_bottom_ohms"])
        self.div_ratio = r_bot / (r_top + r_bot)
        self.warn_voltage = float(bat["warn_voltage"])
        self.cutoff_voltage = float(bat["cutoff_voltage"])
        self._cmd_base = 0x84

    def read_raw(self, chn: Optional[int] = None) -> int:
        c = self.channel if chn is None else chn
        cmd = self._cmd_base | (((c << 2 | c >> 1) & 0x07) << 4)
        return self.bus.read_byte_data(self.address, cmd)

    def read_voltage(self, samples: int = 5) -> float:
        vals = []
        for _ in range(max(1, samples)):
            raw = self.read_raw()
            adc_v = (raw / 255.0) * self.vref
            vals.append(adc_v / self.div_ratio)
            if samples > 1:
                time.sleep(0.005)
        return float(statistics.median(vals))

    def is_low(self, voltage: Optional[float] = None) -> bool:
        v = self.read_voltage() if voltage is None else voltage
        return v < self.warn_voltage

    def is_critical(self, voltage: Optional[float] = None) -> bool:
        v = self.read_voltage() if voltage is None else voltage
        return v < self.cutoff_voltage

    def close(self) -> None:
        self.bus.close()


class DriveAndArm:
    """Unified PCA9685 controller (0x5f @ 50 Hz) for track motors and 4-DOF arm + camera servos."""

    def __init__(self, cfg: dict):
        import busio
        from board import SCL, SDA
        from adafruit_motor import motor, servo
        from adafruit_pca9685 import PCA9685

        self.cfg = cfg
        self.i2c = busio.I2C(SCL, SDA)
        pca_addr = _parse_hex_addr(cfg["i2c"]["pca9685_address"])
        self.pca = PCA9685(self.i2c, address=pca_addr)
        self.pca.frequency = int(cfg["i2c"]["pca9685_freq_hz"])

        # Initialize active left/right DC track motors
        mcfg = cfg["motors"]
        left_ch = int(mcfg["left_channel"])
        right_ch = int(mcfg["right_channel"])
        self.left_dir = int(mcfg["left_direction"])
        self.right_dir = int(mcfg["right_direction"])

        l_in1, l_in2 = MOTOR_CHANNELS[left_ch]
        r_in1, r_in2 = MOTOR_CHANNELS[right_ch]
        self.left_motor = motor.DCMotor(self.pca.channels[l_in1], self.pca.channels[l_in2])
        self.left_motor.decay_mode = motor.SLOW_DECAY
        self.right_motor = motor.DCMotor(self.pca.channels[r_in1], self.pca.channels[r_in2])
        self.right_motor.decay_mode = motor.SLOW_DECAY
        self.stop_motors()

        # Initialize servos (channels 0..4 by default)
        scfg = cfg["servos"]
        self.min_pulse = int(scfg["min_pulse_us"])
        self.max_pulse = int(scfg["max_pulse_us"])
        self.actuation_range = int(scfg["actuation_range_deg"])
        self.step_delay = float(scfg["step_delay_sec"])
        self.step_deg = int(scfg["step_deg"])
        self.limits: Dict[int, Tuple[int, int]] = {
            int(k): (int(v[0]), int(v[1])) for k, v in scfg["limits"].items()
        }

        self.servos: Dict[int, servo.Servo] = {}
        self.current_angles: Dict[int, float] = {}
        self.energized: set[int] = set()
        self.known_positions: set[int] = set()
        self.locked_servos: Dict[int, float] = {
            int(k): float(v) for k, v in scfg.get("locked_servos", {}).items()
        }
        self.claw_channel: int = int(scfg.get("claw_channel", 3))
        self.claw_open_angle: float = float(scfg.get("claw_open_angle", 90))
        self.claw_closed_angle: float = float(scfg.get("claw_closed_angle", 115))
        self.pose_orders: Dict[str, List[int]] = {
            k: [int(ch) for ch in v] for k, v in scfg.get("pose_orders", {}).items()
        }
        self.open_claw_before_poses: set[str] = set(scfg.get("open_claw_before_poses", []))

        for ch in sorted(self.limits.keys()):
            self.servos[ch] = servo.Servo(
                self.pca.channels[ch],
                min_pulse=self.min_pulse,
                max_pulse=self.max_pulse,
                actuation_range=self.actuation_range,
            )
            self.current_angles[ch] = self.locked_servos.get(ch, 90.0)

    # --- Track Motors ---

    @staticmethod
    def _clamp(val: float, lo: float, hi: float) -> float:
        return max(lo, min(hi, val))

    def set_tracks(self, left: float, right: float) -> None:
        """Set left/right track throttles in [-1.0, 1.0]."""
        l_val = self._clamp(left, -1.0, 1.0) * self.left_dir
        r_val = self._clamp(right, -1.0, 1.0) * self.right_dir
        self.left_motor.throttle = l_val
        self.right_motor.throttle = r_val

    def drive_forward(self, speed: Optional[float] = None) -> None:
        s = float(self.cfg["motors"]["default_speed"]) if speed is None else speed
        self.set_tracks(s, s)

    def drive_backward(self, speed: Optional[float] = None) -> None:
        s = float(self.cfg["motors"]["default_speed"]) if speed is None else speed
        self.set_tracks(-s, -s)

    def turn_left(self, speed: Optional[float] = None) -> None:
        s = float(self.cfg["motors"]["turn_speed"]) if speed is None else speed
        self.set_tracks(-s, s)

    def turn_right(self, speed: Optional[float] = None) -> None:
        s = float(self.cfg["motors"]["turn_speed"]) if speed is None else speed
        self.set_tracks(s, -s)

    def stop_motors(self) -> None:
        self.left_motor.throttle = 0.0
        self.right_motor.throttle = 0.0

    # --- Servos (with smooth sequential stepping to avoid 5V rail brownouts) ---

    def _clamp_angle(self, channel: int, angle: float) -> float:
        lo, hi = self.limits.get(channel, (0, 180))
        return self._clamp(float(angle), lo, hi)

    def set_servo_immediate(self, channel: int, angle: float) -> float:
        clamped = self._clamp_angle(channel, angle)
        self.servos[channel].angle = clamped
        self.current_angles[channel] = clamped
        self.energized.add(channel)
        self.known_positions.add(channel)
        return clamped

    def move_servo_smooth(
        self,
        channel: int,
        target_angle: float,
        step_deg: Optional[int] = None,
        step_delay: Optional[float] = None,
        ease: bool = False,
    ) -> float:
        target = self._clamp_angle(channel, target_angle)
        if channel not in self.energized:
            if channel not in self.known_positions:
                # Cold start (physical angle unknown): energize directly and wait so
                # slew/inrush finishes before another servo is energized.
                res = self.set_servo_immediate(channel, target)
                time.sleep(0.45)
                return res
            # Previously positioned and relaxed (e.g., claw power-save): re-energize
            # at last known angle first, then ramp smoothly to target without snapping.
            self.set_servo_immediate(channel, self.current_angles[channel])
            time.sleep(0.05)

        start = self.current_angles.get(channel, 90.0)
        step = max(1, self.step_deg if step_deg is None else step_deg)
        delay = self.step_delay if step_delay is None else step_delay

        if abs(target - start) <= step:
            return self.set_servo_immediate(channel, target)

        direction = 1.0 if target > start else -1.0
        total_steps = max(1, math.ceil(abs(target - start) / step))
        pos = start
        idx = 0
        while (direction > 0 and pos < target) or (direction < 0 and pos > target):
            pos += direction * step
            if (direction > 0 and pos > target) or (direction < 0 and pos < target):
                pos = target
            self.servos[channel].angle = pos
            self.current_angles[channel] = pos
            if ease:
                t = (idx + 0.5) / total_steps
                speed_factor = 0.35 + 0.65 * math.sin(math.pi * t)
                time.sleep(delay / speed_factor)
            else:
                time.sleep(delay)
            idx += 1
        self.energized.add(channel)
        return target

    def ensure_locked_servos(self) -> None:
        """Hold any fixed-angle joints (e.g. ch 2 wrist @ 120 deg) at their locked angle."""
        for ch, angle in sorted(self.locked_servos.items()):
            if ch in self.servos:
                if ch not in self.energized or abs(self.current_angles[ch] - angle) > 0.5:
                    self.move_servo_smooth(ch, angle)

    def open_claw(self) -> None:
        self.move_servo_smooth(self.claw_channel, self.claw_open_angle)

    def close_claw(self) -> None:
        self.move_servo_smooth(self.claw_channel, self.claw_closed_angle)

    def init_arm_patrol(self, open_claw: bool = True) -> None:
        """Safe startup sequence: lock wrist (ch 2), optionally open claw (ch 3), then enter patrol."""
        self.ensure_locked_servos()
        if open_claw:
            self.open_claw()
            time.sleep(0.15)
        self.move_named_pose("patrol", sequential=True)

    def move_pose(
        self,
        pose: Dict[str, float] | Dict[int, float],
        sequential: bool = True,
        order: Optional[List[int]] = None,
        step_delay: Optional[float] = None,
        inter_servo_delay: float = 0.15,
        ease: bool = False,
    ) -> None:
        """Move servos to a pose dict in strict order. Only moves channels present in `pose`."""
        normalized = {int(k): float(v) for k, v in pose.items()}
        channels = order if order is not None else sorted(normalized.keys())
        if sequential:
            for ch in channels:
                if ch in normalized and ch in self.servos:
                    self.move_servo_smooth(ch, normalized[ch], step_delay=step_delay, ease=ease)
                    if inter_servo_delay > 0:
                        time.sleep(inter_servo_delay)
        else:
            for ch in channels:
                if ch in normalized and ch in self.servos:
                    self.set_servo_immediate(ch, normalized[ch])

    def move_named_pose(
        self,
        pose_name: str,
        sequential: bool = True,
        verbose: bool = False,
        step_delay: Optional[float] = None,
        ease: bool = False,
    ) -> None:
        """Execute a named pose honoring locked_servos, pre-open claw safety, and strict pose_orders."""
        poses = self.cfg["servos"]["poses"]
        if pose_name not in poses:
            raise KeyError(f"Unknown pose '{pose_name}'. Available: {list(poses.keys())}")

        self.ensure_locked_servos()

        if pose_name in self.open_claw_before_poses:
            if (
                self.claw_channel not in self.energized
                or abs(self.current_angles[self.claw_channel] - self.claw_open_angle) > 1.0
            ):
                if verbose:
                    print(f"  [safety] Opening claw ch{self.claw_channel} -> {self.claw_open_angle:.0f} deg before '{pose_name}'")
                self.open_claw()
                time.sleep(0.15)

        pose = poses[pose_name]
        order = self.pose_orders.get(pose_name)
        if verbose:
            seq_chs = order if order is not None else sorted(int(k) for k in pose.keys())
            seq_str = " -> ".join(f"ch{c}:{pose[str(c)]}" for c in seq_chs if str(c) in pose)
            print(f"  [{pose_name}] {seq_str}")
        self.move_pose(pose, sequential=sequential, order=order, step_delay=step_delay, ease=ease)

    def relax_servos(self, channels: Optional[List[int]] = None, keep_known: bool = False) -> None:
        """Disable PWM signal on servos to cut holding current.

        Pass keep_known=True when temporarily relaxing a servo mid-mission (e.g., empty claw
        during SEARCH) so the next move_servo_smooth() re-energizes at its last angle and
        ramps smoothly instead of snapping.
        """
        targets = list(self.servos.keys()) if channels is None else channels
        for ch in targets:
            if ch in self.servos:
                self.servos[ch].angle = None
                self.energized.discard(ch)
                if not keep_known:
                    self.known_positions.discard(ch)

    def close(self) -> None:
        try:
            self.stop_motors()
        finally:
            try:
                self.relax_servos()
            finally:
                self.pca.deinit()


class LineTracker:
    """3-CH IR line tracking sensor via gpiozero (BCM 17, 27, 22)."""

    def __init__(self, cfg: dict):
        from gpiozero import InputDevice

        g = cfg["gpio"]
        self.left = InputDevice(pin=int(g["line_left"]))
        self.middle = InputDevice(pin=int(g["line_middle"]))
        self.right = InputDevice(pin=int(g["line_right"]))

    def read(self) -> Tuple[int, int, int]:
        return (int(self.left.value), int(self.middle.value), int(self.right.value))

    def close(self) -> None:
        self.left.close()
        self.middle.close()
        self.right.close()


class Ultrasonic:
    """HC-SR04 ultrasonic distance sensor via gpiozero (BCM 23/24)."""

    def __init__(self, cfg: dict):
        from gpiozero import DistanceSensor

        g = cfg["gpio"]
        self.sensor = DistanceSensor(
            echo=int(g["ultrasonic_echo"]),
            trigger=int(g["ultrasonic_trigger"]),
            max_distance=2.0,
        )

    def read_cm(self) -> float:
        return float(self.sensor.distance * 100.0)

    def close(self) -> None:
        self.sensor.close()


class PiCamera:
    """Bookworm picamera2 wrapper returning OpenCV-ready BGR numpy arrays."""

    def __init__(self, cfg: dict):
        import cv2
        import libcamera
        from picamera2 import Picamera2

        self._cv2 = cv2
        ccfg = cfg["camera"]
        self.width = int(ccfg["width"])
        self.height = int(ccfg["height"])

        self.picam2 = Picamera2()
        transform = libcamera.Transform(
            hflip=1 if ccfg.get("hflip", False) else 0,
            vflip=1 if ccfg.get("vflip", False) else 0,
        )
        config = self.picam2.create_preview_configuration(
            main={"size": (self.width, self.height), "format": "RGB888"},
            transform=transform,
        )
        self.picam2.configure(config)
        self.picam2.start()
        time.sleep(0.3)

    def read_bgr(self):
        # Picamera2 RGB888 in numpy on Pi is BGR-ordered in memory when captured as array,
        # OR RGB depending on version; convert explicitly via picamera2 capture_array("main").
        # In picamera2 >=0.3, format="RGB888" actually yields BGR byte order for OpenCV directly.
        return self.picam2.capture_array("main")

    def close(self) -> None:
        self.picam2.stop()
        self.picam2.close()
