"""Hardware abstraction layer for Adeept RaspTank V4 (Robot HAT V3.1) on Pi OS Bookworm.

Uses:
  - Single shared PCA9685 @ I2C 0x5f (50 Hz) for both DC track motors and arm/camera servos
  - ADS7830 @ I2C 0x48 (via smbus2) for live 2S Li-ion battery voltage monitoring
  - gpiozero for 3-CH IR line tracker (BCM 17/27/22) and HC-SR04 ultrasonic (BCM 23/24)
  - picamera2 for native Bookworm libcamera capture returning OpenCV BGR frames
"""

from __future__ import annotations

import json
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
        for ch in sorted(self.limits.keys()):
            self.servos[ch] = servo.Servo(
                self.pca.channels[ch],
                min_pulse=self.min_pulse,
                max_pulse=self.max_pulse,
                actuation_range=self.actuation_range,
            )
            self.current_angles[ch] = 90.0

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
        return clamped

    def move_servo_smooth(
        self,
        channel: int,
        target_angle: float,
        step_deg: Optional[int] = None,
        step_delay: Optional[float] = None,
    ) -> float:
        target = self._clamp_angle(channel, target_angle)
        start = self.current_angles.get(channel, 90.0)
        step = max(1, self.step_deg if step_deg is None else step_deg)
        delay = self.step_delay if step_delay is None else step_delay

        if abs(target - start) <= step:
            return self.set_servo_immediate(channel, target)

        direction = 1.0 if target > start else -1.0
        pos = start
        while (direction > 0 and pos < target) or (direction < 0 and pos > target):
            pos += direction * step
            if (direction > 0 and pos > target) or (direction < 0 and pos < target):
                pos = target
            self.servos[channel].angle = pos
            self.current_angles[channel] = pos
            time.sleep(delay)
        return target

    def move_pose(
        self,
        pose: Dict[str, float] | Dict[int, float],
        sequential: bool = True,
        order: Optional[List[int]] = None,
        step_delay: Optional[float] = None,
    ) -> None:
        """Move servos to a pose dict. Sequential=True prevents simultaneous 5V current spikes."""
        normalized = {int(k): float(v) for k, v in pose.items()}
        channels = order if order is not None else sorted(normalized.keys())
        if sequential:
            for ch in channels:
                if ch in normalized and ch in self.servos:
                    self.move_servo_smooth(ch, normalized[ch], step_delay=step_delay)
        else:
            for ch in channels:
                if ch in normalized and ch in self.servos:
                    self.set_servo_immediate(ch, normalized[ch])

    def move_named_pose(self, pose_name: str, sequential: bool = True) -> None:
        poses = self.cfg["servos"]["poses"]
        if pose_name not in poses:
            raise KeyError(f"Unknown pose '{pose_name}'. Available: {list(poses.keys())}")
        self.move_pose(poses[pose_name], sequential=sequential)

    def relax_servos(self, channels: Optional[List[int]] = None) -> None:
        """Disable PWM signal on servos to cut holding current."""
        targets = list(self.servos.keys()) if channels is None else channels
        for ch in targets:
            if ch in self.servos:
                self.servos[ch].angle = None

    def close(self) -> None:
        self.stop_motors()
        self.relax_servos()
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
