"""CPU vision helpers (<2 ms/frame) for arena boundary, drop-off homing, and closest-trash locking.

Handles:
  - Green painter's tape boundary detection in the bottom floor ROI
  - Bright red drop-off backplate detection (dual-band HSV red)
  - Closest-first trash target selection (y2_norm + centering tie-break + target lock hysteresis)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from src.coral_detector import Detection


@dataclass
class TapeStatus:
    detected: bool
    area_ratio: float
    cx_norm: float  # Horizontal centroid of tape in [0, 1] (<0.5 tape on left, >0.5 tape on right)


@dataclass
class RedBox:
    x1: int
    y1: int
    x2: int
    y2: int
    cx_norm: float
    area_ratio: float


def detect_green_tape_boundary(bgr: np.ndarray, cfg: dict) -> TapeStatus:
    """Detect green painter's tape inside the bottom ROI of the camera frame."""
    vcfg = cfg["vision"]
    h, w = bgr.shape[:2]
    y_start = int(round(h * float(vcfg.get("tape_roi_y_start_norm", 0.78))))
    roi = bgr[y_start:, :]
    if roi.size == 0:
        return TapeStatus(False, 0.0, 0.5)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array(vcfg["tape_hsv_lower"], dtype=np.uint8)
    upper = np.array(vcfg["tape_hsv_upper"], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

    px_count = int(np.count_nonzero(mask))
    area_ratio = px_count / float(mask.shape[0] * mask.shape[1])
    thresh = float(vcfg.get("tape_area_ratio_threshold", 0.04))

    if area_ratio < thresh:
        return TapeStatus(False, area_ratio, 0.5)

    xs = np.where(mask > 0)[1]
    cx_norm = float(np.mean(xs)) / float(w) if len(xs) > 0 else 0.5
    return TapeStatus(True, area_ratio, cx_norm)


def detect_red_dropoff(bgr: np.ndarray, cfg: dict) -> Optional[RedBox]:
    """Detect the bright red vertical drop-off backplate via dual-band HSV thresholding."""
    vcfg = cfg["vision"]
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    m1 = cv2.inRange(
        hsv,
        np.array(vcfg["dropoff_red_hsv_lower1"], dtype=np.uint8),
        np.array(vcfg["dropoff_red_hsv_upper1"], dtype=np.uint8),
    )
    m2 = cv2.inRange(
        hsv,
        np.array(vcfg["dropoff_red_hsv_lower2"], dtype=np.uint8),
        np.array(vcfg["dropoff_red_hsv_upper2"], dtype=np.uint8),
    )
    mask = cv2.bitwise_or(m1, m2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    best = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(best))
    area_ratio = area / float(h * w)
    min_ratio = float(vcfg.get("dropoff_min_area_ratio", 0.015))
    if area_ratio < min_ratio:
        return None

    x, y, bw, bh = cv2.boundingRect(best)
    cx_norm = (x + bw / 2.0) / float(w)
    return RedBox(x, y, x + bw, y + bh, cx_norm, area_ratio)


def select_closest_trash(
    detections: List[Detection],
    locked_pos: Optional[Tuple[float, float]] = None,
    closer_override_delta: float = 0.20,
    max_lock_dist_sq: float = 0.28,
) -> Optional[Detection]:
    """Pick the closest trash object (largest y2_norm) with strong target-lock hysteresis.

    Prevents the robot from rolling over a much closer piece of trash while chasing a farther one,
    while staying firmly locked onto the current target across turns and bbox jitter.
    """
    if not detections:
        return None

    def _score(d: Detection) -> float:
        return d.y2_norm - 0.15 * abs(d.cx_norm - 0.5)

    closest = max(detections, key=_score)
    if locked_pos is None:
        return closest

    prev_cx, prev_y2 = locked_pos
    nearest = min(
        detections,
        key=lambda d: ((d.cx_norm - prev_cx) ** 2 + (d.y2_norm - prev_y2) ** 2),
    )

    # Only override lock if another object is dramatically closer in the robot's path
    if closest is not nearest and (closest.y2_norm - nearest.y2_norm) > closer_override_delta:
        return closest

    # Keep lock across turn pulses (radius ~0.53 of frame width)
    dist_sq = (nearest.cx_norm - prev_cx) ** 2 + (nearest.y2_norm - prev_y2) ** 2
    if dist_sq <= max_lock_dist_sq:
        return nearest
    return closest


def annotate_debug_frame(
    bgr: np.ndarray,
    state: str,
    detections: List[Detection],
    target: Optional[Detection],
    tape: TapeStatus,
    red_box: Optional[RedBox],
    ultra_cm: Optional[float],
    battery_v: Optional[float],
    cfg: dict,
) -> np.ndarray:
    """Render an annotated diagnostic frame for quick post-run tuning."""
    vis = bgr.copy()
    h, w = vis.shape[:2]
    vcfg = cfg["vision"]

    # Draw tape ROI line and Grab Zone y1 target band
    y_tape = int(round(h * float(vcfg.get("tape_roi_y_start_norm", 0.78))))
    y_grab_t = float(vcfg.get("grab_y1_target_norm", 0.68))
    y_grab_tol = float(vcfg.get("grab_y1_tolerance", 0.04))
    cv2.line(vis, (0, y_tape), (w, y_tape), (0, 220, 0), 1)
    cv2.line(vis, (0, int(round(h * (y_grab_t - y_grab_tol)))), (w, int(round(h * (y_grab_t - y_grab_tol)))), (0, 200, 255), 1)
    cv2.line(vis, (0, int(round(h * y_grab_t))), (w, int(round(h * y_grab_t))), (0, 255, 255), 2)
    cv2.line(vis, (0, int(round(h * (y_grab_t + y_grab_tol)))), (w, int(round(h * (y_grab_t + y_grab_tol)))), (0, 200, 255), 1)

    # Center deadzone guides
    dz = int(round(w * float(vcfg.get("center_deadzone_norm", 0.08))))
    cv2.line(vis, (w // 2 - dz, 0), (w // 2 - dz, h), (180, 180, 180), 1)
    cv2.line(vis, (w // 2 + dz, 0), (w // 2 + dz, h), (180, 180, 180), 1)

    for d in detections:
        is_tgt = target is not None and d is target
        color = (0, 255, 255) if is_tgt else (255, 160, 0)
        thick = 3 if is_tgt else 1
        cv2.rectangle(vis, (d.x1, d.y1), (d.x2, d.y2), color, thick)
        cv2.putText(
            vis,
            f"{d.conf:.2f} y1={d.y1_norm:.2f} y2={d.y2_norm:.2f}",
            (d.x1, max(18, d.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    if red_box is not None:
        cv2.rectangle(vis, (red_box.x1, red_box.y1), (red_box.x2, red_box.y2), (0, 0, 255), 2)
        cv2.putText(
            vis,
            f"RED area={red_box.area_ratio:.2f} cx={red_box.cx_norm:.2f}",
            (red_box.x1, max(18, red_box.y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
            cv2.LINE_AA,
        )

    u_str = f"{ultra_cm:.1f}cm" if ultra_cm is not None else "n/a"
    b_str = f"{battery_v:.2f}V" if battery_v is not None else "n/a"
    t_str = f"TAPE({tape.area_ratio:.2f})" if tape.detected else "ok"
    banner = f"{state} | bat={b_str} | ultra={u_str} | {t_str}"
    cv2.rectangle(vis, (0, 0), (w, 24), (0, 0, 0), -1)
    cv2.putText(vis, banner, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return vis
