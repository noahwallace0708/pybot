"""Google Coral Edge TPU YOLOv8 INT8 detector using ai-edge-litert (or tflite_runtime)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _import_litert():
    try:
        from ai_edge_litert.interpreter import Interpreter, load_delegate

        return Interpreter, load_delegate, "ai_edge_litert"
    except ImportError:
        from tflite_runtime.interpreter import Interpreter, load_delegate

        return Interpreter, load_delegate, "tflite_runtime"


@dataclass
class Detection:
    x1: int
    y1: int
    x2: int
    y2: int
    cx_norm: float   # Horizontal center in [0, 1] relative to original frame width
    y1_norm: float   # Top edge in [0, 1] relative to original frame height (stays unsaturated close up!)
    y2_norm: float   # Bottom edge in [0, 1] relative to original frame height (ground-distance proxy)
    conf: float
    class_id: int


class CoralYoloDetector:
    """Runs a compiled YOLOv8n INT8 *_edgetpu.tflite model on the Google Coral USB Accelerator."""

    def __init__(
        self,
        model_path: str | Path,
        conf_threshold: float = 0.45,
        iou_threshold: float = 0.45,
        use_tpu: bool = True,
    ):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.use_tpu = use_tpu

        Interpreter, load_delegate, self.runtime_name = _import_litert()
        delegates = [load_delegate("libedgetpu.so.1")] if use_tpu else None
        self.interpreter = Interpreter(model_path=str(self.model_path), experimental_delegates=delegates)
        self.interpreter.allocate_tensors()

        self.input_details = self.interpreter.get_input_details()[0]
        self.output_details = self.interpreter.get_output_details()[0]

        _, self.in_h, self.in_w, _ = self.input_details["shape"]
        self.in_dtype = self.input_details["dtype"]
        self.in_scale, self.in_zero = self.input_details["quantization"]
        self.out_scale, self.out_zero = self.output_details["quantization"]

    def _letterbox(self, bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = bgr.shape[:2]
        scale = min(self.in_w / w, self.in_h / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_x = (self.in_w - new_w) // 2
        pad_y = (self.in_h - new_h) // 2
        canvas = np.full((self.in_h, self.in_w, 3), 114, dtype=np.uint8)
        canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
        return canvas, scale, pad_x, pad_y

    def _preprocess(self, bgr: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        canvas, scale, pad_x, pad_y = self._letterbox(bgr)
        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        img_f = rgb.astype(np.float32) / 255.0

        if self.in_dtype == np.float32:
            tensor = img_f
        else:
            q_scale = self.in_scale if self.in_scale > 0 else (1.0 / 255.0)
            tensor = np.round(img_f / q_scale + self.in_zero)
            info = np.iinfo(self.in_dtype)
            tensor = np.clip(tensor, info.min, info.max).astype(self.in_dtype)

        return np.expand_dims(tensor, axis=0), scale, pad_x, pad_y

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        orig_h, orig_w = bgr.shape[:2]
        inp, scale, pad_x, pad_y = self._preprocess(bgr)

        self.interpreter.set_tensor(self.input_details["index"], inp)
        self.interpreter.invoke()
        raw_out = self.interpreter.get_tensor(self.output_details["index"])

        # Dequantize if integer output
        if self.output_details["dtype"] != np.float32 and self.out_scale > 0:
            out = (raw_out.astype(np.float32) - self.out_zero) * self.out_scale
        else:
            out = raw_out.astype(np.float32)

        # Ultralytics YOLOv8 output is (1, 4 + num_classes, N) -> transpose to (N, 4 + num_classes)
        out = np.squeeze(out, axis=0)
        if out.shape[0] < out.shape[1]:
            out = out.T

        boxes_xywh = out[:, :4]
        class_scores = out[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confs = class_scores[np.arange(len(class_ids)), class_ids]

        mask = confs >= self.conf_threshold
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        confs = confs[mask]
        class_ids = class_ids[mask]

        # Ultralytics TFLite exports often output normalized [0..1] xywh; handle both [0..1] and pixel coords
        if np.max(boxes_xywh) <= 2.0:
            boxes_xywh[:, 0] *= self.in_w
            boxes_xywh[:, 1] *= self.in_h
            boxes_xywh[:, 2] *= self.in_w
            boxes_xywh[:, 3] *= self.in_h

        # Convert cx, cy, w, h -> x1, y1, w, h in original image coordinates
        nms_boxes = []
        mapped = []
        for (cx, cy, bw, bh), conf, cid in zip(boxes_xywh, confs, class_ids):
            x1 = int(round(((cx - bw / 2.0) - pad_x) / scale))
            y1 = int(round(((cy - bh / 2.0) - pad_y) / scale))
            x2 = int(round(((cx + bw / 2.0) - pad_x) / scale))
            y2 = int(round(((cy + bh / 2.0) - pad_y) / scale))

            x1 = max(0, min(orig_w - 1, x1))
            y1 = max(0, min(orig_h - 1, y1))
            x2 = max(x1 + 1, min(orig_w, x2))
            y2 = max(y1 + 1, min(orig_h, y2))

            nms_boxes.append([x1, y1, x2 - x1, y2 - y1])
            mapped.append((x1, y1, x2, y2, float(conf), int(cid)))

        indices = cv2.dnn.NMSBoxes(
            nms_boxes,
            [m[4] for m in mapped],
            self.conf_threshold,
            self.iou_threshold,
        )
        if len(indices) == 0:
            return []

        results: List[Detection] = []
        for idx in np.array(indices).flatten():
            x1, y1, x2, y2, conf, cid = mapped[idx]
            cx_norm = ((x1 + x2) / 2.0) / orig_w
            y1_norm = y1 / orig_h
            y2_norm = y2 / orig_h
            results.append(Detection(x1, y1, x2, y2, cx_norm, y1_norm, y2_norm, conf, cid))

        results.sort(key=lambda d: d.conf, reverse=True)
        return results
