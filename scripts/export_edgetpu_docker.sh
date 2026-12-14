#!/usr/bin/env bash
set -euo pipefail

# Compile M3-trained YOLOv8n best.pt -> Static INT8 quantized Edge TPU binary (*_edgetpu.tflite)
# locally on Apple Silicon Mac using an x86_64 Linux Docker container (required by edgetpu_compiler).
#
# Ultralytics >=8.4 automatically fetches the official edgetpu-compiler 16.0 x86_64 bundle from
# github.com/ultralytics/assets when running inside linux/amd64!
#
# Usage:
#   bash scripts/export_edgetpu_docker.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_REL="runs/trash_yolov8n_320/weights/best.pt"
OUT_MODEL="${REPO_DIR}/models/trash_yolov8n_320_edgetpu.tflite"

if [[ ! -f "${REPO_DIR}/${WEIGHTS_REL}" ]]; then
  echo "ERROR: Weights not found at ${REPO_DIR}/${WEIGHTS_REL}"
  echo "Run: .venv-mac/bin/python tools/train_local.py first."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not running. Start Docker Desktop first (or use Google Colab)."
  exit 1
fi

echo "=== Exporting Static INT8 TFLite + Compiling for Coral Edge TPU in linux/amd64 Docker ==="
docker run --rm --platform linux/amd64 \
  -v "${REPO_DIR}:/workspace" \
  -w /workspace \
  python:3.11-slim-bookworm \
  bash -lc '
    set -euo pipefail
    apt-get update
    apt-get install -y --no-install-recommends curl ca-certificates libgl1 libglib2.0-0
    pip install --no-cache-dir \
      "ultralytics>=8.4.0" \
      "tensorflow>=2.16,<2.20" \
      "onnx>=1.16" \
      "onnx2tf>=1.22" \
      "sng4onnx" \
      "onnx_graphsurgeon" \
      "ai-edge-litert" \
      "tf_keras" \
      "protobuf<5" \
      "numpy<2.0"

    python3 - <<PY
import yaml
from pathlib import Path
p = Path("/workspace/data/dataset/data.yaml")
d = yaml.safe_load(p.read_text())
d["path"] = "/workspace/data/dataset"
Path("/tmp/data_container.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
PY

    python3 - <<PY
from ultralytics import YOLO
model = YOLO("/workspace/runs/trash_yolov8n_320/weights/best.pt")
out = model.export(format="edgetpu", imgsz=320, int8=True, data="/tmp/data_container.yaml")
print("Exported:", out)
PY
  '

FOUND="$(find "${REPO_DIR}/runs/trash_yolov8n_320/weights" -name "*_edgetpu.tflite" | head -n 1 || true)"
if [[ -n "${FOUND}" ]]; then
  cp "${FOUND}" "${OUT_MODEL}"
  echo ""
  echo "SUCCESS! Compiled Edge TPU model saved to:"
  ls -lh "${OUT_MODEL}"
  echo ""
  echo "Send to Pi and benchmark on Coral:"
  echo "  scp ${OUT_MODEL} noah@pybot.local:~/pybot/models/"
else
  echo "ERROR: Could not find *_edgetpu.tflite output."
  exit 1
fi
