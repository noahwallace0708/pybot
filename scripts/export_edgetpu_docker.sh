#!/usr/bin/env bash
set -euo pipefail

# Compile M3-trained YOLOv8n best.pt -> Static INT8 quantized Edge TPU binary (*_edgetpu.tflite)
# locally on Apple Silicon Mac using a cached linux/amd64 Docker image (required by edgetpu_compiler).
#
# Usage:
#   bash scripts/export_edgetpu_docker.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WEIGHTS_REL="runs/trash_yolov8n_320/weights/best.pt"
OUT_MODEL="${REPO_DIR}/models/trash_yolov8n_320_edgetpu.tflite"
IMAGE_NAME="rasptank-edgetpu-exporter:latest"

if [[ ! -f "${REPO_DIR}/${WEIGHTS_REL}" ]]; then
  echo "ERROR: Weights not found at ${REPO_DIR}/${WEIGHTS_REL}"
  echo "Run: .venv-mac/bin/python tools/train_local.py first."
  exit 1
fi

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: Docker daemon is not running. Start Docker Desktop first."
  exit 1
fi

echo "=== [1/2] Building/using cached linux/amd64 Edge TPU exporter image ==="
docker build --platform linux/amd64 -t "${IMAGE_NAME}" -f "${REPO_DIR}/scripts/Dockerfile.edgetpu" "${REPO_DIR}/scripts"

echo "=== [2/2] Exporting Static INT8 TFLite + Compiling for Coral Edge TPU ==="
docker run --rm -i --platform linux/amd64 \
  -v "${REPO_DIR}:/workspace" \
  -w /workspace \
  "${IMAGE_NAME}" \
  python3 - <<'PY'
import yaml
from pathlib import Path
from ultralytics import YOLO

src_yaml = Path("/workspace/data/dataset/data.yaml")
d = yaml.safe_load(src_yaml.read_text())
d["path"] = "/workspace/data/dataset"
tmp_yaml = Path("/tmp/data_container.yaml")
tmp_yaml.write_text(yaml.safe_dump(d, sort_keys=False))

model = YOLO("/workspace/runs/trash_yolov8n_320/weights/best.pt")
out = model.export(format="edgetpu", imgsz=320, int8=True, data=str(tmp_yaml))
print("Exported:", out)
PY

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
