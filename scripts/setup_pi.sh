#!/usr/bin/env bash
set -euo pipefail

# One-shot setup script for Raspberry Pi 4 (Raspberry Pi OS Bookworm 64-bit, Python 3.11)
# Run on the Pi from inside the rasptank repo directory:
#   bash scripts/setup_pi.sh

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${REPO_DIR}/.venv"

echo "=== [1/6] System info ==="
uname -a
python3 --version

echo "=== [2/6] Enabling I2C interface ==="
if command -v raspi-config >/dev/null 2>&1; then
  sudo raspi-config nonint do_i2c 0 || true
else
  echo "raspi-config not found; ensure dtparam=i2c_arm=on is set in /boot/firmware/config.txt"
fi

echo "=== [3/6] Installing system packages (picamera2, gpiozero, i2c-tools, libusb) ==="
# Clean up legacy Google Coral apt repo if present (Google retired coral-edgetpu-stable -> 404)
sudo rm -f /etc/apt/sources.list.d/coral-edgetpu.list /usr/share/keyrings/coral-edgetpu.gpg

sudo apt-get update
sudo apt-get install -y \
  curl \
  ca-certificates \
  libusb-1.0-0 \
  python3-venv \
  python3-pip \
  python3-picamera2 \
  python3-gpiozero \
  python3-lgpio \
  i2c-tools \
  usbutils \
  git

echo "=== [4/6] Installing libedgetpu1-std (Bookworm arm64 .deb from feranick/libedgetpu) ==="
LIBEDGETPU_URL="https://github.com/feranick/libedgetpu/releases/download/16.0TF2.19.1-1/libedgetpu1-std_16.0tf2.19.1-1.bookworm_arm64.deb"
LIBEDGETPU_DEB="/tmp/libedgetpu1-std.bookworm_arm64.deb"
curl -fSL "${LIBEDGETPU_URL}" -o "${LIBEDGETPU_DEB}"
sudo apt-get install -y "${LIBEDGETPU_DEB}"
rm -f "${LIBEDGETPU_DEB}"

echo "=== [5/6] Configuring device permissions & udev rules ==="
sudo usermod -aG plugdev,i2c,gpio,video "${USER}" || true
sudo udevadm control --reload-rules || true
sudo udevadm trigger || true

echo "=== [6/6] Creating Python venv (--system-site-packages) & installing pip packages ==="
if [[ ! -d "${VENV_DIR}" ]]; then
  python3 -m venv --system-site-packages "${VENV_DIR}"
fi

"${VENV_DIR}/bin/pip" install --upgrade pip
"${VENV_DIR}/bin/pip" install -r "${REPO_DIR}/requirements-pi.txt"

echo ""
echo "=== Quick Verification ==="
"${VENV_DIR}/bin/python" - <<'PY'
import sys
checks = [
    ("numpy", "import numpy as np; print('numpy:', np.__version__)"),
    ("cv2 + aruco", "import cv2; assert hasattr(cv2, 'aruco'); print('opencv:', cv2.__version__)"),
    ("picamera2", "import picamera2; print('picamera2: OK')"),
    ("gpiozero", "import gpiozero; print('gpiozero: OK')"),
    ("smbus2", "import smbus2; print('smbus2: OK')"),
    ("adafruit_pca9685", "import adafruit_pca9685, adafruit_motor; print('adafruit pca9685/motor: OK')"),
]
for name, code in checks:
    try:
        exec(code)
    except Exception as e:
        print(f"FAIL {name}: {e}", file=sys.stderr)

try:
    from ai_edge_litert.interpreter import Interpreter, load_delegate
    print("litert: ai_edge_litert OK")
except ImportError:
    from tflite_runtime.interpreter import Interpreter, load_delegate
    print("litert: tflite_runtime OK")
PY

echo ""
echo "USB devices (look for Global Unichip 1a6e:089a or Google 18d1:9302 for Coral):"
lsusb | grep -iE "google|unichip|coral" || echo "  (Coral not detected yet — check USB 3.0 cable/port)"

echo ""
echo "Setup complete!"
echo "IMPORTANT: Log out & SSH back in (or reboot) once so plugdev/i2c/gpio group permissions take effect."
echo "Then activate the venv with:"
echo "  source ${VENV_DIR}/bin/activate"
echo "  python tools/test_hardware.py --i2c --battery --coral --camera"
