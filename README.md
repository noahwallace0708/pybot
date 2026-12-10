# RaspTank V4 + Google Coral Edge TPU Autonomous Collector

Autonomous tracked robot built on **Raspberry Pi 4 (Bookworm 64-bit, Python 3.11)**, **Adeept Robot HAT V3.1 (PCA9685 @ `0x5f`, ADS7830 @ `0x48`)**, and **Google Coral USB Edge TPU** (`libedgetpu1-std` + `ai-edge-litert`).

## Project Layout
* `scripts/setup_pi.sh` — One-shot Pi Bookworm setup (I2C, Coral apt repo, `libedgetpu1-std`, `picamera2`, `gpiozero`, `.venv`)
* `config/robot_config.json` — Hardware pinout, battery cutoff, calibrated arm poses, and vision/FSM thresholds
* `src/hardware.py` — Unified hardware driver (shared `0x5f` PCA9685 for motors & smooth sequential servos, `0x48` battery ADC, IR, ultrasonic, `picamera2`)
* `src/coral_detector.py` — YOLOv8n INT8 Edge TPU detector wrapper (`ai-edge-litert` / `tflite_runtime` + `libedgetpu.so.1`)
* `tools/test_hardware.py` — Safe modular hardware & Coral verifier
* `tools/center_servos.py` — On-demand 90° servo centering
* `tools/tune_arm.py` — Interactive SSH keyboard tuner for recording grab/carry/drop poses
* `tools/capture_data.py` — Fast low-angle Pi Camera dataset capture tool

---

## Phase 1: First-Boot Setup (On Wall 5V/3A USB-C Power)

1. **Flash SD Card** with **Raspberry Pi OS (64-bit, Bookworm)** using Raspberry Pi Imager.
   * Under **Edit Settings**: set hostname (`rasptank`), username/password, your phone hotspot SSID/password (avoid apostrophes in SSID, country `CA`), and **Enable SSH**.
2. **Pre-load onto SD card from Mac** (while `/Volumes/bootfs` is still mounted):
   * Open `/Volumes/bootfs/config.txt` and ensure `dtparam=i2c_arm=on` is uncommented.
   * Copy this `rasptank/` folder onto `/Volumes/bootfs/rasptank` (optional — or `git clone` after SSHing in).
3. **Boot Pi 4 on wall USB-C power** (HAT battery switch **OFF**, batteries unplugged), connect Mac to the same hotspot, and SSH in:
   ```bash
   ssh <user>@rasptank.local
   ```
4. **Run the one-shot setup script:**
   ```bash
   cp -r /boot/firmware/rasptank ~/rasptank   # if pre-loaded on SD card
   cd ~/rasptank
   bash scripts/setup_pi.sh
   ```
   Log out and SSH back in once (so `plugdev/i2c/gpio/video` group memberships take effect), then run bench tests:
   ```bash
   cd ~/rasptank
   source .venv/bin/activate
   python tools/test_hardware.py --i2c --coral --camera --throttled
   ```

## Phase 2: Arm Calibration & Data Capture (With Charged 18650 Cells)

1. Insert charged high-drain 18650s, unplug wall USB-C, flip HAT switch **ON**, and check battery voltage & motors (tracks lifted off table):
   ```bash
   python tools/test_hardware.py --battery --motors --servos --throttled
   ```
2. Tune grab/carry/drop poses on your lightweight trash props:
   ```bash
   python tools/tune_arm.py
   ```
3. Capture ~200–300 low-angle trash frames + ~40–50 empty-floor background frames straight from the Pi Camera:
   ```bash
   python tools/capture_data.py --label trash --burst 0.5 --count 200
   python tools/capture_data.py --label background --burst 0.5 --count 50
   ```
   Then pull the images onto your Mac over the hotspot:
   ```bash
   scp -r <user>@rasptank.local:~/rasptank/data/raw ./data/
   ```
