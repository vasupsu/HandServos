# HandServos using Jetson Orin Nano

Arm control with a PCA9685 servo board (I2C bus 0) and a USB gamepad.

## Installation

One-time setup on the Jetson (from any directory):

```bash
# 1. Clone JetsonHacks ServoKit (includes jetson-gpio and install scripts)
git clone https://github.com/JetsonHacksNano/ServoKit.git
cd ServoKit

# 2. Optional: use a project virtualenv (recommended)
#    --system-site-packages is needed so the venv can see JetPack's OpenCV
#    (built with GStreamer), which the CSI camera requires.
python3 -m venv --system-site-packages servo_venv_py3_10
source servo_venv_py3_10/bin/activate

# 3. Install servo + gamepad libraries (run from ServoKit repo root)
./installServoKit.sh    # I2C/GPIO permissions + adafruit-circuitpython-servokit

# 4. Allow non-root GPIO access (adjust path if you cloned elsewhere)
sudo cp jetson-gpio/lib/python/Jetson/GPIO/99-gpio.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
```

Log out and back in (or reboot) after step 3 so I2C group permissions apply.

If you use the venv, install packages into it after activating:

```bash
pip install adafruit-circuitpython-servokit adafruit-circuitpython-pca9685 approxeng.input

# Do NOT install pip's opencv-python in this venv: it has no GStreamer support
# and shadows JetPack's OpenCV, so the CSI camera will not open.
pip uninstall -y opencv-python opencv-python-headless   # only if already installed

# With --system-site-packages the venv falls back to the old apt copy of
# Jetson.GPIO, which fails with "Could not determine Jetson model" on the
# Orin Nano. Install a current copy inside the venv:
pip install --upgrade Jetson.GPIO
```

Verify:

```bash
python -c "import Jetson.GPIO as G; print(G.__file__, G.VERSION)"   # path should be inside the venv
python -c "import cv2; print([l for l in cv2.getBuildInformation().splitlines() if 'GStreamer' in l])"   # should say YES
```

If OpenCV fails with a NumPy `_ARRAY_API` error, run `pip install "numpy<2"`.

```

## How to run

```bash
cd ServoKit
source servo_venv_py3_10/bin/activate
cd HandServos/python
python servoPlay_HandServos.py [saved_moves.json]
```

Optional argument: path to a JSON file of saved moves to replay when recording starts (press **B**).
