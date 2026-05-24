# HandServos using Jetson Orin Nano

Arm control with a PCA9685 servo board (I2C bus 0) and a USB gamepad.

## Installation

One-time setup on the Jetson (from any directory):

```bash
# 1. Clone JetsonHacks ServoKit (includes jetson-gpio and install scripts)
git clone https://github.com/JetsonHacksNano/ServoKit.git
cd ServoKit

# 2. Optional: use a project virtualenv (recommended)
python3 -m venv servo_venv_py3_10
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
```

## How to run

```bash
cd ServoKit
source servo_venv_py3_10/bin/activate
cd HandServos/python
python servoPlay_HandServos.py [saved_moves.json]
```

Optional argument: path to a JSON file of saved moves to replay when recording starts (press **B**).
