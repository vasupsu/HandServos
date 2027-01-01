# HandServos using Jetson Orin Nano

Arm control with a PCA9685 servo board (I2C bus 0) and a USB gamepad.

<img src="docs/arm_setup.jpg" alt="Arm setup: 6-DOF MG996R arm with a CSI camera on the wrist" width="320">

*The setup: ROT3U 6-DOF aluminium arm with MG996R servos, driven by a PCA9685 from a Jetson Orin Nano, with a CSI camera on the wrist, a USB camera on a boom arm overhead, and a paper-covered box as the work surface.*

## Demo Videos

1. [Demo 1: arm record-replay](https://www.youtube.com/watch?v=uXD4dYM0NsQ)
2. [Demo 2: record 50 demos for training](https://youtu.be/8JnbURMx71M)
3. [Demo 3: Test ACT policy training](https://youtu.be/D247OS7jiV0)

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

## Refactored teleop (fixed joystick mapping)

`run_teleop.py` replaces joint selection with a fixed mapping: every stick/button
drives one joint, all joints can move at once, and stick deflection sets speed.

```bash
cd HandServos/python
python -m handservos.teleop.run_teleop --test-pad     # check what your gamepad reports (axis/button names)
python -m handservos.teleop.run_teleop --sim          # real gamepad, fake servos: check the mapping safely
python -m handservos.teleop.run_teleop                # real arm
python -m handservos.teleop.run_teleop --cameras csi usb   # also save frames from both cameras while recording
python -m handservos.hardware.camera_test               # grab a frame from each camera
python tests/test_core.py           # hardware-free tests
```

`--pca9685-address HEX` sets the I2C address of the PCA9685 servo board. It is in hex
(`0x43` and `43` both mean hex 43) and defaults to `0x43`, the address used throughout
this repo, so you only need it if your board is set to a different address. It is
ignored with `--sim` and `--test-pad`. To find your board's address, run
`sudo i2cdetect -y -r 0` (I2C bus 0) or look at the "I2C devices found" line printed at
startup. If the address is not on the bus, the script stops with
`PCA9685 address 0x.. not found; I2C devices found: [...]`.

```bash
python -m handservos.teleop.run_teleop --pca9685-address 0x41   # board at a different address
```

| Input | Action |
|---|---|
| Left stick left/right, up/down | shoulder turn, shoulder lift |
| Right stick up/down | elbow lift |
| D-pad up / down | wrist lift up / down |
| D-pad left / right | wrist turn left / right |
| LT / RT | claw open / close |
| Y (square) | wake |
| B (circle) | start / stop recording |
| A (cross) | save waypoint |
| Menu (start) | replay last recording (or `--replay FILE`) |
| X (triangle), twice | sleep and quit |

The mapping lives in `CONTROLS` in `teleop.py`; use sign `-1` to reverse a joint.
Limits and speeds are in `arm.py`. The arm is assumed to start at the rest pose
(the end of the original sleep sequence), so wake it from there.

Recordings are saved to `recordings/` as JSON with timestamped poses (20 Hz),
waypoints and optional camera frames. Old files from `servoPlay_HandServos.py`
still load. The original script is unchanged.

## Demo video of the training data

`make_demo_video.py` builds a video from the saved frames, with the CSI (wrist) and USB
(overhead) images side by side, a demo counter and a clock. Episodes are picked evenly
across the folder, aiming for about 2.5 minutes:

```bash
cd python
python -m handservos.video.make_demo_video ../recordings_1227_0413 --out how_data_was_made.mp4
python -m handservos.video.make_demo_video ../recordings_1227_0413 --episodes 3 20 41   # choose demos
python -m handservos.video.make_demo_video ../recordings_1227_0413 --speed 2            # 2x speed, more demos
```

## Training data

`convert_to_lerobot.py` turns recordings made with `--cameras` into a
[LeRobot](https://github.com/huggingface/lerobot) dataset (state = commanded joint angles,
action = next step's angles, plus resized camera frames):

```bash
cd python
python -m handservos.data.convert_to_lerobot ../recordings --dry-run        # check the data, write nothing
python -m handservos.data.convert_to_lerobot ../recordings --task "pick up the cloth" \
    --repo-id local/arm_demos --out-dir ./lerobot_data
```

## Cameras

Two cameras are supported through GStreamer (`camera.py`):

- `csi`: the IMX219 CSI camera on the wrist (`nvarguscamerasrc`), captured in the
  sensor's 1280x720 mode. That mode can look more zoomed in than 1920x1080; if you
  want the wider view, call `csi_pipeline(capture_width=1920, capture_height=1080)`
  (it is scaled down to 1280x720).
- `usb`: the fixed overhead USB camera (`v4l2src`, default `/dev/video1`), 1280x720.

Both default to 1280x720 and 30 fps. Each camera has a background reader thread, so
reading a frame never stalls the control loop, and the pipelines use
`appsink drop=true max-buffers=1 sync=false` so you always get the newest frame.

**Warm-up.** The CSI camera's auto-exposure and white balance need a few seconds
after opening; the first frames are dark with a colour cast. The tools wait 5 seconds
after opening the cameras (`--camera-warmup` / `--warmup` to change it).

```bash
python -m handservos.hardware.camera_test                              # saves csi_test.jpg and usb_test.jpg
python -m handservos.hardware.camera_test --cameras usb --usb-device /dev/video0
python -m handservos.hardware.camera_test --usb-rotate 90              # rotate the USB image (0/90/180/270)
python -m handservos.hardware.camera_test --usb-mjpg                   # ask the USB camera for MJPEG
python -m handservos.hardware.camera_test --csi-exposure-comp 1        # brighten the CSI image (-2..2)

python -m handservos.teleop.run_teleop --cameras csi usb  # save frames from both while recording
python -m handservos.teleop.run_teleop --cameras usb --frame-every 2 # USB only, a frame every 2 ticks (10 Hz)
```

While recording, frames go to `recordings/<name>_frames/csi/` and
`recordings/<name>_frames/usb/` (every 4th control tick, 5 Hz, by default). Each frame
is listed in the recording's JSON as `[time, path, camera]`, so it lines up with the
arm poses.

If a camera does not open, check that OpenCV has GStreamer (see Installation) and,
for the USB camera, find the device with `v4l2-ctl --list-devices`.

## How to run (original script)

```bash
cd ServoKit
source servo_venv_py3_10/bin/activate
cd HandServos/python
python legacy/servoPlay_HandServos.py [saved_moves.json]
```

Optional argument: path to a JSON file of saved moves to replay when recording starts (press **B**).

## Code layout

Everything importable lives in the `handservos` package under `python/`; run commands from `python/`.

| Folder | Runs on | Contents |
|---|---|---|
| `handservos/core` | everywhere | `arm.py` (Arm, backends, poses), `recorder.py` (recordings) |
| `handservos/hardware` | Jetson | `camera.py`, `camera_test.py`, `frame_saver.py` |
| `handservos/teleop` | Jetson | `run_teleop.py`, `teleop.py`, `player.py` |
| `handservos/policy` | Jetson / Mac | `run_policy.py` (runs the policy, Jetson), `policy_server.py` (serves a checkpoint, Mac) |
| `handservos/data` | Mac | `convert_to_lerobot.py`, `analyze_demos.py` |
| `handservos/probes` | Mac | `probe_policy.py`, `probe_carry.py`, `probe_cube.py` |
| `handservos/video` | Mac | `make_demo_video.py`, `make_run_video.py` |
| `legacy` | Jetson | old standalone servo scripts |
| `tests` | any | `python -m pytest tests` |

Scripts are run as modules, for example `python -m handservos.teleop.run_teleop --cameras csi usb`.
