"""Hardware layer for the 6-DOF MG996R arm on a PCA9685 (Jetson Orin Nano).

Nothing in here knows about the gamepad, recording or the camera.

Angles are the *commanded* angles in degrees. MG996R servos give no position
feedback, so the arm's pose is whatever we last told it to be. Because of that,
the arm is always started from a known REST_POSE (see Arm.wake()).
"""
import math
import os
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class JointSpec:
    name: str
    channel: int          # PCA9685 channel
    min_angle: float
    max_angle: float
    max_speed: float = 90.0     # deg/s ceiling for timed moves
    teleop_speed: float = 45.0  # deg/s at full stick deflection


# Same channels and limits as servoPlay_HandServos.py (indicator servo dropped:
# with a fixed joystick mapping there is no joint selection to display).
JOINTS = [
    JointSpec('claw',          0,  15, 120),
    JointSpec('shoulder_turn', 1,  50, 150),
    JointSpec('shoulder_lift', 2,  10, 150),
    JointSpec('elbow_lift',    3,  45, 135),
    JointSpec('wrist_lift',    4,   0,  90),
    JointSpec('wrist_turn',    5,   0, 150),
]
JOINT_NAMES = [j.name for j in JOINTS]

# Final pose of the original sleep_sequence(): the arm is assumed to start here.
REST_POSE = {
    'claw': 71, 'shoulder_turn': 91, 'shoulder_lift': 10,
    'elbow_lift': 60, 'wrist_lift': 60, 'wrist_turn': 0,
}

# Ready pose (final pose of the original wakeup_sequence()).
WAKE_POSE = {
    'claw': 70, 'shoulder_turn': 90, 'shoulder_lift': 40,
    'elbow_lift': 80, 'wrist_lift': 30, 'wrist_turn': 1,
}

# Same ordering as the originals (elbow first, so the arm doesn't fold into itself).
# Each step is (partial pose, seconds).
WAKE_SEQUENCE = [
    ({'claw': 70, 'wrist_turn': 1, 'shoulder_turn': 90}, 1.0),
    ({'elbow_lift': 71}, 1.0),
    ({'wrist_lift': 30}, 1.0),
    ({'shoulder_lift': 40}, 1.0),
    ({'elbow_lift': 80}, 1.0),
]
SLEEP_SEQUENCE = [
    ({'shoulder_lift': 10}, 1.0),      # shoulder first, then fold the rest
    ({'elbow_lift': 70}, 1.0),
    ({'wrist_lift': 60}, 1.0),
    ({'elbow_lift': 60}, 1.0),
    ({'claw': 71, 'wrist_turn': 0, 'shoulder_turn': 91}, 1.0),
]


class SimBackend:
    """Fake servo backend: records what would have been written. For tests/--sim."""

    def __init__(self):
        self.angles = {}
        self.writes = 0

    def write(self, name, angle):
        self.angles[name] = angle
        self.writes += 1


class PCA9685Backend:
    """Real servos. Same bus/address/pulse settings as the original script."""

    def __init__(self, address=0x43, frequency=50, min_pulse=500, max_pulse=2600,
                 joints=JOINTS):
        # Must be set before `board` is imported.
        os.environ['BLINKA_I2C_BUS'] = '1'
        import board
        import busio
        from adafruit_pca9685 import PCA9685
        from adafruit_motor import servo

        i2c = busio.I2C(board.SCL_1, board.SDA_1)
        while not i2c.try_lock():
            pass
        available_addresses = []
        try:
            # Scan once, while holding the lock, and reuse the result (a second
            # scan outside the lock can miss devices).
            available_addresses = list(i2c.scan())
        finally:
            i2c.unlock()
        print(f'I2C devices found: {[hex(d) for d in available_addresses]}')
        if address not in available_addresses:
            raise ValueError(f'PCA9685 address {address:#04x} not found; I2C devices found: '
                             f'{[hex(a) for a in available_addresses]}')
        self._pca = PCA9685(i2c, address=address)
        self._pca.frequency = frequency
        self._servos = {
            j.name: servo.Servo(self._pca.channels[j.channel],
                                min_pulse=min_pulse, max_pulse=max_pulse)
            for j in joints
        }

    def write(self, name, angle):
        self._servos[name].angle = angle


def _smoothstep(x):
    return x * x * (3.0 - 2.0 * x)


class Arm:
    def __init__(self, backend, joints=JOINTS, sleep=time.sleep):
        self.backend = backend
        self.joints = {j.name: j for j in joints}
        self._sleep = sleep
        self._pose = None     # commanded pose, None until first written
        self.awake = False

    # ---- state -----------------------------------------------------------
    def get_pose(self):
        if self._pose is None:
            raise RuntimeError('Arm pose unknown: call init_at()/wake() first')
        return dict(self._pose)

    def clamp(self, name, angle):
        j = self.joints[name]
        return min(max(float(angle), j.min_angle), j.max_angle)

    # ---- immediate writes --------------------------------------------------
    def init_at(self, pose):
        """Declare + write a full starting pose. This is an instant jump."""
        missing = set(self.joints) - set(pose)
        if missing:
            raise ValueError(f'init pose missing joints: {sorted(missing)}')
        self._pose = {}
        self.set_pose(pose)

    def assume_pose(self, pose):
        """Declare where the arm is WITHOUT sending anything to the servos."""
        missing = set(self.joints) - set(pose)
        if missing:
            raise ValueError(f'assumed pose missing joints: {sorted(missing)}')
        self._pose = {n: float(a) for n, a in pose.items()}

    def get_pose_or_none(self):
        """The commanded pose, or None if nothing has been written yet."""
        return None if self._pose is None else dict(self._pose)

    def set_pose(self, pose):
        """Write (clamped) angles for the joints named in `pose`.

        Returns the list of joints that had to be clamped to their limits.
        """
        clamped = []
        for name, angle in pose.items():
            if name not in self.joints:
                raise KeyError(f'unknown joint {name!r}')
            a = self.clamp(name, angle)
            if a != float(angle):
                clamped.append(name)
            self.backend.write(name, a)
            self._pose[name] = a
        return clamped

    # ---- timed moves ---------------------------------------------------------
    def move_to(self, pose, duration=1.0, rate_hz=50):
        """Move the named joints together to `pose`, easing in and out.

        The duration is lengthened if needed so no joint exceeds its max_speed.
        """
        start = self.get_pose()
        target = {n: self.clamp(n, a) for n, a in pose.items()}
        for n in target:
            if n not in self.joints:
                raise KeyError(f'unknown joint {n!r}')
        for n, a in target.items():
            if a != float(pose[n]):
                print(f'warning: {n} target {pose[n]} clamped to {a}')
        # smoothstep peaks at 1.5x the average speed
        need = max((1.5 * abs(a - start[n]) / self.joints[n].max_speed
                    for n, a in target.items()), default=0.0)
        duration = max(duration, need)
        steps = max(1, int(math.ceil(duration * rate_hz)))
        for i in range(1, steps + 1):
            s = _smoothstep(i / steps)
            self.set_pose({n: start[n] + (a - start[n]) * s
                           for n, a in target.items()})
            if i < steps:
                self._sleep(1.0 / rate_hz)

    def run_sequence(self, sequence):
        for pose, seconds in sequence:
            self.move_to(pose, seconds)

    def wake(self):
        if self.awake:
            return
        if self._pose is None:
            # Unknown start: assume the arm was left at REST (jumps there instantly).
            self.init_at(REST_POSE)
        self.run_sequence(WAKE_SEQUENCE)
        self.awake = True

    def sleep_pose(self):
        if not self.awake:
            return
        self.run_sequence(SLEEP_SEQUENCE)
        self.awake = False
