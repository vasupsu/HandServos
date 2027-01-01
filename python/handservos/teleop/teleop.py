"""Gamepad teleoperation with a fixed joystick-to-joint mapping.

Each stick axis / button drives one joint directly (no joint selection), and all
joints can move at the same time. Stick deflection sets the joint *speed*.

The mapping is the CONTROLS table below. Edit it to rearrange or flip a joint
(sign -1 reverses direction). Axis/button names are approxeng.input names; run
`python -m handservos.teleop.run_teleop --test-pad` to see which ones your pad produces.
"""
import os
import time
from dataclasses import dataclass, field

from handservos.core.arm import JOINT_NAMES, REST_POSE
from handservos.hardware.frame_saver import FrameSaver
from handservos.teleop.player import replay
from handservos.core.recorder import Recorder, load_recording

# Directions follow the original script: stick "left"/"up" (value -1) decreases the
# angle for every joint except elbow_lift, which was reversed there.
CONTROLS = {
    # analog axes -> (joint, sign): angle velocity = sign * value * joint.teleop_speed
    'axes': {
        'lx': ('shoulder_turn', -1),
        'ly': ('shoulder_lift', +1),
        'ry': ('elbow_lift', -1),
        #'rx': ('wrist_turn', +1),
        'rt': ('claw', +1),     # close
        'lt': ('claw', -1),     # open
    },
    # buttons held down -> (joint, sign), moves at full teleop_speed
    'held': {
        'ddown': ('wrist_lift', +1),
        'dup': ('wrist_lift', -1),
        'dleft': ('wrist_turn', -1),
        'dright': ('wrist_turn', +1),
    },
    # buttons pressed once -> action (Luna: square=Y, triangle=X, circle=B, cross=A).
    'actions': {
        'square': 'wake',
        'triangle': 'exit',
        'circle': 'record',
        'cross': 'waypoint',
        'start': 'replay',
    },
}


@dataclass
class InputState:
    axes: dict = field(default_factory=dict)      # name -> float
    held: set = field(default_factory=set)        # button names currently down
    pressed: set = field(default_factory=set)     # button names pressed since last read


class ApproxengInput:
    """Adapter from an approxeng.input joystick to InputState.

    All approxeng-specific calls live here. Names are looked up defensively because
    controllers differ; use run_teleop.py --test-pad to check yours.
    """

    def __init__(self, joystick, axis_names, held_names, action_names):
        self.js = joystick
        self.axis_names = list(axis_names)
        self.held_names = list(held_names)
        self.action_names = list(action_names)

    def read(self):
        axes = {}
        for n in self.axis_names:
            try:
                axes[n] = float(getattr(self.js, n) or 0.0)
            except (AttributeError, KeyError):
                axes[n] = 0.0
        presses = self.js.check_presses()
        pressed = set()
        for n in self.action_names:
            try:
                if getattr(presses, n, None):
                    pressed.add(n)
            except Exception:
                pass
        held = set()
        for n in self.held_names:
            try:
                v = self.js[n]
                if v is not None and v is not False:
                    held.add(n)
            except Exception:
                pass
        return InputState(axes, held, pressed)


def apply_deadzone(v, dz):
    """Zero inside the deadzone, then rescale so the output still reaches +/-1."""
    if abs(v) < dz:
        return 0.0
    sign = 1.0 if v > 0 else -1.0
    return sign * (abs(v) - dz) / (1.0 - dz)


class Teleop:
    def __init__(self, arm, controls=CONTROLS, deadzone=0.15, out_dir='recordings',
                 rate_hz=20.0, cameras=None, frame_every=4, replay_path=None,
                 clock=time.monotonic, exit_window=3.0, manual_setup=False,
                 frame_size=None):
        self.arm = arm
        self.controls = controls
        self.deadzone = deadzone
        self.out_dir = out_dir
        self.rate_hz = rate_hz
        self.cameras = dict(cameras or {})     # name -> camera (read/save/release)
        self.frame_every = frame_every
        self.frame_size = frame_size           # (W, H) to shrink saved pictures, or None
        self.saver = FrameSaver()
        self.replay_path = replay_path
        self.clock = clock
        self.exit_window = exit_window
        self.recorder = Recorder(JOINT_NAMES, rate_hz)
        self.last_saved = None
        self._stamp = None
        self._exit_armed_at = None
        self._samples_seen = 0
        # Manual setup: before the wake action, the same sticks/buttons jog the
        # joints so you can place the arm first. The wake action then runs the
        # normal wake sequence from wherever you left it.
        self.setup_mode = False
        if manual_setup:
            self.begin_manual_setup()

    def begin_manual_setup(self):
        """Assume the arm is at rest, without commanding it, and accept jogging.

        Nothing is sent to the servos until you move a stick, and then only the
        joints you move are written (so there is no jump to the rest pose).
        """
        if self.arm.get_pose_or_none() is None:
            self.arm.assume_pose(REST_POSE)
        self.setup_mode = True
        print('Manual setup: nothing is commanded yet. Jog joints into position, '
              'then press the wake button (Y) to run the wake sequence from there')

    # ---- one control tick -------------------------------------------------
    def step(self, inp, dt):
        """Process one tick of input. Returns False when it is time to exit."""
        now = self.clock()
        keep_going = True
        for name in sorted(inp.pressed):
            action = self.controls['actions'].get(name)
            if action == 'exit':
                keep_going = self._on_exit(now)
            elif action:
                self._exit_armed_at = None
                self._do_action(action)
        if not keep_going:
            return False
        if self.arm.awake or self.setup_mode:
            self._drive(inp, dt)
        if self.arm.awake:
            if self.recorder.recording:
                self._record_tick(now)
        return True

    def _drive(self, inp, dt):
        velocity = {}
        for axis, (joint, sign) in self.controls['axes'].items():
            v = apply_deadzone(inp.axes.get(axis, 0.0), self.deadzone)
            if v:
                velocity[joint] = velocity.get(joint, 0.0) + sign * v
        for button, (joint, sign) in self.controls['held'].items():
            if button in inp.held:
                velocity[joint] = velocity.get(joint, 0.0) + sign
        if not velocity:
            return
        pose = self.arm.get_pose()
        new = {}
        for joint, v in velocity.items():
            v = max(-1.0, min(1.0, v))
            new[joint] = pose[joint] + v * self.arm.joints[joint].teleop_speed * dt
        self.arm.set_pose(new)

    # ---- actions --------------------------------------------------------------
    def _on_exit(self, now):
        if self._exit_armed_at is not None and now - self._exit_armed_at <= self.exit_window:
            print('Exiting: moving arm to rest pose')
            self.arm.sleep_pose()
            return False
        self._exit_armed_at = now
        print('Press exit again to put the arm to sleep and quit')
        return True

    def _do_action(self, action):
        if action == 'wake':
            self.setup_mode = False
            self.arm.wake()
        elif action == 'record':
            self._toggle_record()
        elif action == 'waypoint':
            if self.arm.awake:
                print(f'Saved waypoint {self.recorder.add_waypoint(self.arm.get_pose())}')
        elif action == 'replay':
            self._replay()

    def _toggle_record(self):
        if not self.arm.awake:
            print('Wake the arm first')
            return
        if self.recorder.recording:
            self.recorder.stop()
            print('Recording stopped')
            self.save_recording()
        else:
            self._stamp = time.strftime('rec_%Y%m%d_%H%M%S')
            self._samples_seen = 0
            self.recorder.start(self.clock())
            print(f'Recording started ({self._stamp}); d-pad right again to stop')

    def _record_tick(self, now):
        t = self.recorder.add_sample(self.arm.get_pose(), now)
        self._samples_seen += 1
        if self.cameras and self._samples_seen % self.frame_every == 1:
            for name, cam in self.cameras.items():
                frame = cam.read()       # newest frame, returns immediately
                if frame is None:
                    continue
                rel = os.path.join(f'{self._stamp}_frames', name,
                                   f'{self._samples_seen:06d}.jpg')
                path = os.path.join(self.out_dir, rel)
                self.saver.submit(cam.save, path, frame, self.frame_size)
                self.recorder.add_frame(t, rel, name)

    def save_recording(self):
        if self.recorder.is_empty():
            return None
        failed = self.saver.flush()            # pictures are written in the background
        if failed:
            print(f'WARNING: {len(failed)} pictures could not be saved, first: {failed[0]}')
        stamp = self._stamp or time.strftime('rec_%Y%m%d_%H%M%S')
        path = os.path.join(self.out_dir, f'{stamp}.json')
        self.recorder.save(path)
        n = len(self.recorder.rec.samples)
        w = len(self.recorder.rec.waypoints)
        print(f'Saved {path} ({n} samples, {w} waypoints)')
        self.last_saved = path
        self.recorder = Recorder(JOINT_NAMES, self.rate_hz)
        self._stamp = None
        return path

    def _replay(self):
        if self.recorder.recording:
            print('Stop recording before replaying')
            return
        path = self.replay_path or self.last_saved
        if path is None:
            print('Nothing to replay: pass --replay FILE or record something first')
            return
        print(f'Replaying {path}')
        replay(self.arm, load_recording(path, JOINT_NAMES))
        print('Replay finished')

    def shutdown(self):
        """Call on the way out: keeps anything recorded but not yet saved."""
        if self.recorder.recording:
            self.recorder.stop()
        self.save_recording()
        for cam in self.cameras.values():
            cam.release()
