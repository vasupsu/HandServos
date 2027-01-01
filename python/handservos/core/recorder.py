"""Recording format (version 2) and loading.

A recording is a JSON file:
{
  "version": 2,
  "joints": ["claw", ...],
  "rate_hz": 20,
  "samples":   [[t_seconds, angle_for_each_joint...], ...],   # continuous trajectory
  "waypoints": [{"name": "grab", "pose": {"claw": 70, ...}}],   # saved keyframes
  "frames":    [[t_seconds, "rec_x_frames/usb/000012.jpg", "usb"], ...]  # optional camera
                                                                         # frames (camera name
                                                                         # is the 3rd item)
}
The old format (a flat list of [joint, angle] pairs from servoPlay_HandServos.py)
is still loadable and is converted to waypoints.
"""
import json
import os
import time
from dataclasses import dataclass, field


@dataclass
class Recording:
    joints: list
    rate_hz: float = 20.0
    samples: list = field(default_factory=list)
    waypoints: list = field(default_factory=list)
    frames: list = field(default_factory=list)

    def sample_pose(self, i):
        t, *angles = self.samples[i]
        return t, dict(zip(self.joints, angles))


class Recorder:
    def __init__(self, joint_names, rate_hz=20.0):
        self.rec = Recording(joints=list(joint_names), rate_hz=rate_hz)
        self.recording = False
        self._t0 = None

    def start(self, now=None):
        self._t0 = time.monotonic() if now is None else now
        self.recording = True

    def stop(self):
        self.recording = False

    def add_sample(self, pose, now=None):
        if not self.recording:
            return None
        now = time.monotonic() if now is None else now
        t = round(now - self._t0, 4)
        self.rec.samples.append([t] + [round(pose[n], 2) for n in self.rec.joints])
        return t

    def add_frame(self, t, filename, camera=None):
        self.rec.frames.append([t, filename] if camera is None else [t, filename, camera])

    def add_waypoint(self, pose, name=None):
        name = name or f'wp{len(self.rec.waypoints) + 1}'
        self.rec.waypoints.append(
            {'name': name, 'pose': {k: round(v, 2) for k, v in pose.items()}})
        return name

    def is_empty(self):
        return not self.rec.samples and not self.rec.waypoints

    def save(self, path):
        d = os.path.dirname(path)
        if d:
            os.makedirs(d, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({'version': 2, 'joints': self.rec.joints,
                       'rate_hz': self.rec.rate_hz, 'samples': self.rec.samples,
                       'waypoints': self.rec.waypoints, 'frames': self.rec.frames},
                      f)


def load_recording(path, joint_names):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    if isinstance(data, list):
        # Legacy: [[joint, angle], ...], applied one after another.
        rec = Recording(joints=list(joint_names))
        for name, angle in data:
            if name not in joint_names:
                raise ValueError(f'legacy file names unknown joint {name!r}')
            rec.waypoints.append({'name': f'legacy{len(rec.waypoints) + 1}',
                                  'pose': {name: float(angle)}})
        return rec
    if data.get('version') != 2:
        raise ValueError(f'unsupported recording version {data.get("version")!r}')
    return Recording(joints=data['joints'], rate_hz=data.get('rate_hz', 20.0),
                     samples=data.get('samples', []),
                     waypoints=data.get('waypoints', []),
                     frames=data.get('frames', []))
