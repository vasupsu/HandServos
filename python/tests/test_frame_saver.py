"""Background picture saving: python -m pytest tests/test_frame_saver.py"""
import os
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import numpy as np

from handservos.teleop import run_teleop
from handservos.core.arm import Arm, SimBackend
from handservos.hardware.frame_saver import FrameSaver
from handservos.teleop.teleop import Teleop, InputState
from handservos.core.recorder import load_recording
from handservos.core.arm import JOINT_NAMES


def test_saver_does_not_block_and_flush_waits():
    started = threading.Event()
    done = []

    def slow_save(path, frame):
        started.set()
        time.sleep(0.2)
        done.append(path)
        return True

    s = FrameSaver()
    t0 = time.time()
    s.submit(slow_save, os.path.join(tempfile.mkdtemp(), 'a', '1.jpg'), np.zeros((4, 4, 3), np.uint8))
    assert time.time() - t0 < 0.1                  # returned before the save finished
    assert s.flush() == [] and len(done) == 1      # flush waited for it


def test_saver_shrinks_and_reports_failures(tmp_path):
    s = FrameSaver()
    p = str(tmp_path / 'x' / 'a.jpg')
    s.submit(lambda path, f: cv2.imwrite(path, f), p, np.full((720, 1280, 3), 90, np.uint8), (640, 360))
    s.submit(lambda path, f: False, str(tmp_path / 'bad.jpg'), np.zeros((2, 2, 3), np.uint8))
    errors = s.flush()
    assert cv2.imread(p).shape == (360, 640, 3)
    assert errors == [str(tmp_path / 'bad.jpg')]


class Cam:
    def read(self):
        return np.full((720, 1280, 3), 120, np.uint8)

    def save(self, path, frame):
        return cv2.imwrite(path, frame)

    def release(self):
        pass


def test_teleop_saves_small_pictures_in_the_background(tmp_path):
    class Clock:
        t = 0.0
        def __call__(self): return self.t
        def sleep(self, s): self.t += s
    clock = Clock()
    arm = Arm(SimBackend(), sleep=clock.sleep)
    tele = Teleop(arm, out_dir=str(tmp_path), clock=clock, cameras={'usb': Cam()},
                  frame_every=4, frame_size=(640, 360))
    tele.step(InputState(pressed={'square'}), 0.05)
    tele.step(InputState(pressed={'circle'}), 0.05)
    for _ in range(12):
        clock.t += 0.05
        tele.step(InputState(axes={'lx': 1.0}), 0.05)
    tele.step(InputState(pressed={'circle'}), 0.05)
    rec = load_recording(tele.last_saved, JOINT_NAMES)
    assert len(rec.frames) >= 3
    for t, rel, cam in rec.frames:
        assert cv2.imread(os.path.join(str(tmp_path), rel)).shape == (360, 640, 3)


def test_frame_size_option():
    a = run_teleop.parse_args(['--frame-size', '640x360'])
    assert a.frame_size == (640, 360) and run_teleop.parse_args([]).frame_size is None
