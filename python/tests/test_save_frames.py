"""run_policy --save-frames: python -m pytest tests/test_save_frames.py"""
import argparse
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from handservos.policy import policy_server
from handservos.policy import run_policy
from handservos.core.arm import Arm, SimBackend


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_saved_frames_are_what_the_server_gets(tmp_path):
    server = policy_server.make_server(policy_server.DummyPolicy(), '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_address[1]}'

    class Cam:
        def read(self):
            img = np.zeros((720, 1280, 3), dtype=np.uint8)
            img[..., 2] = 200                       # BGR: red channel only
            return img

    clock = FakeClock()
    arm = Arm(SimBackend(), sleep=clock.sleep)
    arm.wake()
    folder = str(tmp_path / 'frames')
    args = argparse.Namespace(server=url, rate=20.0, max_seconds=2.0, max_step_deg=5.0,
                              verbose=False, save_frames=folder)
    run_policy.run(args, arm, {'csi': Cam(), 'usb': Cam()}, clock=clock, sleep=clock.sleep)
    server.shutdown()
    rows = [json.loads(l) for l in open(os.path.join(folder, 'states.jsonl'))]
    assert len(rows) >= 2 and len(rows[0]['state']) == 6
    import cv2
    img = cv2.imread(os.path.join(folder, rows[0]['images'][0]))
    assert img.shape == (180, 320, 3) and img[0, 0].tolist() == [0, 0, 200]
