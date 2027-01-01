"""run_policy --min-move-deg: python -m pytest tests/test_min_move.py"""
import argparse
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


def test_min_move_lets_slow_creep_add_up():
    class Creep(policy_server.DummyPolicy):
        """Always wants the shoulder 0.05 deg further per step (1 deg per second)."""
        def act(self, state, images):
            return [[state[0], state[1] + 0.05 * (k + 1)] + list(state[2:])
                    for k in range(self.n_action_steps)]

    server = policy_server.make_server(Creep(), '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_address[1]}'

    class Cam:
        def read(self):
            return np.full((720, 1280, 3), 100, dtype=np.uint8)

    class Counting(SimBackend):
        def __init__(self):
            super().__init__()
            self.log = []

        def write(self, name, angle):
            super().write(name, angle)
            if name == 'shoulder_turn':
                self.log.append(angle)

    def go(min_move):
        clock = FakeClock()
        backend = Counting()
        arm = Arm(backend, sleep=clock.sleep)
        arm.wake()
        start, n0 = arm.get_pose()['shoulder_turn'], len(backend.log)
        args = argparse.Namespace(server=url, rate=20.0, max_seconds=10.0, max_step_deg=5.0,
                                  verbose=False, min_move_deg=min_move)
        run_policy.run(args, arm, {'csi': Cam(), 'usb': Cam()}, clock=clock, sleep=clock.sleep)
        return arm.get_pose()['shoulder_turn'] - start, len(backend.log) - n0

    moved0, writes0 = go(0.0)
    moved15, writes15 = go(1.5)
    server.shutdown()
    assert moved0 > 7 and moved15 > 7                 # the creep still adds up (about 1 deg/s)
    assert writes15 < writes0 / 5                     # ...but in few, larger steps
    assert moved0 - moved15 < 1.5                     # and the servo lags by less than min-move
