"""Policy server/runner round trip (no LeRobot needed): python -m pytest tests/test_policy.py"""
import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

import policy_server
import run_policy
from arm import Arm, JOINT_NAMES, SimBackend


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_policy_round_trip_and_step_limit():
    class Drift(policy_server.DummyPolicy):
        """Asks for +1 deg on shoulder_turn per step, and one huge jump on the claw."""
        def act(self, state, images):
            assert images['csi'].shape == (180, 320, 3)
            out = []
            for k in range(self.n_action_steps):
                a = list(state)
                a[1] = state[1] + k + 1
                a[0] = state[0] + 60 if k == 0 else state[0]
                out.append(a)
            return out

    server = policy_server.make_server(Drift(), '127.0.0.1', 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{server.server_address[1]}'

    class Cam:
        def read(self):
            return np.full((720, 1280, 3), 100, dtype=np.uint8)

    clock = FakeClock()
    arm = Arm(SimBackend(), sleep=clock.sleep)
    arm.wake()
    args = argparse.Namespace(server=url, rate=20.0, max_seconds=1.0, max_step_deg=5.0,
                              verbose=False)
    start = arm.get_pose()
    reason = run_policy.run(args, arm, {'csi': Cam(), 'usb': Cam()},
                            clock=clock, sleep=clock.sleep)
    server.shutdown()
    assert reason == 'done'
    end = arm.get_pose()
    assert end['shoulder_turn'] > start['shoulder_turn']
    assert end['claw'] - start['claw'] <= 5.0 * 20 + 1      # never more than 5 deg per tick
    pose, limited = run_policy.limit_step({n: 0.0 for n in JOINT_NAMES},
                                          {n: 10.0 for n in JOINT_NAMES}, 5.0)
    assert limited and all(v == 5.0 for v in pose.values())
