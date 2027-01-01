"""Policy server/runner round trip (no LeRobot needed): python -m pytest tests/test_policy.py"""
import argparse
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

from handservos.policy import policy_server
from handservos.policy import run_policy
from handservos.core.arm import Arm, JOINT_NAMES, SimBackend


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


def test_trim_still_keeps_motion_and_shortens_pauses():
    from handservos.data.convert_to_lerobot import build_episode, trim_still_indices
    from handservos.core.recorder import Recorder
    from handservos.core.arm import REST_POSE
    r = Recorder(JOINT_NAMES, 20.0)
    r.start(0.0)
    for k in range(400):                       # move 5 s, stand still 10 s, then move claw
        pose = dict(REST_POSE)
        pose['shoulder_turn'] = 60 + min(k, 100) * 0.5
        pose['claw'] = 70 if k < 300 else 70 + (k - 300) * 2
        t = r.add_sample(pose, k * 0.05)
        if k % 20 == 0:
            r.add_frame(t, f'f/{k:06d}.jpg', 'usb')
    full = build_episode(r.rec, 20.0, ['usb'])
    cut = build_episode(r.rec, 20.0, ['usb'], trim_idle=0.5)
    assert len(full[1]) >= 399 and 190 < len(cut[1]) < 230       # the 10 s pause shrinks to about 0.5 s
    assert cut[1][0] == full[1][0] and cut[1][-1] == full[1][-1]  # start and end kept
    assert cut[2][-2] == cut[1][-1]                               # actions follow the kept states
    assert len(cut[0]) == len(cut[1]) == len(cut[3]['usb'])
    jump = max(abs(b - a) for s0, s1 in zip(cut[1], cut[1][1:]) for a, b in zip(s0, s1))
    assert jump <= 2.5                                            # no teleporting at the seams
    assert trim_still_indices(full[1], 20.0, 0.5) == trim_still_indices(full[1], 20.0, 0.5)


def test_retry_demos_are_left_out():
    from handservos.data.convert_to_lerobot import count_claw_moves, reject_reason
    from handservos.core.recorder import Recorder
    from handservos.core.arm import REST_POSE

    def demo(claw_changes, seconds=20):
        r = Recorder(JOINT_NAMES, 20.0)
        r.start(0.0)
        claw = 70
        for k in range(int(seconds * 20)):
            if k // 20 in claw_changes and k % 20 < 5:       # a 1 s ramp of 50 deg
                claw += 10 if claw_changes[k // 20] == 'close' else -10
            pose = dict(REST_POSE)
            pose['claw'] = claw
            r.add_sample(pose, k * 0.05)
        return r.rec

    clean = demo({5: 'close', 12: 'open'})
    retry = demo({5: 'close', 8: 'open', 11: 'close', 16: 'open'})
    assert count_claw_moves(clean) == 2 and count_claw_moves(retry) == 4
    assert reject_reason(clean, 'rec_a.json', None, 2) is None
    assert 'retry' in reject_reason(retry, 'rec_b.json', None, 2)
    assert reject_reason(clean, 'rec_c.json', 10.0) is not None          # too long
    assert reject_reason(clean, 'rec_20261227_185650.json', None, None, ['185650'])
