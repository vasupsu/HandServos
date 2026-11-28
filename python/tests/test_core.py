"""Hardware-free tests: run with `python tests/test_core.py` (or pytest) from python/."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from arm import Arm, JOINT_NAMES, REST_POSE, SimBackend, WAKE_POSE
from player import replay_samples, replay_waypoints
from recorder import Recorder, load_recording
from teleop import CONTROLS, InputState, Teleop, apply_deadzone


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def make_arm(clock=None):
    clock = clock or FakeClock()
    return Arm(SimBackend(), sleep=clock.sleep), clock


def test_clamp_and_no_silent_ignore():
    arm, _ = make_arm()
    arm.init_at(REST_POSE)
    clamped = arm.set_pose({'claw': 500, 'wrist_lift': -20})
    assert set(clamped) == {'claw', 'wrist_lift'}
    assert arm.get_pose()['claw'] == 120 and arm.get_pose()['wrist_lift'] == 0


def test_wake_and_sleep_end_poses():
    arm, _ = make_arm()
    arm.wake()
    assert arm.awake
    for k, v in WAKE_POSE.items():
        assert abs(arm.get_pose()[k] - v) < 1e-6, k
    arm.sleep_pose()
    assert not arm.awake
    for k, v in REST_POSE.items():
        assert abs(arm.get_pose()[k] - v) < 1e-6, k


def test_move_respects_max_speed():
    arm, clock = make_arm()
    arm.init_at(REST_POSE)
    arm.move_to({'shoulder_turn': 150}, duration=0.01)   # 59 deg requested "instantly"
    assert clock.t >= 1.5 * 59 / 90 - 0.05              # stretched to respect 90 deg/s
    assert arm.get_pose()['shoulder_turn'] == 150


def test_move_is_monotonic_and_simultaneous():
    arm, _ = make_arm()
    arm.init_at(REST_POSE)
    seen = []
    orig = arm.backend.write
    arm.backend.write = lambda n, a: (seen.append((n, a)), orig(n, a))
    arm.move_to({'shoulder_turn': 120, 'elbow_lift': 90}, duration=1.0)
    turns = [a for n, a in seen if n == 'shoulder_turn']
    assert turns == sorted(turns)
    assert {'shoulder_turn', 'elbow_lift'} <= {n for n, _ in seen}


def test_deadzone():
    assert apply_deadzone(0.1, 0.15) == 0.0
    assert apply_deadzone(1.0, 0.15) == 1.0
    assert apply_deadzone(-1.0, 0.15) == -1.0
    assert 0 < apply_deadzone(0.5, 0.15) < 0.5


def test_recorder_roundtrip_and_replay_timing():
    arm, clock = make_arm()
    arm.init_at(REST_POSE)
    rec = Recorder(JOINT_NAMES, 20)
    rec.start(0.0)
    for i in range(5):
        arm.set_pose({'shoulder_turn': 91 + i})
        rec.add_sample(arm.get_pose(), now=i * 0.05)
    rec.add_waypoint(arm.get_pose(), 'end')
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'r.json')
        rec.save(path)
        loaded = load_recording(path, JOINT_NAMES)
    assert len(loaded.samples) == 5 and loaded.waypoints[0]['name'] == 'end'
    arm2, clock2 = make_arm()
    arm2.init_at(REST_POSE)
    replay_samples(arm2, loaded, approach_seconds=0.0, clock=clock2, sleep=clock2.sleep)
    assert arm2.get_pose()['shoulder_turn'] == 95
    replay_waypoints(arm2, loaded, move_seconds=0.5, pause=0, sleep=clock2.sleep)


def test_legacy_file_converts():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'old.json')
        with open(path, 'w') as f:
            json.dump([['elbow_lift', 80], ['claw', 90]], f)
        rec = load_recording(path, JOINT_NAMES)
    assert [w['pose'] for w in rec.waypoints] == [{'elbow_lift': 80.0}, {'claw': 90.0}]


def run_teleop_ticks(teleop, states, dt=0.05):
    for s in states:
        assert teleop.step(s, dt)


def test_teleop_mapping_simultaneous_and_directions():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(pressed={'dup'}), 0.05)       # wake
    assert arm.awake
    before = arm.get_pose()
    # push left stick right+up, right stick up, hold R1, pull right trigger, for 1 s
    state = InputState(axes={'lx': 1.0, 'ly': -1.0, 'ry': -1.0, 'rt': 1.0}, held={'r1'})
    run_teleop_ticks(tele, [state] * 20)
    after = arm.get_pose()
    assert after['shoulder_turn'] > before['shoulder_turn']     # lx +1 -> +angle
    assert after['shoulder_lift'] < before['shoulder_lift']     # ly -1 -> -angle
    assert after['elbow_lift'] > before['elbow_lift']           # ry -1, sign -1 -> +angle
    assert after['wrist_lift'] < before['wrist_lift']           # R1 = up = -angle
    assert after['claw'] > before['claw']                       # RT closes
    assert after['wrist_turn'] == before['wrist_turn']          # untouched joint


def test_teleop_ignores_input_until_awake_and_deadzone():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(axes={'lx': 1.0}), 0.05)               # asleep: nothing happens
    assert arm._pose is None
    tele.step(InputState(pressed={'dup'}), 0.05)
    before = arm.get_pose()
    tele.step(InputState(axes={'lx': 0.1}), 0.05)               # inside deadzone
    assert arm.get_pose() == before


def test_teleop_limits_hold():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(pressed={'dup'}), 0.05)
    run_teleop_ticks(tele, [InputState(axes={'rt': 1.0})] * 200)
    assert arm.get_pose()['claw'] == 120


def test_teleop_record_waypoint_replay_exit():
    arm, clock = make_arm()
    out = tempfile.mkdtemp()
    tele = Teleop(arm, out_dir=out, clock=clock)
    tele.step(InputState(pressed={'dup'}), 0.05)
    tele.step(InputState(pressed={'ddown'}), 0.05)              # waypoint
    tele.step(InputState(pressed={'dright'}), 0.05)             # start recording
    for _ in range(10):
        clock.t += 0.05
        tele.step(InputState(axes={'lx': 1.0}), 0.05)
    tele.step(InputState(pressed={'dright'}), 0.05)             # stop + save
    assert tele.last_saved and os.path.exists(tele.last_saved)
    rec = load_recording(tele.last_saved, JOINT_NAMES)
    assert len(rec.samples) >= 10 and len(rec.waypoints) == 1
    arm.move_to({'shoulder_turn': 60}, 0.5)
    tele.step(InputState(pressed={'start'}), 0.05)              # replay last
    assert arm.get_pose()['shoulder_turn'] > 60
    assert tele.step(InputState(pressed={'dleft'}), 0.05) is True    # first press only arms
    assert tele.step(InputState(pressed={'dleft'}), 0.05) is False   # second quits
    assert not arm.awake


def test_exit_needs_double_press_within_window():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock, exit_window=3.0)
    tele.step(InputState(pressed={'dup'}), 0.05)
    assert tele.step(InputState(pressed={'dleft'}), 0.05) is True
    clock.t += 10
    assert tele.step(InputState(pressed={'dleft'}), 0.05) is True    # too late: re-armed
    assert arm.awake


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(tests)} passed')
