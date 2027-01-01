"""Hardware-free tests: run with `python tests/test_core.py` (or pytest) from python/."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from handservos.core.arm import Arm, JOINT_NAMES, REST_POSE, SimBackend, WAKE_POSE
from handservos.teleop.player import replay_samples, replay_waypoints
from handservos.core.recorder import Recorder, load_recording
from handservos.teleop.teleop import CONTROLS, InputState, Teleop, apply_deadzone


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
    tele.step(InputState(pressed={'square'}), 0.05)       # wake
    assert arm.awake
    before = arm.get_pose()
    # push left stick right+up, right stick up, hold d-pad up, pull right trigger, for 1 s
    state = InputState(axes={'lx': 1.0, 'ly': -1.0, 'ry': -1.0, 'rt': 1.0}, held={'dup'})
    run_teleop_ticks(tele, [state] * 20)
    after = arm.get_pose()
    assert after['shoulder_turn'] < before['shoulder_turn']     # lx +1, sign -1 -> -angle
    assert after['shoulder_lift'] < before['shoulder_lift']     # ly -1 -> -angle
    assert after['elbow_lift'] > before['elbow_lift']           # ry -1, sign -1 -> +angle
    assert after['wrist_lift'] < before['wrist_lift']           # d-pad up = -angle
    assert after['claw'] > before['claw']                       # RT closes
    assert after['wrist_turn'] == before['wrist_turn']          # untouched joint


def test_teleop_ignores_input_until_awake_and_deadzone():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(axes={'lx': 1.0}), 0.05)               # asleep: nothing happens
    assert arm._pose is None
    tele.step(InputState(pressed={'square'}), 0.05)
    before = arm.get_pose()
    tele.step(InputState(axes={'lx': 0.1}), 0.05)               # inside deadzone
    assert arm.get_pose() == before


def test_teleop_limits_hold():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(pressed={'square'}), 0.05)
    run_teleop_ticks(tele, [InputState(axes={'rt': 1.0})] * 200)
    assert arm.get_pose()['claw'] == 120


def test_teleop_record_waypoint_replay_exit():
    arm, clock = make_arm()
    out = tempfile.mkdtemp()
    tele = Teleop(arm, out_dir=out, clock=clock)
    tele.step(InputState(pressed={'square'}), 0.05)
    tele.step(InputState(pressed={'cross'}), 0.05)              # waypoint
    tele.step(InputState(pressed={'circle'}), 0.05)             # start recording
    for _ in range(10):
        clock.t += 0.05
        tele.step(InputState(axes={'lx': 1.0}), 0.05)
    tele.step(InputState(pressed={'circle'}), 0.05)             # stop + save
    assert tele.last_saved and os.path.exists(tele.last_saved)
    rec = load_recording(tele.last_saved, JOINT_NAMES)
    assert len(rec.samples) >= 10 and len(rec.waypoints) == 1
    arm.move_to({'shoulder_turn': 60}, 0.5)
    tele.step(InputState(pressed={'start'}), 0.05)              # replay last
    assert arm.get_pose()['shoulder_turn'] > 60
    assert tele.step(InputState(pressed={'triangle'}), 0.05) is True    # first press only arms
    assert tele.step(InputState(pressed={'triangle'}), 0.05) is False   # second quits
    assert not arm.awake


def test_exit_needs_double_press_within_window():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock, exit_window=3.0)
    tele.step(InputState(pressed={'square'}), 0.05)
    assert tele.step(InputState(pressed={'triangle'}), 0.05) is True
    clock.t += 10
    assert tele.step(InputState(pressed={'triangle'}), 0.05) is True    # too late: re-armed
    assert arm.awake


class FakeCamera:
    def __init__(self, name):
        self.name = name
        self.released = False
        self.reads = 0

    def read(self):
        self.reads += 1
        return f'{self.name}-frame-{self.reads}'

    def save(self, path, frame):
        with open(path, 'w') as f:
            f.write(frame)
        return True

    def release(self):
        self.released = True


def test_teleop_saves_frames_from_all_cameras():
    arm, clock = make_arm()
    out = tempfile.mkdtemp()
    cams = {'csi': FakeCamera('csi'), 'usb': FakeCamera('usb')}
    tele = Teleop(arm, out_dir=out, clock=clock, cameras=cams, frame_every=4)
    tele.step(InputState(pressed={'square'}), 0.05)
    tele.step(InputState(pressed={'circle'}), 0.05)             # start recording
    for _ in range(12):
        clock.t += 0.05
        tele.step(InputState(axes={'lx': 1.0}), 0.05)
    tele.step(InputState(pressed={'circle'}), 0.05)             # stop + save
    rec = load_recording(tele.last_saved, JOINT_NAMES)
    by_cam = {}
    for t, path, cam in rec.frames:
        by_cam.setdefault(cam, []).append(path)
        assert os.path.exists(os.path.join(out, path)), path
    assert set(by_cam) == {'csi', 'usb'} and len(by_cam['csi']) == len(by_cam['usb']) >= 3
    assert all('/csi/' in p or os.sep + 'csi' + os.sep in p for p in by_cam['csi'])
    tele.shutdown()
    assert all(c.released for c in cams.values())


def test_camera_pipelines():
    from handservos.hardware.camera import csi_pipeline, usb_pipeline
    p = csi_pipeline(sensor_id=1, exposure_compensation=1)
    assert 'nvarguscamerasrc sensor-id=1 exposurecompensation=1' in p
    assert p.endswith('appsink drop=true max-buffers=1 sync=false')
    u = usb_pipeline('/dev/video3', mjpg=True)
    assert 'v4l2src device=/dev/video3' in u and 'jpegdec' in u
    assert u.endswith('appsink drop=true max-buffers=1 sync=false')
    assert 'image/jpeg' not in usb_pipeline()
    # both cameras default to 1280x720 (CSI captures in the 1280x720 sensor mode)
    assert 'width=1280, height=720, format=(string)BGRx' in csi_pipeline()
    assert 'width=1280, height=720, framerate=30/1' in csi_pipeline()
    assert 'width=1920, height=1080, framerate=30/1' in csi_pipeline(capture_width=1920, capture_height=1080)
    assert 'video/x-raw, width=1280, height=720, framerate=30/1' in usb_pipeline()


def test_gst_camera_background_reader_rotate_and_release():
    try:
        import numpy as np
        import cv2  # noqa: F401
    except ImportError:
        print('   (skipped: needs numpy + cv2)')
        return
    import time
    from handservos.hardware.camera import GstCamera

    class FakeCapture:
        def __init__(self, ok=True):
            self.ok = ok
            self.n = 0
            self.released = False

        def isOpened(self):
            return self.ok

        def read(self):
            time.sleep(0.005)
            self.n += 1
            return True, np.full((4, 6, 3), self.n % 255, np.uint8)

        def release(self):
            self.released = True

    cap = FakeCapture()
    cam = GstCamera('pipeline', name='fake', rotate=90, capture_factory=lambda p: cap)
    time.sleep(0.1)
    t0 = time.time()
    f1 = cam.read()
    assert time.time() - t0 < 0.05              # returns immediately, never blocks
    assert f1.shape == (6, 4, 3)                # 90 degree rotation swaps h and w
    time.sleep(0.05)
    f2 = cam.read()
    assert f2[0, 0, 0] != f1[0, 0, 0] and cam.frames_received > 2   # keeps updating
    cam.release()
    assert cap.released
    try:
        GstCamera('p', capture_factory=lambda p: FakeCapture(ok=False))
        assert False, 'should have raised'
    except RuntimeError as e:
        assert 'Unable to open' in str(e)


def test_pca9685_address_option():
    from handservos.teleop.run_teleop import parse_args
    assert parse_args([]).pca9685_address == 0x43                     # default, not required
    assert parse_args(['--pca9685-address', '0x41']).pca9685_address == 0x41
    assert parse_args(['--pca9685-address', '41']).pca9685_address == 0x41   # always hex
    assert parse_args(['--sim', '--test-pad']).pca9685_address == 0x43


if __name__ == '__main__':
    tests = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    for t in tests:
        t()
        print(f'ok  {t.__name__}')
    print(f'{len(tests)} passed')


def test_manual_setup_jogs_before_wake_then_wakes_from_there():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock, manual_setup=True)
    assert not arm.awake and arm.get_pose()['shoulder_turn'] == REST_POSE['shoulder_turn']
    assert arm.backend.writes == 0                              # no rest jump at startup
    before = arm.get_pose()['shoulder_turn']
    for _ in range(10):
        tele.step(InputState(axes={'lx': 1.0}), 0.05)           # jog while asleep
    assert arm.get_pose()['shoulder_turn'] < before             # lx sign is -1
    assert set(arm.backend.angles) == {'shoulder_turn'}         # only the jogged joint written
    assert not arm.awake
    tele.step(InputState(pressed={'circle'}), 0.05)             # record needs wake
    assert not tele.recorder.recording
    tele.step(InputState(pressed={'square'}), 0.05)             # wake
    assert arm.awake and not tele.setup_mode
    ref, _ = make_arm()
    ref.wake()                                                  # wake from the rest pose
    assert arm.get_pose() == ref.get_pose()                     # same end pose


def test_no_jogging_before_wake_without_manual_setup():
    arm, clock = make_arm()
    tele = Teleop(arm, out_dir=tempfile.mkdtemp(), clock=clock)
    tele.step(InputState(axes={'lx': 1.0}), 0.05)
    assert arm.get_pose_or_none() is None


def test_convert_alignment_and_missing_camera():
    from handservos.data.convert_to_lerobot import build_episode
    from handservos.core.recorder import Recorder
    r = Recorder(JOINT_NAMES, 20.0)
    r.start(0.0)
    for k in range(40):
        pose = dict(REST_POSE)
        pose['shoulder_turn'] = 90 + k
        t = r.add_sample(pose, k * 0.05)
        if k % 4 == 1:
            r.add_frame(t, f'f/{k:06d}.jpg', 'usb')
    times, states, actions, paths = build_episode(r.rec, 20.0, ['usb'])
    assert times[0] == 0.0 and len(states) == len(actions) == len(paths['usb'])
    assert states[0][1] == 91                      # first step is at the first frame (k=1)
    assert actions[0] == states[1] and actions[-1] == states[-1]
    assert paths['usb'][0] == paths['usb'][1] == paths['usb'][3] == 'f/000001.jpg'
    assert paths['usb'][4] == 'f/000005.jpg'       # newest frame at or before the step
    assert build_episode(r.rec, 20.0, ['csi']) is None


def test_demo_video_episode_choice():
    from handservos.video.make_demo_video import choose_episodes
    assert choose_episodes([75.0] * 50, 150) == [0, 25]            # spread across the folder
    assert choose_episodes([75.0] * 1, 150) == [0]
    assert choose_episodes([75.0] * 50, 150, explicit=[3, 7]) == [3, 7]
