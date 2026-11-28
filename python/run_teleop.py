"""Gamepad teleop for the 6-DOF arm (refactored version of servoPlay_HandServos.py).

    python run_teleop.py                    # real arm
    python run_teleop.py --sim              # fake servos, real gamepad (check the mapping)
    python run_teleop.py --test-pad         # print what your gamepad reports
    python run_teleop.py --camera           # also save camera frames while recording
    python run_teleop.py --replay FILE      # file used by the replay button (start)

Controls (edit CONTROLS in teleop.py):
    d-pad up       wake the arm          d-pad left x2   sleep and quit
    d-pad right    start/stop recording  d-pad down      save waypoint
    start          replay (last recording, or --replay FILE)
    left stick     shoulder turn / lift  right stick     wrist turn / elbow lift
    L1 / R1        wrist lift            LT / RT         claw open / close
"""
import argparse
import sys
import time

from arm import Arm, PCA9685Backend, SimBackend
from teleop import ApproxengInput, CONTROLS, Teleop

TEST_AXES = ['lx', 'ly', 'rx', 'ry', 'lt', 'rt', 'dx', 'dy']
TEST_BUTTONS = ['l1', 'r1', 'dup', 'ddown', 'dleft', 'dright', 'start', 'select',
                'home', 'square', 'circle', 'triangle', 'cross']


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sim', action='store_true', help='use fake servos')
    p.add_argument('--camera', action='store_true', help='save CSI camera frames while recording')
    p.add_argument('--replay', metavar='FILE', help='recording to replay with the replay button')
    p.add_argument('--out-dir', default='recordings')
    p.add_argument('--rate', type=float, default=20.0, help='control loop Hz')
    p.add_argument('--deadzone', type=float, default=0.15)
    p.add_argument('--test-pad', action='store_true')
    return p.parse_args(argv)


def test_pad(joystick):
    adapter = ApproxengInput(joystick, TEST_AXES, TEST_BUTTONS, TEST_BUTTONS)
    print('Move sticks / press buttons. Ctrl-C to stop.')
    while joystick.connected:
        s = adapter.read()
        parts = [f'{k}={v:+.2f}' for k, v in s.axes.items() if abs(v) > 0.05]
        parts += [f'held:{b}' for b in sorted(s.held)]
        parts += [f'pressed:{b}' for b in sorted(s.pressed)]
        if parts:
            print('  '.join(parts))
        time.sleep(0.1)


def main(argv=None):
    args = parse_args(argv)
    from approxeng.input.selectbinder import ControllerResource

    backend = SimBackend() if args.sim else PCA9685Backend()
    arm = Arm(backend)
    camera = None
    if args.camera:
        from camera import CsiCamera
        camera = CsiCamera()
    teleop = Teleop(arm, CONTROLS, deadzone=args.deadzone, out_dir=args.out_dir,
                    rate_hz=args.rate, camera=camera, replay_path=args.replay)

    period = 1.0 / args.rate
    try:
        with ControllerResource() as joystick:
            print(f'Found gamepad {type(joystick).__name__}')
            if args.test_pad:
                test_pad(joystick)
                return 0
            adapter = ApproxengInput(joystick, CONTROLS['axes'], CONTROLS['held'],
                                     CONTROLS['actions'])
            print('d-pad up: wake | d-pad left twice: sleep and quit | '
                  'd-pad right: record | d-pad down: waypoint | start: replay')
            last = time.monotonic()
            while joystick.connected:
                tick = time.monotonic()
                dt = min(tick - last, 0.1)    # a long blocking move must not cause a jump
                last = tick
                if not teleop.step(adapter.read(), dt):
                    break
                time.sleep(max(0.0, period - (time.monotonic() - tick)))
            print('Done' if joystick.connected else 'Connection to gamepad lost')
    except IOError:
        print('Unable to find any gamepad')
        return 1
    except KeyboardInterrupt:
        print('Interrupted (arm left where it is)')
    finally:
        teleop.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
