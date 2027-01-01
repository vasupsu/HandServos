"""Gamepad teleop for the 6-DOF arm (refactored version of servoPlay_HandServos.py).

    python -m handservos.teleop.run_teleop                    # real arm (PCA9685 at I2C address 0x43)
    python -m handservos.teleop.run_teleop --pca9685-address 0x41   # board at a different I2C address (hex)
    python -m handservos.teleop.run_teleop --sim              # fake servos, real gamepad (check the mapping)
    python -m handservos.teleop.run_teleop --test-pad         # print what your gamepad reports
    python -m handservos.teleop.run_teleop --cameras csi usb  # also save frames from both cameras while recording
    python -m handservos.teleop.run_teleop --replay FILE      # file used by the replay button (start)

Controls (edit CONTROLS in teleop.py):
    Y (square)       wake the arm          X (triangle) twice: sleep and quit
    B (circle)    start/stop recording  A (cross): waypoint
    start (start): replay (last recording, or --replay FILE)
    left stick     shoulder turn / lift  right stick     elbow lift
    d-pad up/down  wrist lift            d-pad left/right  wrist turn
    LT / RT        claw open / close
"""
import argparse
import sys
import time

from handservos.core.arm import Arm, PCA9685Backend, SimBackend
from handservos.teleop.teleop import ApproxengInput, CONTROLS, Teleop

TEST_AXES = ['lx', 'ly', 'rx', 'ry', 'lt', 'rt', 'dx', 'dy']
TEST_BUTTONS = ['l1', 'r1', 'dup', 'ddown', 'dleft', 'dright', 'start', 'select',
                'home', 'square', 'circle', 'triangle', 'cross']


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--sim', action='store_true', help='use fake servos')
    p.add_argument('--cameras', nargs='+', choices=['csi', 'usb'], default=[],
                   help='save frames from these cameras while recording')
    p.add_argument('--camera-warmup', type=float, default=5.0,
                   help='seconds to let auto-exposure settle after opening cameras')
    p.add_argument('--usb-device', default='/dev/video1')
    p.add_argument('--usb-rotate', type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument('--usb-mjpg', action='store_true', help='request MJPEG from the USB camera')
    p.add_argument('--csi-sensor', type=int, default=0)
    p.add_argument('--frame-every', type=int, default=4,
                   help='save camera frames every N control ticks (20 Hz / N)')
    p.add_argument('--frame-size', type=lambda v: tuple(int(x) for x in v.lower().split('x')),
                   metavar='WxH', default=None,
                   help='shrink the saved camera pictures, e.g. 640x360 (training uses 320x180; '
                        'smaller files and faster saving). Default: as captured')
    p.add_argument('--manual-setup', action='store_true',
                   help='before waking, jog the joints with the gamepad (nothing is commanded '
                        'until you move one); press the wake button to run the wake '
                        'sequence from that position')
    p.add_argument('--replay', metavar='FILE', help='recording to replay with the replay button')
    p.add_argument('--out-dir', default='recordings')
    p.add_argument('--rate', type=float, default=20.0, help='control loop Hz')
    p.add_argument('--deadzone', type=float, default=0.15)
    p.add_argument('--test-pad', action='store_true')
    p.add_argument('--pca9685-address', type=lambda x: int(x, 16), default=0x43, metavar='HEX',
                   help='I2C address of the PCA9685 in hex, e.g. 0x43 or 43 (default: 0x43; '
                        'not used with --sim or --test-pad)')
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

    if args.sim:
        backend = SimBackend()
    else:
        print(f'Using PCA9685 address {args.pca9685_address:#04x}')
        backend = PCA9685Backend(address=args.pca9685_address)
    arm = Arm(backend)
    cameras = {}
    if args.cameras:
        from handservos.hardware.camera import open_cameras
        cameras = open_cameras(
            args.cameras, warmup=args.camera_warmup,
            csi_kw={'sensor_id': args.csi_sensor},
            usb_kw={'device': args.usb_device, 'rotate': args.usb_rotate,
                    'mjpg': args.usb_mjpg})
    teleop = Teleop(arm, CONTROLS, deadzone=args.deadzone, out_dir=args.out_dir,
                    rate_hz=args.rate, cameras=cameras, replay_path=args.replay,
                    frame_every=args.frame_every, frame_size=args.frame_size,
                    manual_setup=args.manual_setup)

    period = 1.0 / args.rate
    gamepad_lost = False
    try:
        with ControllerResource() as joystick:
            print(f'Found gamepad {type(joystick).__name__}')
            if args.test_pad:
                test_pad(joystick)
                return 0
            adapter = ApproxengInput(joystick, CONTROLS['axes'], CONTROLS['held'],
                                     CONTROLS['actions'])
            print('Y (square): wake | X (triangle) twice: sleep and quit | '
                  'B (circle): record | A (cross): waypoint | start: replay')
            last = time.monotonic()
            gamepad_lost = True            # until the loop ends by a normal exit
            while joystick.connected:
                tick = time.monotonic()
                dt = min(tick - last, 0.1)    # a long blocking move must not cause a jump
                last = tick
                if not teleop.step(adapter.read(), dt):
                    gamepad_lost = False
                    break
                time.sleep(max(0.0, period - (time.monotonic() - tick)))
            print('Done' if joystick.connected else 'Connection to gamepad lost')
    except IOError:
        print('Gamepad lost' if gamepad_lost else 'Unable to find any gamepad')
        if not gamepad_lost:
            return 1
    except KeyboardInterrupt:
        gamepad_lost = False
        print('Interrupted (arm left where it is)')
    finally:
        if gamepad_lost and arm.awake:
            print('Gamepad lost: moving arm to sleep pose')
            try:
                arm.sleep_pose()
            except Exception as e:          # never let this hide the shutdown below
                print(f'Could not move arm to sleep pose: {e}')
        teleop.shutdown()
    return 0


if __name__ == '__main__':
    sys.exit(main())
