"""Run a trained policy on the arm (Jetson side).  The policy itself runs on another
machine (policy_server.py, e.g. your Mac); this script only needs the packages the
teleop already uses (cv2 with GStreamer, numpy, Jetson.GPIO / PCA9685 libraries).

    python -m handservos.policy.run_policy --server http://MAC_IP:8000 --pca9685-address 0x42 --cameras csi usb
    python -m handservos.policy.run_policy --server http://127.0.0.1:8000 --sim --cameras csi usb   # no servos
    python -m handservos.policy.run_policy ... --gamepad-stop     # gamepad disconnect or X (triangle) = stop

What it does (mirrors how the demos were recorded):
  1. wakes the arm exactly like run_teleop.py (assumes it was left at the rest pose),
  2. waits for Enter,
  3. every n_action_steps ticks (20 ticks = 1 s) grabs one frame per camera, resizes it
     (INTER_AREA, same as the converter), sends frames + commanded joint angles to the
     server and plays the returned actions at --rate Hz through Arm (same limits),
  4. stops after --max-seconds, on Ctrl-C (arm stays where it is), or on the gamepad stop
     (arm goes to the sleep pose).

Each tick's move is also limited to --max-step-deg, so a bad prediction cannot slam a joint.
"""
import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request

from handservos.core.arm import Arm, JOINT_NAMES, PCA9685Backend, SimBackend


def http_json(url, payload=None, timeout=10.0):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def resize_frame(frame, size):
    """BGR frame -> BGR frame resized to size=(W, H) with INTER_AREA (as the converter does)."""
    import cv2
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def save_frames(folder, t, state, frames, size):
    """Save exactly the images the server receives (resized, BGR PNG) plus the state."""
    import cv2
    os.makedirs(folder, exist_ok=True)
    stamp = f't{t:07.2f}'
    for c, f in frames.items():
        cv2.imwrite(os.path.join(folder, f'{stamp}_{c}.png'), resize_frame(f, size))
    with open(os.path.join(folder, 'states.jsonl'), 'a') as fh:
        fh.write(json.dumps({'t': round(t, 2), 'state': [round(float(x), 2) for x in state],
                             'images': [f'{stamp}_{c}.png' for c in frames]}) + '\n')


def encode_frame(frame, size):
    """BGR frame -> base64 PNG of the BGR image resized to size=(W, H) (INTER_AREA)."""
    import cv2
    small = resize_frame(frame, size)
    ok, buf = cv2.imencode('.png', small)
    if not ok:
        raise RuntimeError('PNG encoding failed')
    return base64.b64encode(buf.tobytes()).decode()


def request_actions(server, state, frames, size, timeout=10.0):
    """Send the observation, return (actions [[6]*N], server latency)."""
    payload = {'state': [float(x) for x in state],
               'images': {c: encode_frame(f, size) for c, f in frames.items()}}
    try:
        resp = http_json(server.rstrip('/') + '/act', payload, timeout)
    except urllib.error.HTTPError as e:
        msg = e.read().decode(errors='replace')
        raise RuntimeError(f'server rejected the request: {msg}')
    return resp['actions'], resp.get('latency', 0.0)


def limit_step(current, target, max_step):
    """Move each joint at most max_step degrees toward target.  Returns (pose, limited)."""
    out, limited = {}, False
    for n in JOINT_NAMES:
        d = target[n] - current[n]
        if abs(d) > max_step:
            d = max_step if d > 0 else -max_step
            limited = True
        out[n] = current[n] + d
    return out, limited


class Stopper:
    """Optional emergency stop from the gamepad (disconnect, or X / triangle)."""

    def __init__(self, joystick):
        self.js = joystick

    def should_stop(self):
        if not self.js.connected:
            return 'gamepad disconnected'
        try:
            presses = self.js.check_presses()
            if getattr(presses, 'triangle', False):
                return 'stop button pressed'
        except Exception:
            pass
        return None


def run(args, arm, cameras, stopper=None, clock=time.monotonic, sleep=time.sleep):
    """The control loop.  Returns a reason string; 'stop' reasons should sleep the arm."""
    health = http_json(args.server.rstrip('/') + '/health')
    size = tuple(health['image_size'])
    needed = health['cameras']
    missing = [c for c in needed if c not in cameras]
    if missing:
        raise SystemExit(f'The model needs cameras {needed}; start with --cameras '
                         f'{" ".join(needed)} (missing: {missing})')
    print(f'Server OK: cameras={needed} image_size={size} '
          f'actions per request={health["n_action_steps"]}')

    period = 1.0 / args.rate
    max_step = args.max_step_deg
    min_move = getattr(args, 'min_move_deg', 0.0)
    # `desired` is where the policy wants each joint (what it is told the arm's pose is).
    # With min_move > 0 a servo is only written once desired is min_move degrees away
    # from what it was last told, so slow creeping adds up to a move the servo can act on
    # instead of a stream of commands too small to overcome friction / load.
    desired = arm.get_pose()
    t_start = clock()
    ticks = 0
    while clock() - t_start < args.max_seconds:
        if stopper:
            why = stopper.should_stop()
            if why:
                return 'stop: ' + why
        frames = {}
        for c in needed:
            f = cameras[c].read()
            if f is None:
                raise RuntimeError(f'camera {c} has produced no frame')
            frames[c] = f
        state = [desired[n] for n in JOINT_NAMES]
        if getattr(args, 'save_frames', None):
            save_frames(args.save_frames, clock() - t_start, state, frames, size)
        actions, latency = request_actions(args.server, state, frames, size)
        last = actions[-1]
        reach = max(abs(a - s) for a, s in zip(last, state))     # how far it plans to go
        print(f't={clock() - t_start:5.1f}s  server {latency * 1000:4.0f} ms  '
              f'pose={[round(s) for s in state]}  claw {state[0]:.0f}->{last[0]:.0f}  '
              f'plans to move up to {reach:.1f} deg')
        for a in actions:
            tick = clock()
            if stopper:
                why = stopper.should_stop()
                if why:
                    return 'stop: ' + why
            target = dict(zip(JOINT_NAMES, a))
            desired, limited = limit_step(desired, target, max_step)
            desired = {n: arm.clamp(n, v) for n, v in desired.items()}
            if limited and args.verbose:
                print('  step limited')
            written = arm.get_pose()
            out = {n: v for n, v in desired.items() if abs(v - written[n]) >= min_move}
            if out:
                arm.set_pose(out)
            ticks += 1
            sleep(max(0.0, period - (clock() - tick)))
    return 'done'


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--server', required=True, help='e.g. http://192.168.2.1:8000')
    p.add_argument('--sim', action='store_true', help='fake servos')
    p.add_argument('--cameras', nargs='+', choices=['csi', 'usb'], default=['csi', 'usb'])
    p.add_argument('--camera-warmup', type=float, default=5.0)
    p.add_argument('--usb-device', default='/dev/video1')
    p.add_argument('--usb-rotate', type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument('--usb-mjpg', action='store_true')
    p.add_argument('--csi-sensor', type=int, default=0)
    p.add_argument('--pca9685-address', type=lambda x: int(x, 16), default=0x43, metavar='HEX')
    p.add_argument('--rate', type=float, default=20.0, help='control Hz (the demos: 20)')
    p.add_argument('--max-seconds', type=float, default=90.0,
                   help='stop after this long (the demos took about 75 s)')
    p.add_argument('--max-step-deg', type=float, default=5.0,
                   help='largest change of any joint per tick (teleop at full stick: 2.25)')
    p.add_argument('--min-move-deg', type=float, default=1.5, metavar='DEG',
                   help='only move a servo once the policy wants it at least this far from '
                        'where it was last sent (tiny commands do not move a loaded servo); '
                        '0 = send every tick.  Default 1.5')
    p.add_argument('--gamepad-stop', action='store_true',
                   help='gamepad disconnect or X (triangle) stops the run and sleeps the arm')
    p.add_argument('--no-sleep-at-end', action='store_true',
                   help='leave the arm where it is when the run ends')
    p.add_argument('--save-frames', metavar='DIR',
                   help='save every image sent to the server (as the model sees it: resized, '
                        'BGR PNG) and the state to DIR, one set per request (about 1/s), '
                        'to compare with the training images')
    p.add_argument('--verbose', action='store_true')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        health = http_json(args.server.rstrip('/') + '/health', timeout=5.0)
    except Exception as e:
        print(f'Cannot reach the policy server at {args.server}: {e}')
        return 1
    print('Server reachable:', health)

    backend = SimBackend() if args.sim else PCA9685Backend(address=args.pca9685_address)
    arm = Arm(backend)
    from handservos.hardware.camera import open_cameras
    cameras = open_cameras(
        args.cameras, warmup=args.camera_warmup, csi_kw={'sensor_id': args.csi_sensor},
        usb_kw={'device': args.usb_device, 'rotate': args.usb_rotate, 'mjpg': args.usb_mjpg})
    reason = 'error'
    try:
        print('Waking the arm (assumes it was left at the rest pose)...')
        arm.wake()
        input('Place the cube and the dish, then press Enter to start the policy '
              '(Ctrl-C stops and leaves the arm where it is) ')
        if args.gamepad_stop:
            from approxeng.input.selectbinder import ControllerResource
            with ControllerResource() as joystick:
                reason = run(args, arm, cameras, Stopper(joystick))
        else:
            reason = run(args, arm, cameras)
    except KeyboardInterrupt:
        reason = 'interrupted'
        print('Interrupted (arm left where it is)')
    except urllib.error.URLError as e:       # (an OSError too, so test it first)
        reason = f'error: lost the policy server ({e})'
        print(reason)
    except IOError as e:
        reason = 'stop: gamepad lost' if args.gamepad_stop else f'error: {e}'
        print(reason)
    finally:
        print('Finished:', reason)
        if arm.awake and not args.no_sleep_at_end and reason != 'interrupted':
            print('Moving arm to sleep pose')
            try:
                arm.sleep_pose()
            except Exception as e:
                print(f'Could not move arm to sleep pose: {e}')
        for c in cameras.values():
            c.release()
    return 0 if reason in ('done', 'interrupted') else 1


if __name__ == '__main__':
    sys.exit(main())
