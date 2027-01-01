"""Does the policy look at the camera images, or only at the joint angles?

Run on the Mac, in the LeRobot environment (same flags as policy_server.py):

    python -m handservos.probes.probe_policy --checkpoint PATH/TO/pretrained_model --recordings ../recordings_1227_0413 --device cpu

It takes real moments from your demos (mid-approach, just before the grasp, 2.5 s after the
grasp) and asks the policy what to do while changing ONE input at a time:
  image swap  : same joint angles, camera images from another demo at the same moment
  state swap  : same images, joint angles from another demo at the same moment
  blank image : same joint angles, grey images
The change is measured on the planned MOTION (planned action minus current angles, in
degrees, averaged over the 20 played steps), so it is comparable across the tests.
If the image tests change the motion far less than the state swap does, the policy is
mostly steering by its joint angles and barely using the cameras.
"""
import argparse
import bisect
import glob
import os
import sys

import numpy as np

from handservos.data.analyze_demos import claw_events
from handservos.core.arm import JOINT_NAMES
from handservos.core.recorder import load_recording

MOMENTS = [('mid-approach', 'half of the way to the grasp'),
           ('before grasp', '0.3 s before the claw starts to close'),
           ('after grasp', '2.5 s after the claw starts to close')]


def motion(runner, state, images):
    """Planned motion: the action chunk minus the current angles (steps x joints)."""
    return np.array(runner.act(list(state), images), dtype=float) - np.array(state, dtype=float)


def evaluate(runner, items, swaps=3):
    """items: [(state, {camera: HxWx3 uint8})] taken at the same phase of different demos."""
    n = len(items)
    base = [motion(runner, s, im) for s, im in items]
    d_img, d_state, d_blank, s_diff = [], [], [], []
    for i, (s_i, im_i) in enumerate(items):
        for k in range(1, swaps + 1):
            j = (i + k) % n
            if j == i:
                continue
            s_j, im_j = items[j]
            d_img.append(np.abs(motion(runner, s_i, im_j) - base[i]).mean())
            d_state.append(np.abs(motion(runner, s_j, im_i) - base[i]).mean())
            s_diff.append(np.abs(np.array(s_i) - np.array(s_j)).mean())
        grey = {c: np.full_like(v, 128) for c, v in im_i.items()}
        d_blank.append(np.abs(motion(runner, s_i, grey) - base[i]).mean())
    med = lambda a: float(np.median(a)) if len(a) else float('nan')
    return {'n': n, 'image_swap': med(d_img), 'state_swap': med(d_state),
            'blank': med(d_blank), 'state_diff': med(s_diff),
            'planned': med([np.abs(b).mean() for b in base]),
            'plan_claw': med([b[-1, 0] for b in base]),
            'plan_lift': med([b[-1, JOINT_NAMES.index('shoulder_lift')] for b in base])}


def verdict(r):
    if not (r['state_swap'] > 0):
        return 'no effect from any input'
    ratio = r['image_swap'] / r['state_swap']
    if ratio < 0.3:
        return f'images matter little (image swap = {ratio:.0%} of the state swap)'
    if ratio < 0.7:
        return f'images matter somewhat (image swap = {ratio:.0%} of the state swap)'
    return f'images matter about as much as the pose (image swap = {ratio:.0%} of the state swap)'


def load_demo(path, folder, cams, size):
    from handservos.data.convert_to_lerobot import load_image
    rec = load_recording(path, JOINT_NAMES)
    if len(rec.samples) < 2 or not rec.frames:
        return None
    order = [rec.joints.index(n) + 1 for n in JOINT_NAMES]
    times = [row[0] for row in rec.samples]
    claw = [row[rec.joints.index('claw') + 1] for row in rec.samples]
    ev = claw_events(np.array(times), np.array(claw))
    if not ev:
        return None
    by_cam = {}
    for row in rec.frames:
        by_cam.setdefault(row[2] if len(row) > 2 else 'cam', []).append((row[0], row[1]))
    if any(c not in by_cam for c in cams):
        return None
    t_g = times[ev[0]]

    def at(t):
        t = min(max(t, 0.0), times[-1])
        i = max(0, bisect.bisect_right(times, t) - 1)
        state = [rec.samples[i][c] for c in order]
        images = {}
        for c in cams:
            fr = sorted(by_cam[c])
            j = max(0, bisect.bisect_right([f[0] for f in fr], t) - 1)
            images[c] = load_image(os.path.join(folder, fr[j][1]), size)
        return state, images

    return {'name': os.path.basename(path), 'at': at, 'moments':
            [0.5 * t_g, t_g - 0.3, t_g + 2.5]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--recordings', required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    p.add_argument('--demos', type=int, default=10, help='how many demos to use (default 10)')
    p.add_argument('--swaps', type=int, default=3)
    args = p.parse_args(argv)

    from handservos.policy.policy_server import ACTRunner
    runner = ACTRunner(args.checkpoint, args.device)
    files = sorted(glob.glob(os.path.join(args.recordings, 'rec_*.json')))
    step = max(1, len(files) // max(1, args.demos))
    demos = []
    for f in files[::step]:
        d = load_demo(f, args.recordings, runner.cameras, runner.image_size)
        if d:
            demos.append(d)
        if len(demos) >= args.demos:
            break
    if len(demos) < 3:
        print('Need at least 3 usable demos with frames')
        return 1
    print(f'{len(demos)} demos: {[d["name"][4:-5] for d in demos]}\n')
    for m, (label, what) in enumerate(MOMENTS):
        items = [d['at'](d['moments'][m]) for d in demos]
        r = evaluate(runner, items, args.swaps)
        print(f'{label} ({what})')
        print(f'  planned motion (mean |deg| over 20 steps): {r["planned"]:.1f}   '
              f'last-step claw {r["plan_claw"]:+.1f}, shoulder_lift {r["plan_lift"]:+.1f}')
        print(f'  change of the plan when the IMAGES come from another demo: {r["image_swap"]:.2f}')
        print(f'  change of the plan when the JOINT ANGLES come from another demo: '
              f'{r["state_swap"]:.2f}   (angles differ by {r["state_diff"]:.0f} deg on average)')
        print(f'  change of the plan with grey images: {r["blank"]:.2f}')
        print(f'  -> {verdict(r)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
