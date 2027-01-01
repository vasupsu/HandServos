"""Does the policy aim the carry at the dish?  (run on the Mac, same venv as the server)

    python -m handservos.probes.probe_carry --checkpoint PATH/TO/pretrained_model --recordings ../recordings_1227_0413 --device cpu

For every demo it takes the moment just before the arm starts to turn towards the dish
(after the grasp) and asks the policy for the next 2 s, giving it the joint angles of demo i
and the camera images of demo j (j = i itself and a few other demos).  It then checks whether
the planned shoulder_turn change follows what demo i did (the joint angles decide the
direction) or what demo j did (the images decide, i.e. the policy finds the dish).
"""
import argparse
import glob
import os
import sys

import numpy as np

from handservos.data.analyze_demos import claw_events
from handservos.core.arm import JOINT_NAMES
from handservos.core.recorder import load_recording

TURN = JOINT_NAMES.index('shoulder_turn')
LIFT = JOINT_NAMES.index('shoulder_lift')


def carry_start(t, P, t_grasp, move=3.0, settle=0.5, joint=None):
    """First time after the grasp that a non-claw joint (or only `joint`) is `move` deg away
    from where it was `settle` s after the grasp started.  P columns follow JOINT_NAMES.
    None if it never happens."""
    t = np.asarray(t)
    P = np.asarray(P, dtype=float)
    start = int(np.searchsorted(t, t_grasp + settle))
    if start >= len(t):
        return None
    ref = P[start]
    cols = slice(1, None) if joint is None else [joint]
    dev = np.abs(P[start:, cols] - ref[cols]).reshape(len(t) - start, -1).max(axis=1)
    k = np.nonzero(dev > move)[0]
    return float(t[start + k[0]]) if len(k) else None


def state_at(t, P, when):
    return np.asarray(P, dtype=float)[min(len(t) - 1, max(0, np.searchsorted(t, when)))]


def corr(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.std() < 1e-9 or b.std() < 1e-9:
        return float('nan')
    return float(np.corrcoef(a, b)[0, 1])


def pair_stats(plans, true_state, true_image):
    """plans[k]: planned shoulder_turn change when the joint angles of demo i and the images
    of demo j were given.  true_state[k] / true_image[k]: what demo i / demo j really did."""
    return {'n': len(plans), 'corr_state': corr(plans, true_state),
            'corr_image': corr(plans, true_image)}


def verdict(s):
    cs, ci = s['corr_state'], s['corr_image']
    if np.isnan(cs) or np.isnan(ci):
        return 'the plan does not vary: no information about the dish direction'
    if cs > ci + 0.2:
        return ('the turn direction follows the JOINT ANGLES, not the dish in the images '
                '(the policy looks up a similar demo by pose)')
    if ci > cs + 0.2:
        return 'the turn direction follows the IMAGES: the policy finds the dish'
    return 'the turn direction follows neither clearly'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--recordings', required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    p.add_argument('--demos', type=int, default=20)
    p.add_argument('--others', type=int, default=3, help='other demos to take images from')
    args = p.parse_args(argv)

    from handservos.policy.policy_server import ACTRunner
    from handservos.probes.probe_policy import load_demo
    runner = ACTRunner(args.checkpoint, args.device, 40)      # plan the full 2 s chunk
    files = sorted(glob.glob(os.path.join(args.recordings, 'rec_*.json')))
    step = max(1, len(files) // max(1, args.demos))
    rows = []
    for f in files[::step]:
        d = load_demo(f, args.recordings, runner.cameras, runner.image_size)
        rec = load_recording(f, JOINT_NAMES)
        if not d:
            continue
        t = np.array([r[0] for r in rec.samples])
        cols = [rec.joints.index(n) + 1 for n in JOINT_NAMES]
        P = np.array([[r[c] for c in cols] for r in rec.samples], dtype=float)
        ev = claw_events(t, P[:, 0])
        tc = carry_start(t, P, t[ev[0]], joint=TURN)
        if tc is None:
            continue
        tm = tc - 0.3                    # just before the demo starts to turn
        s0 = state_at(t, P, tm)
        true = float(state_at(t, P, tm + 1.95)[TURN] - s0[TURN])
        rel = (float(state_at(t, P, t[ev[1]])[TURN] - s0[TURN]) if len(ev) > 1 else None)
        state, images = d['at'](tm)
        rows.append({'name': d['name'][4:-5], 'tm': tm, 'state': state, 'images': images,
                     'true': true, 'release': rel})
        if len(rows) >= args.demos:
            break
    if len(rows) < 4:
        print('Need at least 4 usable demos')
        return 1
    print(f'{"demo":16s} {"moment":>7s} {"true turn":>10s} {"plan, own":>10s} '
          f'{"plan, other images":>19s} {"turn to release":>16s}')
    plans, t_state, t_image, own_plan, own_true = [], [], [], [], []
    for i, r in enumerate(rows):
        oth = []
        for k in range(0, args.others + 1):             # k = 0: the demo's own images
            j = rows[(i + k) % len(rows)]
            p = float(np.array(runner.act(list(r['state']), j['images']))[-1, TURN]
                      - r['state'][TURN])
            if k == 0:
                own_plan.append(p)
                own_true.append(r['true'])
            else:                      # pairs with its own images would count for both sides
                plans.append(p)
                t_state.append(r['true'])
                t_image.append(j['true'])
                oth.append(p)
        rt = '' if r['release'] is None else f'{r["release"]:+.0f}'
        print(f'{r["name"]:16s} {r["tm"]:6.1f}s {r["true"]:+10.1f} {own_plan[-1]:+10.1f} '
              f'{np.mean(oth):+19.1f} {rt:>16s}')
    s = pair_stats(plans, t_state, t_image)
    print(f'\n{len(rows)} demos, {s["n"]} mixed (joint angles of one demo, images of another) pairs.')
    print(f'own joint angles + own images: planned turn vs what the demo did: '
          f'correlation {corr(own_plan, own_true):.2f}')
    print(f'plan vs what the demo owning the JOINT ANGLES did: {s["corr_state"]:.2f}')
    print(f'plan vs what the demo owning the IMAGES did:       {s["corr_image"]:.2f}')
    print('->', verdict(s))
    return 0


if __name__ == '__main__':
    sys.exit(main())
