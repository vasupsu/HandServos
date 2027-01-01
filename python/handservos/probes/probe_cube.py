"""Does the policy find the cube?  (run on the Mac, same venv as the server)

    python -m handservos.probes.probe_cube --checkpoint PATH/TO/pretrained_model --recordings ../recordings_1227_0413 --device cpu

Every demo starts from the same pose, so at the start the joint angles say nothing about where
the cube is; the plan can only depend on the camera images.  For each demo the policy gets the
start pose and the first camera images and plans the next 2 s.  That plan is compared with how
far the demo really had to move to reach the grasp pose (shoulder_turn = left/right,
shoulder_lift and elbow_lift = reach).  A policy that sees the cube plans moves that follow
the demo's grasp pose; one that does not plans the same move every time.

All demos were in the training set, so this is the best case: a policy that fails here cannot
find the cube anywhere, and one that passes may still fail on new cube positions.
"""
import argparse
import glob
import os
import sys

import numpy as np

from handservos.data.analyze_demos import claw_events
from handservos.core.arm import JOINT_NAMES
from handservos.probes.probe_carry import corr, state_at
from handservos.core.recorder import load_recording

CHECK = ['shoulder_turn', 'shoulder_lift', 'elbow_lift']
WAKE_POSE = [70, 90, 40, 80, 30, 1]      # claw, shoulder_turn, shoulder_lift, elbow, wrist_lift, wrist_turn


def cube_stats(plan, true):
    """plan, true: per-demo change of one joint (deg).  Returns how well plan follows true."""
    plan, true = np.asarray(plan, dtype=float), np.asarray(true, dtype=float)
    return {'corr': corr(plan, true),
            'mae_plan': float(np.abs(plan - true).mean()),
            'mae_mean': float(np.abs(true.mean() - true).mean()),    # "always the average"
            'plan_std': float(plan.std()), 'true_std': float(true.std())}


def verdict(stats):
    c = [s['corr'] for s in stats.values()]
    if any(np.isnan(x) for x in c):
        return 'the plan hardly changes between demos: the policy does not react to the cube'
    if c[0] > 0.7 and min(c) > 0.5:
        return 'the plan follows the cube position in every joint checked'
    if c[0] < 0.3:
        return 'the plan does not follow the cube position (left/right)'
    return 'the plan follows the cube only partly'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--recordings', required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    p.add_argument('--demos', type=int, default=30)
    p.add_argument('--fixed-start', action='store_true',
                   help='give the policy the same wake pose for every demo (the recorded start '
                        'poses differ a little), so only the images can tell it where the cube is')
    args = p.parse_args(argv)

    from handservos.policy.policy_server import ACTRunner
    from handservos.probes.probe_policy import load_demo
    runner = ACTRunner(args.checkpoint, args.device, 40)      # plan the full 2 s chunk
    files = sorted(glob.glob(os.path.join(args.recordings, 'rec_*.json')))
    step = max(1, len(files) // max(1, args.demos))
    idx = [JOINT_NAMES.index(n) for n in CHECK]
    rows = []
    for f in files[::step]:
        d = load_demo(f, args.recordings, runner.cameras, runner.image_size)
        if not d:
            continue
        rec = load_recording(f, JOINT_NAMES)
        t = np.array([r[0] for r in rec.samples])
        cols = [rec.joints.index(n) + 1 for n in JOINT_NAMES]
        P = np.array([[r[c] for c in cols] for r in rec.samples], dtype=float)
        ev = claw_events(t, P[:, 0])
        state, images = d['at'](0.0)
        if args.fixed_start:
            state = list(WAKE_POSE)
        plan = np.array(runner.act(list(state), images)) - np.array(state)
        true = state_at(t, P, t[ev[0]]) - np.array(state)
        rows.append({'name': d['name'][4:-5], 'state': state,
                     'plan': plan[-1, idx], 'true': true[idx], 'moves': np.abs(plan).max()})
        if len(rows) >= args.demos:
            break
    if len(rows) < 4:
        print('Need at least 4 usable demos')
        return 1
    starts = np.array([r['state'] for r in rows])
    print(f'start poses differ between demos by at most {np.ptp(starts, axis=0).max():.1f} deg\n')
    head = ''.join(f'{n[:11]:>11s} true  plan ' for n in CHECK)
    print(f'{"demo":16s}{head}')
    for r in rows:
        print(f'{r["name"]:16s}' + ''.join(f'{r["true"][k]:+17.0f}{r["plan"][k]:+7.0f}'
                                           for k in range(len(CHECK))))
    stats = {n: cube_stats([r['plan'][k] for r in rows], [r['true'][k] for r in rows])
             for k, n in enumerate(CHECK)}
    print(f'\n{len(rows)} demos.  Plan = planned change after 2 s; true = change to the grasp pose.')
    for n, s in stats.items():
        print(f'{n:14s} correlation {s["corr"]:+.2f}   error of the plan {s["mae_plan"]:.1f} deg vs '
              f'{s["mae_mean"]:.1f} deg for "always the average"   (spread of plan {s["plan_std"]:.1f}, '
              f'of the demos {s["true_std"]:.1f})')
    print('->', verdict(stats))
    return 0


if __name__ == '__main__':
    sys.exit(main())
