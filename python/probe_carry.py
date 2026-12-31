"""Does the policy aim the carry at the dish?  (run on the Mac, same venv as the server)

    python probe_carry.py --checkpoint PATH/TO/pretrained_model --recordings ../recordings_1227_0413 --device cpu

For every demo it picks the moment the arm starts to carry the cube (after the grasp), asks the
policy for the next 2 s with that demo's own camera images and joint angles, and compares the
planned shoulder_turn change with what the demo really did.  It also asks again with the
images of other demos (same joint angles).  Reading the result:
  * plan follows the demo (high correlation, error well below "always the average"):
    the policy finds the dish in the images; the live failure is a different problem.
  * plan is the same for every demo, or follows the images of another demo's dish poorly:
    the policy only learned an average carry direction and does not find the dish.
    Needs more demos / more varied dish positions, or a model with better visual features.
"""
import argparse
import glob
import os
import sys

import numpy as np

from analyze_demos import claw_events
from arm import JOINT_NAMES
from recorder import load_recording

TURN = JOINT_NAMES.index('shoulder_turn')
LIFT = JOINT_NAMES.index('shoulder_lift')


def carry_start(t, P, t_grasp, move=3.0, settle=0.5):
    """First time after the grasp that a non-claw joint is `move` deg away from where it
    was `settle` s after the grasp started.  P columns follow JOINT_NAMES.  None if never."""
    t = np.asarray(t)
    P = np.asarray(P, dtype=float)
    ref = P[np.searchsorted(t, t_grasp + settle)]
    start = np.searchsorted(t, t_grasp + settle)
    dev = np.abs(P[start:, 1:] - ref[1:]).max(axis=1)
    k = np.nonzero(dev > move)[0]
    return float(t[start + k[0]]) if len(k) else None


def state_at(t, P, when):
    return np.asarray(P, dtype=float)[min(len(t) - 1, max(0, np.searchsorted(t, when)))]


def summarize(true, plan, plan_other):
    """true / plan / plan_other: shoulder_turn change (deg) per demo."""
    true, plan, plan_other = (np.asarray(x, dtype=float) for x in (true, plan, plan_other))
    out = {'n': len(true),
           'true_std': float(true.std()), 'plan_std': float(plan.std()),
           'mae_plan': float(np.abs(plan - true).mean()),
           'mae_mean': float(np.abs(true.mean() - true).mean()),      # always-the-average
           'sign': float((np.sign(plan) == np.sign(true)).mean()),
           'corr': float(np.corrcoef(true, plan)[0, 1]) if plan.std() > 1e-9 and true.std() > 1e-9
           else float('nan'),
           'other_gap': float(np.abs(plan_other - plan).mean())}
    return out


def verdict(s):
    if not s['mae_plan'] < 0.7 * s['mae_mean']:
        return ('the plan is hardly better than always turning the average amount: '
                'the policy does not find the dish')
    return 'the plan follows each demo\'s dish direction'


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--recordings', required=True)
    p.add_argument('--device', choices=['cpu', 'mps', 'cuda'])
    p.add_argument('--demos', type=int, default=20)
    p.add_argument('--others', type=int, default=3, help='other demos to take images from')
    args = p.parse_args(argv)

    from policy_server import ACTRunner
    from probe_policy import load_demo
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
        tg = t[ev[0]]
        tc = carry_start(t, P, tg)
        if tc is None:
            continue
        s0 = state_at(t, P, tc)
        true = state_at(t, P, tc + 2.0) - s0
        rel = (state_at(t, P, t[ev[1]]) - s0) if len(ev) > 1 else None
        rows.append({'name': d['name'][4:-5], 'at': d['at'], 'tc': tc, 's0': s0, 'true': true,
                     'release_turn': None if rel is None else float(rel[TURN])})
        if len(rows) >= args.demos:
            break
    if len(rows) < 4:
        print('Need at least 4 usable demos')
        return 1
    for r in rows:
        state, images = r['at'](r['tc'])
        r['state'], r['images'] = state, images
        r['plan'] = np.array(runner.act(list(state), images)) - np.array(state)
    print(f'{"demo":16s} {"carry at":>8s} {"true dTurn(2s)":>15s} {"plan dTurn":>11s} '
          f'{"plan, other images":>19s} {"true turn to release":>21s}')
    plan, other, true = [], [], []
    for i, r in enumerate(rows):
        oth = []
        for k in range(1, args.others + 1):
            j = rows[(i + k) % len(rows)]
            oth.append(np.array(runner.act(list(r['state']), j['images'])) [-1, TURN] - r['state'][TURN])
        plan.append(float(r['plan'][-1, TURN]))
        other.append(float(np.mean(oth)))
        true.append(float(r['true'][TURN]))
        rt = '' if r['release_turn'] is None else f'{r["release_turn"]:+.0f}'
        print(f'{r["name"]:16s} {r["tc"]:7.1f}s {true[-1]:+14.1f} {plan[-1]:+11.1f} '
              f'{other[-1]:+19.1f} {rt:>21s}')
    s = summarize(true, plan, other)
    print(f'\n{s["n"]} demos.  true dTurn spread (std) {s["true_std"]:.1f} deg, '
          f'plan spread {s["plan_std"]:.1f} deg')
    print(f'error of the plan {s["mae_plan"]:.1f} deg vs {s["mae_mean"]:.1f} deg for '
          f'"always the average";  correlation {s["corr"]:.2f};  same direction in '
          f'{s["sign"]:.0%} of the demos')
    print(f'plan changes by {s["other_gap"]:.1f} deg on average when the images come from another demo')
    print('->', verdict(s))
    return 0


if __name__ == '__main__':
    sys.exit(main())
