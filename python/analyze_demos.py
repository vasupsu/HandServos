"""Summarise the teleop demos and compare a pose with them.

    python analyze_demos.py RECORDINGS_DIR
    python analyze_demos.py RECORDINGS_DIR --compare 68 122 100 90 30 1

Prints, per joint, the range over all demos; per demo, how long it took and when the
claw moved (with the arm pose at each claw move: a grasp or release shows up as one);
and with --compare (angles in the order claw shoulder_turn shoulder_lift elbow_lift
wrist_lift wrist_turn, e.g. where the policy got stuck) how far that pose is from the
nearest pose any demo visited, and when in that demo.
"""
import argparse
import glob
import os
import sys

import numpy as np

from arm import JOINT_NAMES
from recorder import load_recording


def claw_events(t, claw, speed=20.0, gap=1.0):
    """Start times of bursts of claw motion faster than `speed` deg/s."""
    v = np.abs(np.diff(claw)) / np.maximum(np.diff(t), 1e-6)
    idx = np.nonzero(v > speed)[0]
    events, last = [], -1e9
    for i in idx:
        if t[i] - last > gap:
            events.append(i)
        last = t[i]
    return events


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder')
    p.add_argument('--compare', nargs=len(JOINT_NAMES), type=float, metavar='ANGLE')
    args = p.parse_args(argv)
    files = sorted(glob.glob(os.path.join(args.folder, 'rec_*.json')))
    if not files:
        print(f'No rec_*.json in {args.folder}')
        return 1
    demos = []
    for f in files:
        rec = load_recording(f, JOINT_NAMES)
        if len(rec.samples) < 2:
            continue
        a = np.array(rec.samples, dtype=float)
        order = [rec.joints.index(n) for n in JOINT_NAMES]
        demos.append((os.path.basename(f), a[:, 0], a[:, 1:][:, order]))
    print(f'{len(demos)} demos\n')
    allp = np.vstack([d[2] for d in demos])
    print(f'{"joint":14s} {"min":>6s} {"p5":>6s} {"mean":>6s} {"p95":>6s} {"max":>6s}')
    for j, n in enumerate(JOINT_NAMES):
        c = allp[:, j]
        print(f'{n:14s} {c.min():6.0f} {np.percentile(c, 5):6.0f} {c.mean():6.0f} '
              f'{np.percentile(c, 95):6.0f} {c.max():6.0f}')
    print('\nPer demo: duration, then each claw move as  time s -> claw angle  [pose at that moment]')
    for name, t, P in demos:
        ev = claw_events(t, P[:, 0])
        s = '; '.join(f'{t[i]:.0f}s -> {P[min(i + 10, len(P) - 1), 0]:.0f} '
                      f'[{" ".join(f"{x:.0f}" for x in P[i])}]' for i in ev[:6])
        print(f'{name}  {t[-1]:5.1f}s  {len(ev)} claw moves: {s}')
    if args.compare:
        q = np.array(args.compare)
        print(f'\nNearest demo pose to {args.compare}:')
        best = []
        for name, t, P in demos:
            d = np.linalg.norm(P - q, axis=1)
            k = int(d.argmin())
            best.append((d[k], name, t[k], P[k]))
        best.sort(key=lambda x: x[0])
        for d, name, tk, pose in best[:5]:
            print(f'  {d:5.1f} deg away: {name} at {tk:.0f}s  pose {[round(x) for x in pose]}')
        print('  (a distance above ~15 deg means no demo ever went near that pose)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
