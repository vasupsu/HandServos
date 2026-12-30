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


def still_before(t, P, i, speed=3.0, window=0.5):
    """Seconds the five non-claw joints were (nearly) still just before sample i.

    Arm speed is the largest joint speed in deg/s, smoothed over `window` seconds;
    "still" means below `speed`.  Counts back from i to the last time it was faster.
    """
    dt = np.maximum(np.diff(t), 1e-6)
    v = (np.abs(np.diff(P[:, 1:], axis=0)) / dt[:, None]).max(axis=1)
    k = max(1, int(round(window / float(np.median(dt)))))
    v = np.convolve(v, np.ones(k) / k, mode='same')
    j = min(i, len(v) - 1)
    while j >= 0 and v[j] < speed:
        j -= 1
    return t[min(i, len(t) - 1)] - t[j + 1] if j >= -1 else 0.0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder')
    p.add_argument('--still-speed', type=float, default=3.0, metavar='DEG_PER_S',
                   help='arm counts as still below this speed (default 3)')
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
    print('\nPer demo: duration, the arm standing still (s) just before the first claw move '
          '(the grasp),\nthen each claw move as  time s -> claw angle  [pose at that moment]')
    stills = []
    for name, t, P in demos:
        ev = claw_events(t, P[:, 0])
        s = '; '.join(f'{t[i]:.0f}s -> {P[min(i + 10, len(P) - 1), 0]:.0f} '
                      f'[{" ".join(f"{x:.0f}" for x in P[i])}]' for i in ev[:6])
        if ev:
            st = still_before(t, P, ev[0], args.still_speed)
            stills.append(st)
            lead = f'still {st:4.1f}s before grasp'
        else:
            lead = 'no claw move'
        print(f'{name}  {t[-1]:5.1f}s  {lead}  {len(ev)} claw moves: {s}')
    if stills:
        a = np.array(stills)
        print(f'\nStill before the grasp (arm below {args.still_speed:g} deg/s): '
              f'median {np.median(a):.1f}s, p90 {np.percentile(a, 90):.1f}s, max {a.max():.1f}s; '
              f'{int((a > 2.0).sum())} of {len(a)} demos wait more than 2 s')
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
