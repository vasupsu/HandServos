"""Summarise the teleop demos and compare a pose with them.

    python -m handservos.data.analyze_demos RECORDINGS_DIR
    python -m handservos.data.analyze_demos RECORDINGS_DIR --compare 68 122 100 90 30 1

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

from handservos.core.arm import JOINT_NAMES
from handservos.core.recorder import load_recording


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


def after_grasp(t, P, settle=0.5, move_speed=5.0):
    """What the arm does right after the claw has finished closing (the first claw move).

    Returns None if there is no claw move.  Otherwise a dict: `wait` = seconds from the
    claw settling until the arm (any non-claw joint) moves faster than move_speed deg/s,
    `creep` = mean arm speed (deg/s) during that wait, `delta` = net change of every joint
    in the 2 s after the move starts, `peak` = fastest joint speed in those 2 s and `first`
    = the joint moving fastest when it starts.
    """
    ev = claw_events(t, P[:, 0])
    if not ev:
        return None
    dt = np.maximum(np.diff(t), 1e-6)
    v = np.abs(np.diff(P, axis=0)) / dt[:, None]
    k = max(1, int(round(0.25 / float(np.median(dt)))))
    ker = np.ones(k) / k
    vs = np.column_stack([np.convolve(v[:, j], ker, mode='same') for j in range(v.shape[1])])
    claw_v, arm_v = vs[:, 0], vs[:, 1:].max(axis=1)
    need = max(1, int(round(settle / float(np.median(dt)))))
    j, run = ev[0], 0
    while j < len(claw_v):
        run = run + 1 if claw_v[j] < 5.0 else 0
        if run >= need and j - ev[0] > 2:
            break
        j += 1
    if j >= len(claw_v):
        return None
    i1 = max(ev[0], j - need + 1)                       # the claw is still from here on
    m = i1
    while m < len(arm_v) and arm_v[m] < move_speed:
        m += 1
    if m >= len(arm_v):
        return {'moved': False, 'wait': float(t[-1] - t[i1])}
    e = min(int(np.searchsorted(t, t[m] + 2.0)), len(t) - 1)
    return {'moved': True, 'wait': float(t[m] - t[i1]),
            'creep': float(arm_v[i1:m].mean()) if m > i1 else 0.0,
            'delta': P[e] - P[m], 'peak': float(arm_v[m:e + 1].max()),
            'first': JOINT_NAMES[1 + int(np.argmax(vs[m, 1:]))]}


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
    print('\nAfter the grasp: wait = seconds from the claw being closed until the arm moves '
          '(> 5 deg/s),\ncreep = mean arm speed while waiting, then the change of shoulder_lift / '
          'elbow_lift in the next 2 s and the fastest joint speed')
    sl, el = JOINT_NAMES.index('shoulder_lift'), JOINT_NAMES.index('elbow_lift')
    res = []
    for name, t, P in demos:
        r = after_grasp(t, P)
        if r is None:
            print(f'{name}  no claw move')
        elif not r['moved']:
            print(f'{name}  arm never moved again ({r["wait"]:.1f} s left)')
        else:
            res.append(r)
            print(f'{name}  wait {r["wait"]:4.1f}s  creep {r["creep"]:4.1f} deg/s  '
                  f'then 2 s: shoulder_lift {r["delta"][sl]:+4.0f}  elbow {r["delta"][el]:+4.0f}  '
                  f'peak {r["peak"]:4.0f} deg/s  first: {r["first"]}')
    if res:
        def q(key, fn=lambda x: x):
            a = np.array([fn(r[key]) for r in res], dtype=float)
            return (f'median {np.median(a):.1f}  p10 {np.percentile(a, 10):.1f}  '
                    f'p90 {np.percentile(a, 90):.1f}')
        print(f'\nAfter the grasp, over {len(res)} demos:')
        print(f'  wait before the arm moves (s):        {q("wait")}')
        print(f'  creep while waiting (deg/s):          {q("creep")}')
        print(f'  fastest joint speed once moving:      {q("peak")}')
        print(f'  shoulder_lift change in next 2 s:     {q("delta", lambda d: d[sl])}')
        print(f'  elbow_lift change in next 2 s:        {q("delta", lambda d: d[el])}')
        print(f'  arm starts moving within 1 s: '
              f'{sum(r["wait"] <= 1.0 for r in res)} of {len(res)} demos')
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
