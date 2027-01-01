"""Convert teleop recordings (rec_*.json + frame folders) to a LeRobot dataset.

    python -m handservos.data.convert_to_lerobot RECORDINGS_DIR --dry-run
    python -m handservos.data.convert_to_lerobot RECORDINGS_DIR --task "pick up the cloth" \
        --repo-id vasupsu/arm_demos --out-dir ./lerobot_data

Each recording becomes one episode:
  observation.state   commanded joint angles at that step (the arm is open-loop)
  action              the next step's commanded angles (last step repeats)
  observation.images.<camera>   newest saved frame at or before that step,
                                resized to --image-size

Steps are resampled to a uniform --fps (default: the recording's rate). Steps
before every camera has produced a frame are dropped. Needs frames to have been
recorded (run_teleop.py --cameras ...). --dry-run checks the data and prints
statistics without needing LeRobot installed.

--trim-idle SECONDS shortens stretches where the arm stands still (see --still-speed).
--max-claw-moves N / --max-duration SECONDS / --exclude TEXT leave out retries and slow demos.
"""
import argparse
import bisect
import glob
import os
import sys

from handservos.core.recorder import load_recording
from handservos.core.arm import JOINT_NAMES


def find_recordings(folder):
    return sorted(glob.glob(os.path.join(folder, 'rec_*.json')))


def trim_still_indices(states, fps, keep_seconds, speed=3.0, window=0.5):
    """Indices of the steps to keep when long still stretches are shortened.

    A stretch where every joint (the claw too) moves slower than `speed` deg/s
    (smoothed over `window` s) and that lasts longer than keep_seconds is thinned out
    evenly to keep_seconds, so any slow drift in it is kept but played faster.
    Everything else is kept.
    """
    n = len(states)
    if n < 3:
        return list(range(n))
    v = [max(abs(b - a) for a, b in zip(states[i], states[i + 1])) * fps
         for i in range(n - 1)]
    v.append(v[-1])
    k = max(1, int(round(window * fps)))
    half = k // 2
    sm = [sum(v[max(0, i - half):i + half + 1]) / len(v[max(0, i - half):i + half + 1])
          for i in range(n)]
    keep_n = max(2, int(round(keep_seconds * fps)))
    out, i = [], 0
    while i < n:
        if sm[i] >= speed:
            out.append(i)
            i += 1
            continue
        j = i
        while j < n and sm[j] < speed:
            j += 1
        length = j - i
        if length <= keep_n:
            out.extend(range(i, j))
        else:
            out.extend(i + int(round(m * (length - 1) / (keep_n - 1)))
                       for m in range(keep_n))
        i = j
    return out


def count_claw_moves(rec, speed=20.0, gap=1.0):
    """Number of bursts of fast claw motion (deg/s above `speed`, bursts > `gap` s apart).

    A clean pick-and-place has 2: close on the cube, open over the dish.  More means
    the claw was reopened or regrasped, i.e. a retry.
    """
    if 'claw' not in rec.joints or len(rec.samples) < 2:
        return 0
    c = rec.joints.index('claw') + 1
    count, last = 0, -1e9
    for a, b in zip(rec.samples, rec.samples[1:]):
        dt = max(b[0] - a[0], 1e-6)
        if abs(b[c] - a[c]) / dt > speed:
            if a[0] - last > gap:
                count += 1
            last = a[0]
    return count


def reject_reason(rec, name, max_duration=None, max_claw_moves=None, exclude=()):
    """Why a recording should be left out of the dataset, or None to keep it."""
    for pat in exclude:
        if pat in name:
            return f'excluded by name ({pat})'
    if max_duration and rec.samples and rec.samples[-1][0] > max_duration:
        return f'{rec.samples[-1][0]:.0f} s is longer than {max_duration:g} s'
    if max_claw_moves is not None:
        n = count_claw_moves(rec)
        if n > max_claw_moves:
            return f'{n} claw moves (more than {max_claw_moves}: a retry?)'
    return None


def build_episode(rec, fps, cameras=None, trim_idle=None, still_speed=3.0):
    """Return (times, states, actions, frame_paths) on a uniform time grid.

    frame_paths maps camera -> list of file names (one per step), relative to the
    recordings folder.  Returns None if the recording has no usable steps.
    """
    if not rec.samples:
        return None
    s_times = [row[0] for row in rec.samples]
    s_pose = [row[1:] for row in rec.samples]
    by_cam = {}
    for row in rec.frames:
        cam = row[2] if len(row) > 2 else 'cam'
        by_cam.setdefault(cam, []).append((row[0], row[1]))
    cams = [c for c in (cameras or sorted(by_cam)) if c in by_cam]
    if cameras and len(cams) != len(cameras):
        return None                       # a required camera has no frames
    ftimes = {}
    for c in cams:
        by_cam[c].sort()
        ftimes[c] = [x[0] for x in by_cam[c]]
    first_frame = max((by_cam[c][0][0] for c in cams), default=0.0)
    step = 1.0 / fps
    n = int(s_times[-1] / step) + 1
    times, states, paths = [], [], {c: [] for c in cams}
    for k in range(n):
        t = k * step
        if t < first_frame:
            continue
        i = bisect.bisect_right(s_times, t) - 1
        if i < 0:
            continue
        times.append(t - first_frame)
        states.append(list(s_pose[i]))
        for c in cams:
            j = bisect.bisect_right(ftimes[c], t) - 1
            paths[c].append(by_cam[c][j][1])
    if len(states) < 2:
        return None
    if trim_idle:
        keep = trim_still_indices(states, fps, trim_idle, still_speed)
        states = [states[i] for i in keep]
        paths = {c: [p[i] for i in keep] for c, p in paths.items()}
        times = [m / fps for m in range(len(states))]
    actions = states[1:] + [states[-1]]
    return times, states, actions, paths


def load_image(path, size):
    """RGB uint8 array (H, W, 3), resized to size=(W, H)."""
    try:
        import cv2
        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(path)
        img = cv2.cvtColor(cv2.resize(img, size, interpolation=cv2.INTER_AREA),
                           cv2.COLOR_BGR2RGB)
        return img
    except ImportError:
        import numpy as np
        from PIL import Image
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB').resize(size, Image.BILINEAR))


def import_lerobot_dataset():
    """Import LeRobotDataset from the new or the old module path.

    If both fail, report BOTH errors: the first is usually the real one (for
    example a missing dependency), the second only says the old layout is absent.
    """
    errors = []
    for module in ('lerobot.datasets.lerobot_dataset',
                   'lerobot.common.datasets.lerobot_dataset'):
        try:
            return __import__(module, fromlist=['LeRobotDataset']).LeRobotDataset
        except ImportError as e:
            errors.append(f'{module}: {type(e).__name__}: {e}')
    raise ImportError('Could not import LeRobotDataset.\n  ' + '\n  '.join(errors) +
                      '\nCheck `pip show lerobot` and that this is the environment '
                      'where LeRobot is installed.')


def parse_size(text):
    w, h = text.lower().split('x')
    return int(w), int(h)


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', help='folder holding rec_*.json and rec_*_frames/')
    p.add_argument('--task', default='arm task', help='task description for every episode')
    p.add_argument('--repo-id', default='local/arm_demos')
    p.add_argument('--out-dir', default=None,
                   help='where to create the dataset (default: LeRobot cache)')
    p.add_argument('--fps', type=float, default=None,
                   help='dataset fps (default: the recording rate_hz, usually 20)')
    p.add_argument('--image-size', type=parse_size, default=(320, 180), metavar='WxH',
                   help='resize images to WxH (default 320x180)')
    p.add_argument('--cameras', nargs='+', default=None,
                   help='cameras to include (default: all found in the first recording)')
    p.add_argument('--trim-idle', type=float, default=None, metavar='SECONDS',
                   help='shorten every stretch where the arm stands (nearly) still to at most '
                        'this long, e.g. 0.5, so the moment of the next action (such as '
                        'closing the claw) is less ambiguous.  Default: keep everything')
    p.add_argument('--still-speed', type=float, default=3.0, metavar='DEG_PER_S',
                   help='the arm counts as still below this speed (default 3)')
    p.add_argument('--max-claw-moves', type=int, default=None, metavar='N',
                   help='leave out demos with more than N claw open/close moves; a clean '
                        'pick-and-place has 2, so 2 drops the retries')
    p.add_argument('--max-duration', type=float, default=None, metavar='SECONDS',
                   help='leave out demos longer than this')
    p.add_argument('--exclude', nargs='+', default=[], metavar='TEXT',
                   help='leave out recordings whose file name contains any of these')
    p.add_argument('--dry-run', action='store_true',
                   help='only check and print statistics; write nothing')
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    files = find_recordings(args.folder)
    if not files:
        print(f'No rec_*.json files in {args.folder}')
        return 1
    recs = [(f, load_recording(f, JOINT_NAMES)) for f in files]
    if args.max_claw_moves is not None or args.max_duration or args.exclude:
        kept = []
        for f, rec in recs:
            why = reject_reason(rec, os.path.basename(f), args.max_duration,
                                args.max_claw_moves, args.exclude)
            if why:
                print(f'  leaving out {os.path.basename(f)}: {why}')
            else:
                kept.append((f, rec))
        print(f'kept {len(kept)} of {len(recs)} recordings')
        recs = kept
        if not recs:
            print('Nothing left to convert')
            return 1
    fps = args.fps or recs[0][1].rate_hz
    cameras = args.cameras
    if cameras is None:
        cameras = sorted({row[2] if len(row) > 2 else 'cam'
                          for _, r in recs[:1] for row in r.frames})
    print(f'{len(recs)} recordings, fps={fps:g}, cameras={cameras or "none"}')

    episodes, skipped = [], []
    for f, rec in recs:
        ep = build_episode(rec, fps, cameras, args.trim_idle, args.still_speed)
        if ep is None:
            skipped.append(os.path.basename(f))
        else:
            episodes.append((f, ep))
    for f, (times, *_rest) in episodes[:3]:
        print(f'  {os.path.basename(f)}: {len(times)} steps, {times[-1]:.1f} s')
    steps = sum(len(ep[0]) for _, ep in episodes)
    print(f'usable episodes: {len(episodes)}  steps: {steps}  '
          f'mean length: {steps / max(1, len(episodes)):.0f} steps')
    if args.trim_idle:
        full = sum(len(ep[0]) for ep in (build_episode(r, fps, cameras) for _, r in recs)
                   if ep)
        print(f'--trim-idle {args.trim_idle:g}: {full} -> {steps} steps '
              f'({full - steps} removed, {100.0 * (full - steps) / max(1, full):.0f}%)')
    if skipped:
        print(f'skipped (no samples or missing a camera): {skipped}')
    if not cameras:
        print('warning: no camera frames in the first recording; the dataset would '
              'be state-only')
    missing = [os.path.join(args.folder, p)
               for _, (_t, _s, _a, paths) in episodes[:1]
               for plist in paths.values() for p in plist[:1]
               if not os.path.exists(os.path.join(args.folder, p))]
    if missing:
        print(f'warning: frame file not found, e.g. {missing[0]}')
    if args.dry_run or not episodes:
        return 0

    LeRobotDataset = import_lerobot_dataset()
    w, h = args.image_size
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (len(JOINT_NAMES),),
                              'names': list(JOINT_NAMES)},
        'action': {'dtype': 'float32', 'shape': (len(JOINT_NAMES),),
                   'names': list(JOINT_NAMES)},
    }
    for c in cameras:
        features[f'observation.images.{c}'] = {
            'dtype': 'video', 'shape': (h, w, 3), 'names': ['height', 'width', 'channels']}
    import numpy as np
    kw = {'repo_id': args.repo_id, 'fps': int(round(fps)), 'features': features,
          'robot_type': 'rot3u_6dof'}
    if args.out_dir:
        kw['root'] = args.out_dir
    dataset = LeRobotDataset.create(**kw)
    for n, (f, (times, states, actions, paths)) in enumerate(episodes, 1):
        for i in range(len(times)):
            frame = {'observation.state': np.asarray(states[i], dtype=np.float32),
                     'action': np.asarray(actions[i], dtype=np.float32)}
            for c in cameras:
                frame[f'observation.images.{c}'] = load_image(
                    os.path.join(args.folder, paths[c][i]), (w, h))
            try:
                dataset.add_frame({**frame, 'task': args.task})
            except (TypeError, ValueError):           # older LeRobot: task is an argument
                dataset.add_frame(frame, task=args.task)
        try:
            dataset.save_episode()
        except TypeError:
            dataset.save_episode(task=args.task)
        print(f'episode {n}/{len(episodes)} saved ({os.path.basename(f)})')
    if hasattr(dataset, 'finalize'):
        dataset.finalize()
    print('Done')
    return 0


if __name__ == '__main__':
    sys.exit(main())
