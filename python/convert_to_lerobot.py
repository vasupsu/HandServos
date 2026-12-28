"""Convert teleop recordings (rec_*.json + frame folders) to a LeRobot dataset.

    python convert_to_lerobot.py RECORDINGS_DIR --dry-run
    python convert_to_lerobot.py RECORDINGS_DIR --task "pick up the cloth" \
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
"""
import argparse
import bisect
import glob
import os
import sys

from recorder import load_recording
from arm import JOINT_NAMES


def find_recordings(folder):
    return sorted(glob.glob(os.path.join(folder, 'rec_*.json')))


def build_episode(rec, fps, cameras=None):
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
    fps = args.fps or recs[0][1].rate_hz
    cameras = args.cameras
    if cameras is None:
        cameras = sorted({row[2] if len(row) > 2 else 'cam'
                          for _, r in recs[:1] for row in r.frames})
    print(f'{len(files)} recordings, fps={fps:g}, cameras={cameras or "none"}')

    episodes, skipped = [], []
    for f, rec in recs:
        ep = build_episode(rec, fps, cameras)
        if ep is None:
            skipped.append(os.path.basename(f))
        else:
            episodes.append((f, ep))
    for f, (times, *_rest) in episodes[:3]:
        print(f'  {os.path.basename(f)}: {len(times)} steps, {times[-1]:.1f} s')
    steps = sum(len(ep[0]) for _, ep in episodes)
    print(f'usable episodes: {len(episodes)}  steps: {steps}  '
          f'mean length: {steps / max(1, len(episodes)):.0f} steps')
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
