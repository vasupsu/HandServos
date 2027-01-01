"""Make a short video showing how the training images were recorded.

    python -m handservos.video.make_demo_video RECORDINGS_DIR                # demo.mp4, about 2.5 min
    python -m handservos.video.make_demo_video RECORDINGS_DIR --out how_data_was_made.mp4 \
        --target-seconds 150 --episodes 3 20 41

Every video frame shows the CSI (wrist) and USB (overhead) images side by side,
as saved while recording (rec_*.json + rec_*_frames/<camera>/NNNNNN.jpg). The
newest saved image is held until the next one arrives, so with --frame-every 20
you see exactly what the policy would see: one new picture per second.

Episodes are picked evenly across the folder unless --episodes lists indices
(0-based, in file-name order).
"""
import argparse
import bisect
import glob
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np


def load_episode(json_path):
    import json
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    by_cam = {}
    for row in data.get('frames', []):
        cam = row[2] if len(row) > 2 else 'cam'
        by_cam.setdefault(cam, []).append((row[0], row[1]))
    for c in by_cam:
        by_cam[c].sort()
    samples = data.get('samples', [])
    end = max([s[0] for s in samples] + [f[0][0] for f in by_cam.values()] + [0.0])
    return {'frames': by_cam, 'duration': end}


def choose_episodes(durations, target, explicit=None):
    if explicit:
        return list(explicit)
    n = len(durations)
    mean = sum(durations) / n
    k = max(1, min(n, round(target / mean)))
    step = n / k
    return [int(i * step) for i in range(k)]


class FrameCache:
    def __init__(self, folder, size):
        self.folder, self.size, self._cache = folder, size, {}

    def get(self, rel_path):
        if rel_path not in self._cache:
            if len(self._cache) > 64:
                self._cache.clear()
            img = cv2.imread(os.path.join(self.folder, rel_path))
            if img is None:
                img = np.zeros((self.size[1], self.size[0], 3), np.uint8)
            self._cache[rel_path] = cv2.resize(img, self.size, interpolation=cv2.INTER_AREA)
        return self._cache[rel_path]


def label(img, text, org, scale=0.7, color=(255, 255, 255)):
    """Text on a dark box (readable on any picture)."""
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0 = max(x - 6, 0), max(y - th - 6, 0)
    x1, y1 = min(x + tw + 6, img.shape[1]), min(y + base + 4, img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


CAM_TITLES = {'csi': 'Wrist camera (CSI)', 'usb': 'Overhead camera (USB)'}


def compose(panes, cams, header_text, header_h, pane_size):
    w, h = pane_size
    canvas = np.zeros((h + header_h, w * len(cams), 3), np.uint8)
    canvas[:header_h] = (40, 40, 40)
    label(canvas, header_text, (12, header_h - 14), 0.8)
    for i, cam in enumerate(cams):
        x = i * w
        canvas[header_h:, x:x + w] = panes[cam]
        label(canvas, CAM_TITLES.get(cam, cam), (x + 10, header_h + 28), 0.7)
        if i:
            canvas[header_h:, x - 1:x + 1] = (255, 255, 255)
    return canvas


def title_card(size, lines):
    card = np.zeros((size[1], size[0], 3), np.uint8)
    card[:] = (30, 30, 30)
    y = size[1] // 2 - 30 * (len(lines) - 1)
    for i, text in enumerate(lines):
        if text == '':
            continue
        scale = 1.2 if i == 0 else 0.8
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        label(card, text, ((size[0] - tw) // 2, y + i * 60), scale)
    return card


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder')
    p.add_argument('--out', default='demo.mp4')
    p.add_argument('--cameras', nargs='+', default=['csi', 'usb'],
                   help='left-to-right order (default: csi usb)')
    p.add_argument('--target-seconds', type=float, default=150.0,
                   help='aim for this length (default 150 s = 2.5 min)')
    p.add_argument('--max-seconds', type=float, default=180.0,
                   help='never exceed this length; the last episode is cut short')
    p.add_argument('--episodes', type=int, nargs='+', default=None,
                   help='0-based episode indices, in rec_*.json name order')
    p.add_argument('--pane-width', type=int, default=800, help='width of each camera pane')
    p.add_argument('--fps', type=int, default=10, help='video frame rate')
    p.add_argument('--speed', type=float, default=1.0, help='1.0 = real time')
    p.add_argument('--title', default='How the training data was recorded')
    p.add_argument('--title-seconds', type=float, default=3.0)
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    files = sorted(glob.glob(os.path.join(a.folder, 'rec_*.json')))
    if not files:
        print(f'No rec_*.json in {a.folder}')
        return 1
    eps = [load_episode(f) for f in files]
    eps_ok = [i for i, e in enumerate(eps) if all(c in e['frames'] for c in a.cameras)]
    if not eps_ok:
        print(f'No recording has frames for all of: {a.cameras}')
        return 1
    durations = [eps[i]['duration'] / a.speed for i in eps_ok]


    pick = [eps_ok[j] for j in choose_episodes(durations, a.target_seconds,
                                              None if a.episodes is None else
                                              [eps_ok.index(i) for i in a.episodes if i in eps_ok])]
    pane_w = a.pane_width - a.pane_width % 2
    pane_h = int(pane_w * 9 / 16) // 2 * 2
    header_h = 44
    size = (pane_w * len(a.cameras), pane_h + header_h)
    cache = FrameCache(a.folder, (pane_w, pane_h))

    # image interval, for the title card
    gaps = []
    for e in (eps[i] for i in pick):
        t = [x[0] for x in e['frames'][a.cameras[0]]]
        gaps += [b - a_ for a_, b in zip(t, t[1:])]
    interval = float(np.median(gaps)) if gaps else 0.0
    total_demos = len(files)

    tmp = a.out + '.tmp.mp4'
    writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, size)
    if not writer.isOpened():
        print('Could not open the video writer')
        return 1
    limit = int(a.max_seconds * a.fps)
    written = 0

    def put(img):
        nonlocal written
        if written < limit:
            writer.write(img)
            written += 1

    card = title_card(size, [a.title,
                             f'{len(pick)} of {total_demos} demos shown',
                             f'camera images saved every {interval:.0f} s'
                             if interval else 'camera images saved while recording'])
    for _ in range(int(a.title_seconds * a.fps)):
        put(card)

    for n, idx in enumerate(pick, 1):
        e = eps[idx]
        times = {c: [x[0] for x in e['frames'][c]] for c in a.cameras}
        n_frames = int(e['duration'] / a.speed * a.fps) + 1
        for k in range(n_frames):
            #if written >= limit:
            #    break
            t = k / a.fps * a.speed
            panes = {}
            for c in a.cameras:
                j = bisect.bisect_right(times[c], t) - 1
                panes[c] = (cache.get(e['frames'][c][max(j, 0)][1]))
            head = f'Demo {idx + 1} of {total_demos}    t = {t:5.1f} s'
            put(compose(panes, a.cameras, head, header_h, (pane_w, pane_h)))
        if n+1 < len(pick):
            card = title_card(size, ['', f'Demo {pick[n] + 1} of {total_demos}'])
            for _ in range(int(a.title_seconds * a.fps)):
                put(card)
    writer.release()

    if shutil.which('ffmpeg'):
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp,
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                            '-movflags', '+faststart', a.out])
        if r.returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, a.out)
            print('ffmpeg re-encode failed; kept the OpenCV (mp4v) file')
    else:
        os.replace(tmp, a.out)
        print('ffmpeg not found; wrote an mp4v file (VLC plays it; QuickTime may not)')
    print(f'Wrote {a.out}: {written / a.fps:.0f} s, {len(pick)} demos, {size[0]}x{size[1]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
