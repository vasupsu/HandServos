"""Make a video from the images that `run_policy.py --save-frames DIR` saved.

    python -m handservos.video.make_run_video live_frames                       # live_frames/run.mp4, USB camera
    python -m handservos.video.make_run_video live_frames --speed 2 --out run_2x.mp4

Uses only the USB (overhead) pictures, exactly as the model saw them (320x180 by default,
shown larger).  Each picture is shown until the next one was sent to the policy, so the video
has the same pace as the run (divided by --speed).  The header shows the time and the joint
angles the policy was told; --no-overlay turns the header off.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np

JOINTS = ['claw', 'turn', 'lift', 'elbow', 'wrist', 'wturn']


def load_run(folder, camera):
    """[(t, image_path, state or None)] sorted by time, from states.jsonl or file names."""
    rows = []
    path = os.path.join(folder, 'states.jsonl')
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                names = [n for n in r['images'] if n.endswith(f'_{camera}.png')]
                if names:
                    rows.append((float(r['t']), os.path.join(folder, names[0]), r['state']))
    if not rows:                              # no states.jsonl: take the time from the name
        for f in glob.glob(os.path.join(folder, f't*_{camera}.png')):
            m = re.match(r't([\d.]+)_', os.path.basename(f))
            if m:
                rows.append((float(m.group(1)), f, None))
    return sorted(rows, key=lambda r: r[0])


def label(img, text, org, scale=0.7, color=(255, 255, 255)):
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = org
    x0, y0 = max(x - 6, 0), max(y - th - 6, 0)
    x1, y1 = min(x + tw + 6, img.shape[1]), min(y + base + 4, img.shape[0])
    img[y0:y1, x0:x1] = (img[y0:y1, x0:x1] * 0.35).astype(np.uint8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def frame_counts(times, fps, speed, last_seconds=1.0):
    """How many video frames each picture is shown for (at least 1)."""
    gaps = [b - a for a, b in zip(times, times[1:])] + [last_seconds]
    return [max(1, int(round(g / speed * fps))) for g in gaps]


def compose(img, scale, header, header_h):
    w, h = img.shape[1] * scale // 2 * 2, img.shape[0] * scale // 2 * 2
    pic = cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)
    if not header:
        return pic
    canvas = np.zeros((h + header_h, w, 3), np.uint8)
    canvas[:header_h] = (40, 40, 40)
    canvas[header_h:] = pic
    label(canvas, header, (12, header_h - 14), 0.7)
    return canvas


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('folder', help='the --save-frames folder')
    p.add_argument('--out', help='default: FOLDER/run.mp4')
    p.add_argument('--camera', default='usb', help='default usb')
    p.add_argument('--speed', type=float, default=1.0, help='1.0 = the pace of the run')
    p.add_argument('--fps', type=int, default=10)
    p.add_argument('--scale', type=int, default=3, help='enlarge the 320x180 pictures (default 3)')
    p.add_argument('--no-overlay', action='store_true')
    a = p.parse_args(argv)

    rows = load_run(a.folder, a.camera)
    if not rows:
        print(f'No {a.camera} pictures found in {a.folder}')
        return 1
    out = a.out or os.path.join(a.folder, 'run.mp4')
    counts = frame_counts([r[0] for r in rows], a.fps, a.speed)
    header_h = 0 if a.no_overlay else 44
    first = cv2.imread(rows[0][1])
    size = None
    tmp = out + '.tmp.mp4'
    writer = None
    written = 0
    for (t, path, state), n in zip(rows, counts):
        img = cv2.imread(path)
        if img is None:
            print(f'skipping unreadable {path}')
            continue
        if img.shape != first.shape:
            img = cv2.resize(img, (first.shape[1], first.shape[0]))
        head = ''
        if not a.no_overlay:
            head = f't = {t:5.1f} s'
            if state:
                head += '    ' + '  '.join(f'{n_}={v:.0f}' for n_, v in zip(JOINTS, state))
        frame = compose(img, a.scale, head, header_h)
        if writer is None:
            size = (frame.shape[1], frame.shape[0])
            writer = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), a.fps, size)
            if not writer.isOpened():
                print('Could not open the video writer')
                return 1
        for _ in range(n):
            writer.write(frame)
            written += 1
    if writer is None:
        print('No readable pictures')
        return 1
    writer.release()

    if shutil.which('ffmpeg'):
        r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp,
                            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
                            '-movflags', '+faststart', out])
        if r.returncode == 0:
            os.remove(tmp)
        else:
            os.replace(tmp, out)
            print('ffmpeg re-encode failed; kept the OpenCV (mp4v) file')
    else:
        os.replace(tmp, out)
        print('ffmpeg not found; wrote an mp4v file (VLC plays it; QuickTime may not)')
    print(f'Wrote {out}: {written / a.fps:.0f} s from {len(rows)} pictures, {size[0]}x{size[1]}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
