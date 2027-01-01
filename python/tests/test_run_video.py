"""make_run_video: python -m pytest tests/test_run_video.py"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import cv2
import numpy as np

from handservos.video import make_run_video


def make_folder(tmp_path, with_states=True):
    folder = tmp_path / 'live'
    folder.mkdir()
    rows = []
    for k, t in enumerate([0.0, 1.0, 2.5]):
        for cam in ('csi', 'usb'):
            img = np.full((180, 320, 3), 40 * (k + 1) + (0 if cam == 'usb' else 5), np.uint8)
            cv2.imwrite(str(folder / f't{t:07.2f}_{cam}.png'), img)
        rows.append({'t': t, 'state': [70, 90, 40, 80, 30, 1],
                     'images': [f't{t:07.2f}_csi.png', f't{t:07.2f}_usb.png']})
    if with_states:
        (folder / 'states.jsonl').write_text('\n'.join(json.dumps(r) for r in rows) + '\n')
    return folder


def test_frame_counts_follow_the_gaps():
    assert make_run_video.frame_counts([0, 1.0, 2.5], fps=10, speed=1.0) == [10, 15, 10]
    assert make_run_video.frame_counts([0, 1.0, 2.5], fps=10, speed=2.0) == [5, 8, 5]


def test_video_uses_only_usb_pictures(tmp_path):
    folder = make_folder(tmp_path)
    out = str(tmp_path / 'v.mp4')
    assert make_run_video.main([str(folder), '--out', out]) == 0
    cap = cv2.VideoCapture(out)
    ok, frame = cap.read()
    assert ok and frame.shape[1] == 960 and frame.shape[0] == 540 + 44
    assert abs(float(frame[100:500, 100:800].mean()) - 40) < 8     # usb grey 40, not csi 45


def test_without_states_file_and_overlay(tmp_path):
    folder = make_folder(tmp_path, with_states=False)
    out = str(tmp_path / 'v.mp4')
    assert make_run_video.main([str(folder), '--out', out, '--no-overlay']) == 0
    ok, frame = cv2.VideoCapture(out).read()
    assert ok and frame.shape[:2] == (540, 960)


def test_missing_camera_is_reported(tmp_path):
    folder = make_folder(tmp_path)
    assert make_run_video.main([str(folder), '--camera', 'nope']) == 1
