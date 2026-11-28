"""Grab a few frames from the CSI camera and save the last one.

    python camera_test.py [out.jpg]
Works headless (no display needed).
"""
import sys
import time

from camera import CsiCamera


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else 'camera_test.jpg'
    cam = CsiCamera()
    try:
        frame = None
        for _ in range(30):          # let auto-exposure settle
            f = cam.read()
            if f is not None:
                frame = f
            time.sleep(0.03)
        if frame is None:
            print('No frames received')
            return 1
        cam.save(out, frame)
        print(f'Saved {out} ({frame.shape[1]}x{frame.shape[0]})')
        return 0
    finally:
        cam.release()


if __name__ == '__main__':
    sys.exit(main())
