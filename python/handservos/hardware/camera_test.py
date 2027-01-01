"""Grab a frame from each camera (after a warm-up) and save it. Works headless.

    python -m handservos.hardware.camera_test                    # both cameras -> csi_test.jpg, usb_test.jpg
    python -m handservos.hardware.camera_test --cameras usb --usb-device /dev/video0 --usb-rotate 90
    python -m handservos.hardware.camera_test --warmup 8         # if the CSI image is still dark
"""
import argparse
import os
import sys

from handservos.hardware.camera import open_cameras


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--cameras', nargs='+', choices=['csi', 'usb'], default=['csi', 'usb'])
    p.add_argument('--warmup', type=float, default=5.0, help='seconds before grabbing')
    p.add_argument('--out-dir', default='.')
    p.add_argument('--usb-device', default='/dev/video1')
    p.add_argument('--usb-rotate', type=int, default=0, choices=[0, 90, 180, 270])
    p.add_argument('--usb-mjpg', action='store_true', help='request MJPEG from the USB camera')
    p.add_argument('--csi-sensor', type=int, default=0)
    p.add_argument('--csi-exposure-comp', type=float, default=None,
                   help='-2..2; positive brightens the CSI image')
    args = p.parse_args(argv)

    csi_kw = {'sensor_id': args.csi_sensor}
    if args.csi_exposure_comp is not None:
        csi_kw['exposure_compensation'] = args.csi_exposure_comp
    usb_kw = {'device': args.usb_device, 'rotate': args.usb_rotate, 'mjpg': args.usb_mjpg}

    cams = open_cameras(args.cameras, warmup=args.warmup, csi_kw=csi_kw, usb_kw=usb_kw)
    status = 0
    try:
        for name, cam in cams.items():
            frame = cam.read()
            if frame is None:
                print(f'{name}: no frame received')
                status = 1
                continue
            path = os.path.join(args.out_dir, f'{name}_test.jpg')
            cam.save(path, frame)
            print(f'{name}: saved {path} ({frame.shape[1]}x{frame.shape[0]}), '
                  f'{cam.frames_received} frames received')
    finally:
        for cam in cams.values():
            cam.release()
    return status


if __name__ == '__main__':
    sys.exit(main())
