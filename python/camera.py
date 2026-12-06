"""Cameras on the Jetson through GStreamer: the CSI camera (IMX219) and a USB camera.

Needs JetPack's OpenCV built with GStreamer (see README: venv created with
--system-site-packages, no pip opencv).

Each camera runs a background thread that keeps reading, so `read()` returns the
newest frame immediately and never stalls the control loop. The appsink drops old
frames (drop=true max-buffers=1 sync=false), so you never get a stale frame.

Auto-exposure and white balance need a few seconds after opening (the first frames
are dark with a colour cast). Use `open_cameras()` or call `warm_up()`.
"""
import threading
import time

APPSINK = 'appsink drop=true max-buffers=1 sync=false'

ROTATIONS = {0: None, 90: 'ROTATE_90_CLOCKWISE', 180: 'ROTATE_180',
             270: 'ROTATE_90_COUNTERCLOCKWISE'}


def csi_pipeline(sensor_id=0, capture_width=1280, capture_height=720, framerate=30,
                 width=1280, height=720, flip_method=0, exposure_compensation=None):
    """Captures in the sensor's 1280x720 mode. If the picture looks too zoomed in
    compared with 1920x1080, pass capture_width=1920, capture_height=1080 (the image
    is then scaled down to width x height)."""
    src = f'nvarguscamerasrc sensor-id={sensor_id}'
    if exposure_compensation is not None:        # -2 .. 2, brightens when positive
        src += f' exposurecompensation={exposure_compensation}'
    return ' ! '.join([
        src,
        f'video/x-raw(memory:NVMM), width={capture_width}, height={capture_height}, '
        f'framerate={framerate}/1',
        f'nvvidconv flip-method={flip_method}',
        f'video/x-raw, width={width}, height={height}, format=(string)BGRx',
        'videoconvert',
        'video/x-raw, format=(string)BGR',
        APPSINK,
    ])


def usb_pipeline(device='/dev/video1', width=1280, height=720, framerate=30,
                 mjpg=False):
    """mjpg=True asks the camera for compressed MJPEG, which many webcams need to
    deliver high resolutions at 30 fps; raw is the default."""
    if mjpg:
        caps = [f'image/jpeg, width={width}, height={height}, framerate={framerate}/1',
                'jpegdec']
    else:
        caps = [f'video/x-raw, width={width}, height={height}, framerate={framerate}/1']
    return ' ! '.join([f'v4l2src device={device}'] + caps +
                      ['videoconvert', 'video/x-raw, format=(string)BGR', APPSINK])


class GstCamera:
    """A GStreamer capture with a background reader thread."""

    def __init__(self, pipeline, name='camera', rotate=0, capture_factory=None):
        import cv2
        self._cv2 = cv2
        if rotate not in ROTATIONS:
            raise ValueError(f'rotate must be one of {sorted(ROTATIONS)}')
        self._rotate = ROTATIONS[rotate]
        self.name = name
        if capture_factory is None:
            self._cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            self._cap = capture_factory(pipeline)
        if not self._cap.isOpened():
            raise RuntimeError(
                f'Unable to open {name} camera. For the CSI camera check that cv2 has '
                'GStreamer: python -c "import cv2; print(cv2.getBuildInformation())" '
                '| grep GStreamer ; for USB check the device with: v4l2-ctl --list-devices')
        self._lock = threading.Lock()
        self._frame = None
        self._count = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while not self._stop.is_set():
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            if self._rotate is not None:
                frame = self._cv2.rotate(frame, getattr(self._cv2, self._rotate))
            with self._lock:
                self._frame = frame
                self._count += 1

    @property
    def frames_received(self):
        return self._count

    def read(self):
        """Newest frame (a copy), or None if nothing has arrived yet."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    def warm_up(self, seconds=5.0):
        """Wait for auto-exposure / white balance to settle (the reader keeps running)."""
        time.sleep(seconds)

    def save(self, path, frame):
        return self._cv2.imwrite(path, frame)

    def release(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._cap.release()


def CsiCamera(rotate=0, **pipeline_kw):
    """The CSI (IMX219) camera. Pipeline options: see csi_pipeline()."""
    return GstCamera(csi_pipeline(**pipeline_kw), name='csi', rotate=rotate)


def UsbCamera(rotate=0, **pipeline_kw):
    """The USB camera. Pipeline options: see usb_pipeline()."""
    return GstCamera(usb_pipeline(**pipeline_kw), name='usb', rotate=rotate)


def open_cameras(names, warmup=5.0, csi_kw=None, usb_kw=None):
    """Open the named cameras ('csi', 'usb') and warm them up together.

    Returns {name: camera}. Cameras already opened are released if a later one fails.
    """
    makers = {'csi': lambda: CsiCamera(**(csi_kw or {})),
              'usb': lambda: UsbCamera(**(usb_kw or {}))}
    cams = {}
    try:
        for n in names:
            if n not in makers:
                raise ValueError(f'unknown camera {n!r} (choose from {sorted(makers)})')
            cams[n] = makers[n]()
        if cams and warmup:
            print(f'Warming up cameras for {warmup:.0f} s...')
            time.sleep(warmup)
        for n, c in cams.items():
            if c.frames_received == 0:
                raise RuntimeError(f'{n} camera opened but no frames arrived')
    except Exception:
        for c in cams.values():
            c.release()
        raise
    return cams
