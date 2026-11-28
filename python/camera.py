"""CSI camera on the Jetson through GStreamer (same pipeline as JetsonHacks'
simple_camera.py). Needs JetPack's OpenCV (see README: venv with
--system-site-packages, no pip opencv)."""


def gstreamer_pipeline(sensor_id=0, capture_width=1280, capture_height=720,
                       display_width=640, display_height=360, framerate=30,
                       flip_method=0):
    return (
        f'nvarguscamerasrc sensor-id={sensor_id} ! '
        f'video/x-raw(memory:NVMM), width=(int){capture_width}, '
        f'height=(int){capture_height}, framerate=(fraction){framerate}/1 ! '
        f'nvvidconv flip-method={flip_method} ! '
        f'video/x-raw, width=(int){display_width}, height=(int){display_height}, '
        f'format=(string)BGRx ! videoconvert ! video/x-raw, format=(string)BGR ! appsink'
    )


class CsiCamera:
    def __init__(self, **pipeline_kw):
        import cv2
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(gstreamer_pipeline(**pipeline_kw),
                                     cv2.CAP_GSTREAMER)
        if not self._cap.isOpened():
            raise RuntimeError(
                'Unable to open CSI camera (is cv2 built with GStreamer? '
                'run: python -c "import cv2; print(cv2.getBuildInformation())" | grep GStreamer)')

    def read(self):
        ok, frame = self._cap.read()
        return frame if ok else None

    def save(self, path, frame):
        return self._cv2.imwrite(path, frame)

    def release(self):
        self._cap.release()
