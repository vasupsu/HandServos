"""Saves camera pictures on a background thread so that JPEG encoding never stalls the
20 Hz control loop (saving two 1280x720 pictures inline takes a good part of a 50 ms tick)."""
import os
import queue
import threading


class FrameSaver:
    def __init__(self, max_queue=64):
        self._q = queue.Queue(maxsize=max_queue)
        self.errors = []
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def submit(self, save, path, frame, size=None):
        """save(path, frame) is the camera's own save function; size=(W, H) shrinks first."""
        self._q.put((save, path, frame, size))       # blocks only if 64 pictures are waiting

    def _work(self):
        while True:
            save, path, frame, size = self._q.get()
            try:
                if size:
                    import cv2
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                if save(path, frame) is False:
                    self.errors.append(path)
            except Exception as e:                   # keep saving the rest
                self.errors.append(f'{path}: {e}')
            finally:
                self._q.task_done()

    def flush(self):
        """Wait until everything submitted is on disk; returns the paths that failed so far."""
        self._q.join()
        return list(self.errors)
