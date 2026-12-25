"""UVC cameras on Linux. Each has a thread that keeps the newest frame and the moment when it was taken."""

import os
import re
import threading
import time

import cv2

MAX_WAIT = 0.2  # seconds
WARM_UP = 10  # frames until the automatic exposure has settled


class Camera:
    """crop is the part of the picture's height to keep, see encode."""

    def __init__(self, name, device, size, rate=30, crop=1, exposure=None, gain=None, focus=None):
        self.name, self.rate, self.crop = name, rate, crop
        node = re.fullmatch(r"/dev/video(\d+)", os.path.realpath(device))
        if not node:
            raise RuntimeError(f"No camera at {device} ({name})")
        self.capture = cv2.VideoCapture(int(node[1]), cv2.CAP_V4L2)  # OpenCV cannot open the links by path
        settings = [
            (cv2.CAP_PROP_FOURCC, cv2.VideoWriter.fourcc(*"MJPG")),
            (cv2.CAP_PROP_FRAME_WIDTH, size[0]),
            (cv2.CAP_PROP_FRAME_HEIGHT, size[1]),
            (cv2.CAP_PROP_FPS, rate),
        ]
        if exposure is not None:
            settings += [(cv2.CAP_PROP_AUTO_EXPOSURE, 1), (cv2.CAP_PROP_EXPOSURE, exposure)]  # 1 is manual
        if gain is not None:
            settings.append((cv2.CAP_PROP_GAIN, gain))
        if focus is not None:
            settings += [(cv2.CAP_PROP_AUTOFOCUS, 0), (cv2.CAP_PROP_FOCUS, focus)]
        for key, value in settings:
            self.capture.set(key, value)
        for key, value in settings:
            if abs(self.capture.get(key) - value) > 0.01:
                self.capture.release()
                raise RuntimeError(f"Camera {name} does not take setting {key} = {value}")
        self.newest = None, 0.0
        self.running, self.thread = True, threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 5
        while self.newest[0] is None:
            if time.monotonic() > deadline:
                self.close()
                raise RuntimeError(f"Camera {name} sends no pictures")
            time.sleep(0.01)

    def _run(self):
        frames = 0
        while self.running:
            ok, frame = self.capture.read()
            now, taken = time.monotonic(), self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            frames += ok
            if not ok:
                time.sleep(0.01)
            elif frames > WARM_UP:  # Linux stamps frames with the clock of time.monotonic
                self.newest = frame, taken if 0 <= now - taken < MAX_WAIT else now

    def at(self, moment):
        """The frame taken nearest to a moment that has just passed. Waits for it if it is still on its way."""
        while True:
            frame, taken = self.newest
            if taken > moment - 0.5 / self.rate:
                return frame
            if time.monotonic() > moment + MAX_WAIT:
                raise RuntimeError(f"Camera {self.name} has stalled")
            time.sleep(0.002)

    def picture(self, moment):
        return encode(self.at(moment), self.crop)

    def close(self):
        self.running = False
        self.thread.join(2)
        self.capture.release()


def encode(frame, crop=1):
    """A JPEG with 640 x 480 pixels, from the center of the frame."""
    height, width = frame.shape[:2]
    h = round(crop * min(height, width * 3 / 4))
    w = round(h * 4 / 3)
    x, y = (width - w) // 2, (height - h) // 2
    small = cv2.resize(frame[y : y + h, x : x + w], (640, 480), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 90])[1].tobytes()
