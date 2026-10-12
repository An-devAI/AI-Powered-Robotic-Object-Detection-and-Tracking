"""Local video replay and webcam capture; no network camera handling in v1."""

import math
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Thread
from time import monotonic

import numpy as np

from robotic_vision.latest import LatestFrameBuffer


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray
    timestamp_s: float


def parse_source(value: str) -> int | Path:
    if value.isdecimal():
        return int(value)
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Video not found: {path}; use an integer for a USB webcam")
    return path


class CaptureSource:
    def __init__(self, source: int | Path):
        self.source = source
        self.live = isinstance(source, int)
        self._stop = Event()
        self._buffer: LatestFrameBuffer[CapturedFrame] = LatestFrameBuffer()
        self._thread: Thread | None = None
        self._capture = None
        self._error: str | None = None
        self.fps = 30.0

    @property
    def dropped(self) -> int:
        return self._buffer.dropped

    def __enter__(self):
        import cv2

        self._capture = cv2.VideoCapture(self.source if self.live else str(self.source))
        try:
            if not self._capture.isOpened():
                raise RuntimeError(
                    f"Cannot open {'camera' if self.live else 'video'}: {self.source}"
                )
            fps = self._capture.get(cv2.CAP_PROP_FPS)
            self.fps = fps if math.isfinite(fps) and fps > 0 else 30.0
        except BaseException:
            self._capture.release()
            raise
        if self.live:
            self._thread = Thread(target=self._capture_live, name="webcam-capture", daemon=True)
            try:
                self._thread.start()
            except BaseException:
                self._capture.release()
                raise
        return self

    def _capture_live(self) -> None:
        started = monotonic()
        try:
            while not self._stop.is_set():
                success, frame = self._capture.read()
                if not success:
                    if not self._stop.is_set():
                        self._error = "Camera disconnected or failed to capture a frame"
                    break
                if not self._buffer.put(CapturedFrame(frame, monotonic() - started)):
                    break
        except Exception as error:
            self._error = f"Camera capture failed: {error}"
        finally:
            # The capture thread owns the camera. Releasing it from the consumer
            # while read() is running can race inside the native video backend.
            try:
                self._capture.release()
            except Exception as error:
                self._error = self._error or f"Camera release failed: {error}"
            finally:
                self._buffer.close()

    def __iter__(self):
        if self._capture is None:
            raise RuntimeError("CaptureSource must be opened with a with statement")
        if self.live:
            while True:
                item = self._buffer.get(timeout=0.2)
                if item is not None:
                    yield item
                elif self._buffer.closed:
                    if self._error:
                        raise RuntimeError(self._error)
                    break
        else:
            index = 0
            while not self._stop.is_set():
                success, frame = self._capture.read()
                if not success:
                    break
                yield CapturedFrame(frame, index / self.fps)
                index += 1

    def __exit__(self, *args):
        self._stop.set()
        self._buffer.close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            if self._thread.is_alive():
                raise RuntimeError("Camera capture did not stop within 2 seconds; check the driver")
        elif self._capture is not None:
            self._capture.release()
