"""Explicit output files; never silently overwrite existing recordings."""

import json
import math
from pathlib import Path

import numpy as np

from robotic_vision.types import FrameResult


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = path.open("x", encoding="utf-8")

    def write(self, result: FrameResult) -> None:
        self._stream.write(json.dumps(result.to_dict(), ensure_ascii=False, allow_nan=False) + "\n")
        self._stream.flush()

    def close(self) -> None:
        self._stream.close()


class VideoWriter:
    def __init__(self, path: Path, fps: float):
        if path.suffix.lower() != ".mp4":
            raise ValueError("Annotated video must use a .mp4 filename")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Output FPS must be finite and positive")
        if path.exists():
            raise FileExistsError(f"Output already exists: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.fps = fps
        self._writer = None
        self._shape = None

    def write(self, image: np.ndarray) -> None:
        import cv2

        height, width = image.shape[:2]
        if self._writer is None:
            self._shape = (width, height)
            self._writer = cv2.VideoWriter(
                str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, self._shape
            )
            if not self._writer.isOpened():
                self.close()
                raise RuntimeError(f"Cannot encode MP4 video: {self.path}")
        if self._shape != (width, height):
            raise ValueError("Image dimensions changed while recording video")
        self._writer.write(image)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None
