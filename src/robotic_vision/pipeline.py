"""One sequential pipeline per image stream; ROS is not imported here."""

import math
from dataclasses import replace
from time import perf_counter

import numpy as np

from robotic_vision.backend import TrackingBackend, UltralyticsBackend
from robotic_vision.config import PipelineConfig
from robotic_vision.types import FrameResult


class VisionPipeline:
    def __init__(self, config: PipelineConfig, backend: TrackingBackend | None = None):
        self.config = config
        self._backend = backend if backend is not None else UltralyticsBackend(config)
        self._frame_index = 0
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Reset when switching sources or rewinding playback; IDs may be reused."""
        self._backend.reset()
        self._frame_index = 0
        self._last_timestamp = None

    def process(self, frame: np.ndarray, timestamp_s: float) -> FrameResult:
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) <= 0
        ):
            raise ValueError("Expected a nonempty uint8 BGR image with shape (height, width, 3)")
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("timestamp_s must be finite and nonnegative")
        if self._last_timestamp is not None and timestamp_s < self._last_timestamp:
            raise ValueError("Timestamps went backwards; reset the pipeline for the new stream")
        started = perf_counter()
        height, width = frame.shape[:2]
        objects = []
        for obj in self._backend.track(frame):
            if self.config.classes and obj.class_id not in self.config.classes:
                continue
            if not all(math.isfinite(value) for value in (*obj.bbox_xyxy, obj.confidence)):
                continue
            x1, y1, x2, y2 = obj.bbox_xyxy
            bbox = (
                max(0.0, min(float(width), x1)),
                max(0.0, min(float(height), y1)),
                max(0.0, min(float(width), x2)),
                max(0.0, min(float(height), y2)),
            )
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            objects.append(replace(obj, bbox_xyxy=bbox))
        result = FrameResult(
            frame_index=self._frame_index,
            timestamp_s=float(timestamp_s),
            width=width,
            height=height,
            objects=tuple(objects),
            processing_ms=(perf_counter() - started) * 1000,
        )
        self._frame_index += 1
        self._last_timestamp = timestamp_s
        return result
