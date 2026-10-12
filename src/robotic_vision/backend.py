"""The only module that integrates the external Ultralytics library."""

from pathlib import Path
from typing import Protocol

import numpy as np

from robotic_vision.config import PipelineConfig
from robotic_vision.types import VisionObject


class TrackingBackend(Protocol):
    def track(self, frame: np.ndarray) -> tuple[VisionObject, ...]: ...

    def reset(self) -> None: ...


def resolve_device(device: str, cuda_available: bool, cuda_count: int) -> str:
    if device == "auto":
        return "0" if cuda_available and cuda_count > 0 else "cpu"
    if device == "cpu":
        return device
    index = int(device.removeprefix("cuda:"))
    if not cuda_available or index >= cuda_count:
        raise RuntimeError(f"CUDA device {index} is unavailable; use --device cpu")
    return str(index)


def objects_from_result(result) -> tuple[VisionObject, ...]:
    """Translate the public Ultralytics result API, including absent IDs."""
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return ()
    coordinates = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy()
    ids = boxes.id.cpu().numpy() if boxes.id is not None else [None] * len(boxes)
    return tuple(
        VisionObject(
            class_id=int(class_id),
            label=str(result.names[int(class_id)]),
            confidence=float(score),
            bbox_xyxy=tuple(float(value) for value in bbox),
            track_id=int(track_id) if track_id is not None else None,
        )
        for bbox, score, class_id, track_id in zip(coordinates, scores, classes, ids)
    )


class UltralyticsBackend:
    def __init__(self, config: PipelineConfig):
        model_path = config.model_path.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}. Run robotic-vision download-model "
                "or set --model to existing local weights."
            )
        import torch
        from ultralytics import YOLO

        self.config = config
        self._model_path: Path = model_path
        self._model_factory = YOLO
        self.device = resolve_device(
            config.device, torch.cuda.is_available(), torch.cuda.device_count()
        )
        self.reset()

    def reset(self) -> None:
        # A fresh instance avoids depending on private tracker/predictor internals.
        self._model = self._model_factory(str(self._model_path))
        if self._model.task != "detect":
            raise ValueError("Version 1 requires an object-detection model")
        if self.config.classes and any(
            class_id not in self._model.names for class_id in self.config.classes
        ):
            raise ValueError("A requested class ID does not exist in this model")

    def track(self, frame: np.ndarray) -> tuple[VisionObject, ...]:
        results = self._model.track(
            source=frame,
            persist=True,
            tracker=self.config.tracker,
            device=self.device,
            imgsz=self.config.image_size,
            conf=self.config.confidence,
            iou=self.config.iou,
            classes=list(self.config.classes) if self.config.classes else None,
            verbose=False,
        )
        return objects_from_result(results[0])
