"""Shared results; all bounding boxes use original-image pixel coordinates."""

from dataclasses import dataclass


@dataclass(frozen=True)
class VisionObject:
    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[float, float, float, float]
    track_id: int | None = None

    def to_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": self.confidence,
            "bbox_xyxy": list(self.bbox_xyxy),
            "track_id": self.track_id,
        }


@dataclass(frozen=True)
class FrameResult:
    frame_index: int
    timestamp_s: float
    width: int
    height: int
    objects: tuple[VisionObject, ...]
    processing_ms: float

    def to_dict(self) -> dict:
        return {
            "frame_index": self.frame_index,
            "timestamp_s": self.timestamp_s,
            "width": self.width,
            "height": self.height,
            "objects": [obj.to_dict() for obj in self.objects],
            "processing_ms": self.processing_ms,
        }
