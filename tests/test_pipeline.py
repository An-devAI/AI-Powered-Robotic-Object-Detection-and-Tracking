import json

import numpy as np
import pytest

from robotic_vision.config import PipelineConfig
from robotic_vision.pipeline import VisionPipeline
from robotic_vision.types import VisionObject


class ControlledBackend:
    def __init__(self, objects=()):
        self.objects = objects
        self.reset_count = 0

    def track(self, frame):
        return self.objects

    def reset(self):
        self.reset_count += 1


def test_empty_frame_result_and_serialization():
    pipeline = VisionPipeline(PipelineConfig(), ControlledBackend())
    result = pipeline.process(np.zeros((40, 60, 3), np.uint8), 0.25)
    assert result.objects == ()
    assert (result.width, result.height, result.frame_index) == (60, 40, 0)
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["timestamp_s"] == 0.25
    assert pipeline.process(np.zeros((40, 60, 3), np.uint8), 0.5).frame_index == 1


def test_filter_clip_and_preserve_optional_ids():
    backend = ControlledBackend(
        (
            VisionObject(0, "person", 0.9, (-2, -4, 65, 44), 17),
            VisionObject(0, "person", 0.8, (3, 4, 12, 20)),
            VisionObject(2, "car", 0.9, (3, 4, 12, 20), 23),
            VisionObject(0, "person", 0.9, (80, 4, 90, 20), 24),
            VisionObject(0, "person", 0.9, (float("nan"), 4, 10, 20), 25),
        )
    )
    pipeline = VisionPipeline(PipelineConfig(classes=[0]), backend)
    result = pipeline.process(np.zeros((40, 60, 3), np.uint8), 0)
    assert len(result.objects) == 2
    assert result.objects[0].bbox_xyxy == (0, 0, 60, 40)
    assert [obj.track_id for obj in result.objects] == [17, None]
    assert result.to_dict()["objects"][1]["track_id"] is None


def test_rewind_requires_reset_and_resets_frame_count():
    backend = ControlledBackend()
    pipeline = VisionPipeline(PipelineConfig(), backend)
    frame = np.zeros((10, 10, 3), np.uint8)
    pipeline.process(frame, 2)
    with pytest.raises(ValueError, match="backwards"):
        pipeline.process(frame, 1)
    pipeline.reset()
    assert backend.reset_count == 1
    assert pipeline.process(frame, 0).frame_index == 0


@pytest.mark.parametrize(
    "frame",
    [
        np.zeros((10, 10), np.uint8),
        np.zeros((10, 10, 3), np.float32),
        np.zeros((0, 10, 3), np.uint8),
        None,
    ],
)
def test_invalid_images(frame):
    with pytest.raises(ValueError, match="BGR"):
        VisionPipeline(PipelineConfig(), ControlledBackend()).process(frame, 0)


@pytest.mark.parametrize("timestamp", [-1, float("nan"), float("inf")])
def test_invalid_timestamp(timestamp):
    with pytest.raises(ValueError, match="timestamp_s"):
        VisionPipeline(PipelineConfig(), ControlledBackend()).process(
            np.zeros((10, 10, 3), np.uint8), timestamp
        )
