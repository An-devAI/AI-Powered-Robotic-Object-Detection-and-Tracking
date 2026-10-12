import numpy as np
import pytest

from robotic_vision.annotation import FrameRenderer
from robotic_vision.config import PipelineConfig
from robotic_vision.outputs import VideoWriter
from robotic_vision.pipeline import VisionPipeline
from robotic_vision.sources import CaptureSource
from robotic_vision.types import VisionObject


def test_real_opencv_video_capture_annotation_and_recording(tmp_path):
    cv2 = pytest.importorskip("cv2", reason="OpenCV is needed for the real video roundtrip")

    class Backend:
        def track(self, frame):
            return (VisionObject(0, "person", 0.9, (15, 15, 55, 55), 9),)

        def reset(self):
            pass

    input_path = tmp_path / "input.mp4"
    output_path = tmp_path / "output.mp4"
    recorder = VideoWriter(input_path, 20)
    for _ in range(4):
        recorder.write(np.zeros((96, 128, 3), np.uint8))
    recorder.close()
    pipeline = VisionPipeline(PipelineConfig(), Backend())
    renderer = FrameRenderer()
    writer = VideoWriter(output_path, 20)
    try:
        with CaptureSource(input_path) as source:
            for captured in source:
                original = captured.image.copy()
                result = pipeline.process(captured.image, captured.timestamp_s)
                annotated = renderer.render(captured.image, result)
                assert np.array_equal(captured.image, original)
                assert np.count_nonzero(annotated) > 0
                writer.write(annotated)
    finally:
        writer.close()
    reader = cv2.VideoCapture(str(output_path))
    try:
        assert reader.isOpened()
        assert int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) == 4
        success, image = reader.read()
        assert success
        assert image.shape == (96, 128, 3)
    finally:
        reader.release()
