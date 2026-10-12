import json
from threading import current_thread
from types import SimpleNamespace

import numpy as np
import pytest

from robotic_vision.outputs import JsonlWriter, VideoWriter
from robotic_vision.sources import CaptureSource, parse_source
from robotic_vision.types import FrameResult, VisionObject


def test_jsonl_roundtrip_and_no_overwrite(tmp_path):
    path = tmp_path / "nested/results.jsonl"
    result = FrameResult(0, 0.1, 20, 10, (VisionObject(0, "người", 0.9, (1, 2, 5, 6)),), 4.5)
    writer = JsonlWriter(path)
    writer.write(result)
    writer.close()
    data = json.loads(path.read_text())
    assert data["objects"][0]["label"] == "người"
    assert data["objects"][0]["track_id"] is None
    with pytest.raises(FileExistsError):
        JsonlWriter(path)


@pytest.mark.parametrize("name,fps", [("out.avi", 30), ("out.mp4", 0), ("out.mp4", float("nan"))])
def test_invalid_recording_parameters(tmp_path, name, fps):
    with pytest.raises(ValueError):
        VideoWriter(tmp_path / name, fps)


def test_source_validation(tmp_path):
    assert parse_source("0") == 0
    video = tmp_path / "in.mp4"
    video.touch()
    assert parse_source(str(video)) == video
    with pytest.raises(FileNotFoundError):
        parse_source("rtsp://unsupported")


class FakeCapture:
    def __init__(self, frames, opened=True):
        self.frames = iter(frames)
        self.opened = opened
        self.released = False
        self.release_count = 0
        self.release_thread = None

    def isOpened(self):
        return self.opened

    def get(self, prop):
        return 25

    def read(self):
        frame = next(self.frames, None)
        return (frame is not None), frame

    def release(self):
        self.released = True
        self.release_count += 1
        self.release_thread = current_thread().name


def install_capture(monkeypatch, capture):
    monkeypatch.setitem(
        __import__("sys").modules,
        "cv2",
        SimpleNamespace(
            VideoCapture=lambda source: capture,
            CAP_PROP_FPS=5,
        ),
    )


def test_file_replay_timestamps_and_release_on_error(monkeypatch, tmp_path):
    capture = FakeCapture([np.zeros((10, 20, 3), np.uint8)] * 3)
    install_capture(monkeypatch, capture)
    with pytest.raises(RuntimeError, match="consumer"):
        with CaptureSource(tmp_path / "input.mp4") as source:
            frames = list(source)
            assert [item.timestamp_s for item in frames] == [0, 0.04, 0.08]
            assert source.dropped == 0
            raise RuntimeError("consumer failed")
    assert capture.released


def test_failed_camera_is_released(monkeypatch):
    capture = FakeCapture([], opened=False)
    install_capture(monkeypatch, capture)
    with pytest.raises(RuntimeError, match="Cannot open camera"):
        with CaptureSource(0):
            pass
    assert capture.released


def test_capture_setup_error_releases_device(monkeypatch):
    class BrokenCapture(FakeCapture):
        def get(self, prop):
            raise RuntimeError("Cannot read camera properties")

    capture = BrokenCapture([])
    install_capture(monkeypatch, capture)
    with pytest.raises(RuntimeError, match="properties"):
        with CaptureSource(0):
            pass
    assert capture.release_count == 1


def test_release_failure_always_closes_live_buffer(monkeypatch):
    class BrokenRelease(FakeCapture):
        def release(self):
            raise RuntimeError("Driver release failed")

    capture = BrokenRelease([])
    install_capture(monkeypatch, capture)
    with CaptureSource(0) as source:
        source._thread.join(timeout=1)
        assert source._buffer.closed
        with pytest.raises(RuntimeError, match="disconnected"):
            next(iter(source))


def test_live_capture_delivers_latest_and_reports_disconnect(monkeypatch):
    images = [np.full((10, 20, 3), value, np.uint8) for value in (1, 2, 3)]
    capture = FakeCapture(images)
    install_capture(monkeypatch, capture)
    with CaptureSource(0) as source:
        source._thread.join(timeout=1)
        iterator = iter(source)
        assert np.array_equal(next(iterator).image, images[-1])
        assert source.dropped == 2
        with pytest.raises(RuntimeError, match="disconnected"):
            next(iterator)
    assert capture.released
    assert capture.release_count == 1
    assert capture.release_thread == "webcam-capture"


def test_video_encoder_failure_is_released(monkeypatch, tmp_path):
    capture = FakeCapture([], opened=False)
    monkeypatch.setitem(
        __import__("sys").modules,
        "cv2",
        SimpleNamespace(
            VideoWriter=lambda *args: capture,
            VideoWriter_fourcc=lambda *args: 0,
        ),
    )
    writer = VideoWriter(tmp_path / "out.mp4", 30)
    with pytest.raises(RuntimeError, match="Cannot encode"):
        writer.write(np.zeros((10, 20, 3), np.uint8))
    assert capture.released
