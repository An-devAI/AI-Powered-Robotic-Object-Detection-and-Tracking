import json
import logging

import numpy as np

from robotic_vision import cli
from robotic_vision.types import FrameResult


def test_missing_source_and_model_are_actionable(tmp_path, caplog):
    assert cli.main(["run", "--source", str(tmp_path / "missing.mp4")]) == 1
    assert "Video not found" in caplog.text
    source = tmp_path / "video.mp4"
    source.touch()
    assert cli.main(["run", "--source", str(source), "--model", str(tmp_path / "missing.pt")]) == 1
    assert "download-model" in caplog.text


def test_invalid_yaml_is_reported_without_traceback(tmp_path, caplog):
    config = tmp_path / "invalid.yaml"
    config.write_text("classes: [0\n")
    assert cli.main(["run", "--source", "0", "--config", str(config)]) == 1
    assert "Invalid YAML" in caplog.text


def test_ctrl_c_during_initialization_returns_interrupt_status(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger="robotic_vision")

    def interrupt(args):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run", interrupt)
    assert cli.main(["run", "--source", "0"]) == 130
    assert "Stopped by user" in caplog.text


def test_cli_limits_frames_and_closes_source_on_failure(monkeypatch, tmp_path):
    import robotic_vision.pipeline
    import robotic_vision.sources

    class Source:
        fps = 25
        dropped = 0
        closed = False

        def __init__(self, source):
            pass

        def __enter__(self):
            return self

        def __iter__(self):
            for index in range(5):
                yield robotic_vision.sources.CapturedFrame(np.zeros((10, 20, 3), np.uint8), index)

        def __exit__(self, *args):
            Source.closed = True

    class Pipeline:
        calls = 0
        fail = False

        def __init__(self, config):
            pass

        def process(self, image, timestamp):
            if self.fail:
                raise RuntimeError("inference failed")
            result = FrameResult(self.calls, timestamp, 20, 10, (), 1)
            Pipeline.calls += 1
            return result

    monkeypatch.setattr(robotic_vision.sources, "CaptureSource", Source)
    monkeypatch.setattr(robotic_vision.pipeline, "VisionPipeline", Pipeline)
    output = tmp_path / "results.jsonl"
    assert (
        cli.main(
            [
                "run",
                "--source",
                "0",
                "--output-jsonl",
                str(output),
                "--max-frames",
                "2",
            ]
        )
        == 0
    )
    assert Source.closed
    assert len([json.loads(line) for line in output.read_text().splitlines()]) == 2
    Source.closed = False
    Pipeline.fail = True
    assert cli.main(["run", "--source", "0"]) == 1
    assert Source.closed
