import json
import subprocess
import sys

import numpy as np
import pytest


@pytest.mark.smoke
@pytest.mark.inference
@pytest.mark.parametrize("tracker,classes", [("botsort.yaml", None), ("bytetrack.yaml", [0])])
def test_real_yolo_cli_on_cpu_and_video_readback(model_path, tmp_path, tracker, classes):
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("ultralytics")
    from ultralytics.utils import ASSETS

    from robotic_vision.outputs import VideoWriter

    image = cv2.imread(str(ASSETS / "bus.jpg"))
    assert image is not None, "The pinned Ultralytics wheel must contain its bus.jpg sample"
    image = cv2.resize(image, (480, 640))
    source = tmp_path / "sample.mp4"
    writer = VideoWriter(source, 10)
    try:
        for offset in (0, 2, 4):
            shifted = cv2.warpAffine(image, np.float32([[1, 0, offset], [0, 1, 0]]), (480, 640))
            writer.write(shifted)
    finally:
        writer.close()
    output = tmp_path / "annotated.mp4"
    jsonl = tmp_path / "results.jsonl"
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "robotic_vision",
            "run",
            "--source",
            str(source),
            "--model",
            str(model_path),
            "--device",
            "cpu",
            "--image-size",
            "320",
            "--tracker",
            tracker,
            "--output-video",
            str(output),
            "--output-jsonl",
            str(jsonl),
            *(["--classes", *(str(value) for value in classes)] if classes else []),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert process.returncode == 0, process.stderr
    assert "FPS" in process.stderr
    print(process.stderr)
    results = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert len(results) == 3
    assert [result["frame_index"] for result in results] == [0, 1, 2]
    first_ids = {obj["track_id"] for obj in results[0]["objects"] if obj["track_id"] is not None}
    last_ids = {obj["track_id"] for obj in results[-1]["objects"] if obj["track_id"] is not None}
    assert first_ids & last_ids
    for result in results:
        assert (result["width"], result["height"]) == (480, 640)
        if classes:
            assert all(obj["class_id"] in classes for obj in result["objects"])
        for obj in result["objects"]:
            x1, y1, x2, y2 = obj["bbox_xyxy"]
            assert 0 <= x1 < x2 <= 480
            assert 0 <= y1 < y2 <= 640
    reader = cv2.VideoCapture(str(output))
    try:
        assert reader.isOpened()
        assert int(reader.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
        success, decoded = reader.read()
        assert success and decoded.shape == (640, 480, 3)
    finally:
        reader.release()
