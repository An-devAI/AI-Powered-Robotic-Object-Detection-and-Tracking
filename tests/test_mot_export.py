import importlib.util
from pathlib import Path

from robotic_vision.types import FrameResult, VisionObject

spec = importlib.util.spec_from_file_location(
    "benchmark_mot", Path(__file__).parents[1] / "scripts/benchmark_mot.py"
)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_mot_export_uses_one_based_frames_and_xywh():
    result = FrameResult(0, 0, 100, 100, (), 0)
    obj = VisionObject(0, "person", 0.9, (10, 20, 40, 70), 3)
    values = benchmark.mot_row(result, obj).strip().split(",")
    assert [float(x) for x in values[:7]] == [1, 3, 10, 20, 30, 50, 0.9]
    assert benchmark.mot_row(result, VisionObject(0, "person", 0.9, (0, 0, 1, 1))) is None
