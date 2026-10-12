from types import SimpleNamespace

import numpy as np
import pytest

from robotic_vision.backend import UltralyticsBackend, objects_from_result, resolve_device
from robotic_vision.config import PipelineConfig


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class Boxes:
    xyxy = Tensor([[1, 2, 10, 20]])
    cls = Tensor([0])
    conf = Tensor([0.9])

    def __init__(self, ids):
        self.id = Tensor(ids) if ids is not None else None

    def __len__(self):
        return 1


@pytest.mark.parametrize("ids,expected", [([8], 8), (None, None)])
def test_public_result_mapping(ids, expected):
    (obj,) = objects_from_result(SimpleNamespace(boxes=Boxes(ids), names={0: "person"}))
    assert obj.track_id == expected
    assert obj.bbox_xyxy == (1, 2, 10, 20)
    assert obj.class_id == 0
    assert obj.label == "person"


def test_empty_result():
    assert objects_from_result(SimpleNamespace(boxes=None)) == ()


def test_device_resolution_and_explicit_gpu_failure():
    assert resolve_device("cpu", False, 0) == "cpu"
    assert resolve_device("auto", False, 0) == "cpu"
    assert resolve_device("auto", True, 1) == "0"
    assert resolve_device("cuda:1", True, 2) == "1"
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("cuda:0", False, 0)
    with pytest.raises(RuntimeError, match="unavailable"):
        resolve_device("2", True, 1)


def test_missing_model_does_not_attempt_library_import_or_download(tmp_path):
    with pytest.raises(FileNotFoundError, match="download-model"):
        UltralyticsBackend(PipelineConfig(model_path=tmp_path / "missing.pt"))
