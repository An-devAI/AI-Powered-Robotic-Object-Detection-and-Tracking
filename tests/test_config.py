from pathlib import Path

import pytest

from robotic_vision.cli import config_from_args, parser
from robotic_vision.config import PipelineConfig


@pytest.mark.parametrize(
    "setting,value",
    [
        ("confidence", 0),
        ("confidence", float("nan")),
        ("confidence", True),
        ("iou", 1.1),
        ("image_size", 0),
        ("image_size", True),
        ("classes", [-1]),
        ("classes", [True]),
        ("classes", "0,2"),
        ("device", "cuda"),
        ("tracker", "unknown.yaml"),
        ("model_path", None),
    ],
)
def test_rejects_invalid_settings(setting, value):
    with pytest.raises(ValueError):
        PipelineConfig(**{setting: value})


def test_classes_normalized():
    assert PipelineConfig(classes=[2, 0, 2]).classes == (2, 0)
    assert PipelineConfig(classes=[]).classes is None


def test_yaml_paths_and_cli_override(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("model_path: models/custom.pt\nclasses: [0]\nconfidence: 0.2\n")
    loaded = PipelineConfig.from_yaml(config)
    assert loaded.model_path == tmp_path / "models/custom.pt"
    args = parser().parse_args(
        [
            "run",
            "--source",
            "0",
            "--config",
            str(config),
            "--confidence",
            "0.4",
            "--classes",
            "2",
            "--model",
            "other.pt",
        ]
    )
    overridden = config_from_args(args)
    assert overridden.confidence == 0.4
    assert overridden.classes == (2,)
    assert overridden.model_path == Path("other.pt")


@pytest.mark.parametrize(
    "content",
    [
        "unknown: 1\n",
        "- not-a-mapping\n",
        "null\n",
        "model_path: null\n",
        "model_path: 123\n",
        "classes: [0\n",
        "1: foo\nunknown: bar\n",
    ],
)
def test_yaml_mistakes_are_errors(tmp_path, content):
    config = tmp_path / "config.yaml"
    config.write_text(content)
    with pytest.raises(ValueError):
        PipelineConfig.from_yaml(config)
