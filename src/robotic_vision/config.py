"""Configuration shared by the CLI and ROS adapter."""

import math
import re
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    model_path: Path = Path("models/yolo26n.pt")
    device: str = "cpu"
    tracker: str = "botsort.yaml"
    image_size: int = 640
    confidence: float = 0.1
    iou: float = 0.7
    classes: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model_path, (str, Path)):
            raise ValueError("model_path must be a local filesystem path")
        object.__setattr__(self, "model_path", Path(self.model_path).expanduser())
        if not isinstance(self.device, str) or not re.fullmatch(
            r"cpu|auto|(?:cuda:)?[0-9]+", self.device
        ):
            raise ValueError("device must be cpu, auto, cuda:N or a GPU index N")
        if self.tracker not in {"botsort.yaml", "bytetrack.yaml"}:
            raise ValueError("tracker must be botsort.yaml or bytetrack.yaml")
        if type(self.image_size) is not int or self.image_size <= 0:
            raise ValueError("image_size must be a positive integer")
        for name in ("confidence", "iou"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number between 0 and 1")
            if not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be > 0 and <= 1")
        if self.classes is not None:
            if not isinstance(self.classes, (list, tuple)) or any(
                type(value) is not int or value < 0 for value in self.classes
            ):
                raise ValueError("classes must be a list of nonnegative integer class IDs")
            object.__setattr__(self, "classes", tuple(dict.fromkeys(self.classes)) or None)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        import yaml

        path = Path(path).expanduser().resolve()
        try:
            with path.open(encoding="utf-8") as stream:
                data = yaml.safe_load(stream)
        except yaml.YAMLError as error:
            raise ValueError(f"Invalid YAML in {path}: {error}") from error
        if not isinstance(data, dict):
            raise ValueError("Pipeline YAML must contain a mapping")
        if any(not isinstance(key, str) for key in data):
            raise ValueError("Pipeline setting names must be strings")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown pipeline settings: {sorted(unknown)}")
        model_value = data.get("model_path", cls().model_path)
        if not isinstance(model_value, (str, Path)):
            raise ValueError("model_path must be a local filesystem path")
        model = Path(model_value).expanduser()
        data["model_path"] = model if model.is_absolute() else path.parent / model
        return cls(**data)
