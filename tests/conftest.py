import os
from pathlib import Path

import pytest

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).parent.parent / ".cache/ultralytics"))
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).parent.parent / ".cache/matplotlib"))


@pytest.fixture
def model_path():
    value = os.environ.get("ROBOTIC_VISION_MODEL")
    if not value or not Path(value).is_file():
        pytest.skip("Set ROBOTIC_VISION_MODEL to local YOLO26 detection weights for smoke tests")
    return Path(value).resolve()
