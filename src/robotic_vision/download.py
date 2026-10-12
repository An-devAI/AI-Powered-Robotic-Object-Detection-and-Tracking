"""Download official weights explicitly, without importing the inference stack."""

import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

OFFICIAL_MODELS = tuple(f"yolo26{scale}.pt" for scale in "nslmx")
ASSETS_RELEASE = "v8.4.0"


def download_model(name: str = "yolo26n.pt", directory: Path = Path("models")) -> Path:
    if name not in OFFICIAL_MODELS:
        raise ValueError(f"Choose an official detection model from {OFFICIAL_MODELS}")
    directory = directory.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / name
    if target.exists():
        if target.stat().st_size < 100_000:
            raise ValueError(
                f"Existing weights appear incomplete: {target}; remove and download again"
            )
        return target
    url = f"https://github.com/ultralytics/assets/releases/download/{ASSETS_RELEASE}/{name}"
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            request = Request(url, headers={"User-Agent": "robotic-vision/0.1"})
            with urlopen(request, timeout=60) as response:
                shutil.copyfileobj(response, stream)
        if temporary.stat().st_size < 100_000:
            raise RuntimeError("Downloaded weights are incomplete; please retry")
        os.replace(temporary, target)
        return target
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
