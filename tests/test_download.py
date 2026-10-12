import io
from pathlib import Path
from urllib.error import URLError

import pytest

from robotic_vision import download


def test_download_is_explicit_and_atomic(monkeypatch, tmp_path):
    seen = []

    def open_url(request, timeout):
        seen.append(request.full_url)
        return io.BytesIO(b"weights" * 20_000)

    monkeypatch.setattr(download, "urlopen", open_url)
    target = download.download_model(directory=tmp_path)
    assert target.name == "yolo26n.pt"
    assert "github.com/ultralytics/assets/releases/download/v8.4.0/" in seen[0]
    assert not list(tmp_path.glob("*.part"))
    assert download.download_model(directory=tmp_path) == target
    assert len(seen) == 1


def test_failed_download_cleans_partial_file(monkeypatch, tmp_path):
    def fail(*args, **kwargs):
        raise URLError("offline")

    monkeypatch.setattr(download, "urlopen", fail)
    with pytest.raises(URLError):
        download.download_model(directory=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_rejects_unofficial_name_and_incomplete_weights(tmp_path):
    with pytest.raises(ValueError):
        download.download_model("../other.pt", tmp_path)
    (tmp_path / "yolo26n.pt").write_bytes(b"partial")
    with pytest.raises(ValueError, match="incomplete"):
        download.download_model(directory=Path(tmp_path))
