import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

spec = importlib.util.spec_from_file_location(
    "verify_runtime", Path(__file__).resolve().parents[1] / "scripts/verify_runtime.py"
)
runtime = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runtime)


def test_skipped_runtime_test_cannot_pass_acceptance(capsys):
    plugin = runtime.NoSkippedTests()
    plugin.pytest_runtest_logreport(SimpleNamespace(skipped=True, nodeid="required_smoke"))
    session = SimpleNamespace(exitstatus=0)
    plugin.pytest_sessionfinish(session, 0)
    assert session.exitstatus == 1
    assert "required_smoke" in capsys.readouterr().err


@pytest.mark.parametrize("status", [1, 2, 5])
def test_verifier_preserves_existing_failure_status(status, capsys):
    plugin = runtime.NoSkippedTests()
    plugin.pytest_collectreport(SimpleNamespace(skipped=True, nodeid="missing_module"))
    session = SimpleNamespace(exitstatus=status)
    plugin.pytest_sessionfinish(session, status)
    assert session.exitstatus == status
    assert "missing_module" in capsys.readouterr().err


def test_missing_weights_are_reported_before_running_tests(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(runtime, "missing_modules", lambda modules: [])
    assert runtime.main(["--model", str(tmp_path / "missing.pt")]) == 2
    assert "download-model" in capsys.readouterr().err


def test_dependency_import_failures_are_reported(monkeypatch):
    def broken_import(name):
        raise OSError("native library missing")

    monkeypatch.setattr(runtime.importlib, "import_module", broken_import)
    assert runtime.missing_modules(["cv2"]) == ["cv2: native library missing"]
