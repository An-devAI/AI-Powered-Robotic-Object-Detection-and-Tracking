#!/usr/bin/env python3
"""Run runtime acceptance tests and fail if any required test is skipped."""

import argparse
import importlib
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class NoSkippedTests:
    def __init__(self):
        self.skipped = []

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_collectreport(self, report):
        if report.skipped:
            self.skipped.append(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if self.skipped:
            print(
                "\nRuntime verification incomplete: required tests were skipped:", file=sys.stderr
            )
            for test in self.skipped:
                print(f"  - {test}", file=sys.stderr)
            if exitstatus == 0:
                session.exitstatus = 1


def missing_modules(names):
    errors = []
    for name in names:
        try:
            importlib.import_module(name)
        except Exception as error:
            errors.append(f"{name}: {error}")
    return errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=["cpu", "ros"], default="cpu")
    parser.add_argument("--model", type=Path, default=PROJECT_ROOT / "models/yolo26n.pt")
    args = parser.parse_args(argv)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".cache/ultralytics"))
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".cache/matplotlib"))
    errors = []
    for variable in ("YOLO_CONFIG_DIR", "MPLCONFIGDIR"):
        try:
            Path(os.environ[variable]).expanduser().mkdir(parents=True, exist_ok=True)
        except OSError as error:
            errors.append(f"{variable}: {error}")
    modules = ["numpy", "cv2", "torch", "torchvision", "ultralytics", "scipy", "lap", "pytest"]
    if args.target == "ros":
        modules.extend(["rclpy", "cv_bridge", "vision_msgs.msg", "robotic_vision_ros.node"])
    errors.extend(missing_modules(modules))
    model = args.model.expanduser().resolve()
    if not model.is_file():
        errors.append(f"Weights not found: {model}; run robotic-vision download-model")
    if errors:
        print("Runtime is not ready:", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 2
    os.environ["ROBOTIC_VISION_MODEL"] = str(model)
    import pytest

    test_args = [str(PROJECT_ROOT / "tests"), "-q", "-s", "-ra"]
    if args.target == "cpu":
        test_args.extend(["-m", "not ros"])
    return int(pytest.main(test_args, plugins=[NoSkippedTests()]))


if __name__ == "__main__":
    raise SystemExit(main())
