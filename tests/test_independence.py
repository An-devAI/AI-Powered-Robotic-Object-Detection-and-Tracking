import ast
import importlib.util
from pathlib import Path


def test_production_code_never_imports_reference_package():
    root = Path(__file__).resolve().parents[1]
    source_roots = [root / "src", root / "ros2_ws/src"]
    for source_root in source_roots:
        for source in source_root.rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    assert all(not alias.name.startswith("yolo26_ros2") for alias in node.names)
                elif isinstance(node, ast.ImportFrom):
                    assert not (node.module or "").startswith("yolo26_ros2")
            assert not source.is_symlink()
            assert "sys.path" not in source.read_text(encoding="utf-8")


def test_installed_core_has_no_ros_import_dependency():
    assert importlib.util.find_spec("robotic_vision") is not None
    root = Path(__file__).resolve().parents[1] / "src/robotic_vision"
    for source in root.glob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            assert all(
                module.split(".")[0]
                not in {
                    "rclpy",
                    "cv_bridge",
                    "sensor_msgs",
                    "vision_msgs",
                }
                for module in modules
            )
