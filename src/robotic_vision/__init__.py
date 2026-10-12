"""ROS-independent object detection and tracking interfaces."""

from robotic_vision.config import PipelineConfig
from robotic_vision.types import FrameResult, VisionObject

__all__ = ["FrameResult", "PipelineConfig", "VisionObject"]
__version__ = "0.1.0"
