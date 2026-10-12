"""Convert independent results to standard ROS messages.

Detection geometry and hypothesis mapping adapted from yolo26_ros2 by
mikelikesrobots (2026), MIT. See THIRD_PARTY_NOTICES.md in the project root.
"""

from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from robotic_vision.types import FrameResult


def detection_array(result: FrameResult, header) -> Detection2DArray:
    message = Detection2DArray()
    message.header = header
    for obj in result.objects:
        detection = Detection2D()
        detection.header = header
        detection.id = str(obj.track_id) if obj.track_id is not None else ""
        x1, y1, x2, y2 = obj.bbox_xyxy
        detection.bbox.center.position.x = (x1 + x2) / 2.0
        detection.bbox.center.position.y = (y1 + y2) / 2.0
        detection.bbox.center.theta = 0.0
        detection.bbox.size_x = x2 - x1
        detection.bbox.size_y = y2 - y1
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = str(obj.class_id)
        hypothesis.hypothesis.score = obj.confidence
        detection.results.append(hypothesis)
        message.detections.append(detection)
    return message
