from uuid import uuid4

import numpy as np
import pytest

from robotic_vision.types import FrameResult, VisionObject


@pytest.mark.ros
def test_actual_ros_message_mapping_preserves_headers_and_optional_ids():
    pytest.importorskip("vision_msgs.msg", reason="ROS 2 message packages are unavailable")
    from std_msgs.msg import Header

    from robotic_vision_ros.messages import detection_array

    header = Header()
    header.frame_id = "camera"
    header.stamp.sec = 12
    header.stamp.nanosec = 345
    result = FrameResult(
        0,
        12.000000345,
        100,
        80,
        (
            VisionObject(0, "person", 0.9, (10, 20, 30, 60), 7),
            VisionObject(2, "car", 0.8, (40, 30, 80, 50)),
        ),
        2.5,
    )
    output = detection_array(result, header)
    assert output.header == header
    assert [obj.id for obj in output.detections] == ["7", ""]
    first = output.detections[0]
    assert first.header == header
    assert (first.bbox.center.position.x, first.bbox.center.position.y) == (20, 40)
    assert (first.bbox.size_x, first.bbox.size_y) == (20, 40)
    assert first.results[0].hypothesis.class_id == "0"
    assert first.results[0].hypothesis.score == 0.9


@pytest.mark.ros
def test_ros_class_filter():
    pytest.importorskip("rclpy")
    pytest.importorskip("cv_bridge")
    from robotic_vision_ros.node import parse_classes

    assert parse_classes("") is None
    assert parse_classes("0, 2") == (0, 2)
    with pytest.raises(ValueError):
        parse_classes("-1")
    with pytest.raises(ValueError):
        parse_classes("person")


@pytest.mark.ros
@pytest.mark.smoke
def test_live_ros_image_to_objects_and_annotated_images(model_path):
    pytest.importorskip("rclpy")
    cv2 = pytest.importorskip("cv2")
    pytest.importorskip("cv_bridge")
    pytest.importorskip("ultralytics")
    from time import monotonic

    from cv_bridge import CvBridge
    from rclpy.context import Context
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image
    from ultralytics.utils import ASSETS
    from vision_msgs.msg import Detection2DArray

    from robotic_vision_ros.node import VisionNode

    context = Context()
    context.init()
    executor = SingleThreadedExecutor(context=context)
    prefix = f"/test_{uuid4().hex}"
    probe = Node("vision_probe", context=context)
    vision = None
    try:
        vision = VisionNode(
            context=context,
            parameter_overrides=[
                Parameter("model_path", value=str(model_path)),
                Parameter("image_size", value=320),
                Parameter("image_topic", value=prefix + "/image"),
                Parameter("objects_topic", value=prefix + "/objects"),
                Parameter("annotated_image_topic", value=prefix + "/annotated"),
            ],
        )
        outputs, images, compressed = [], [], []
        probe.create_subscription(Detection2DArray, prefix + "/objects", outputs.append, 10)
        probe.create_subscription(
            Image, prefix + "/annotated", images.append, qos_profile_sensor_data
        )
        probe.create_subscription(
            CompressedImage,
            prefix + "/annotated/compressed",
            compressed.append,
            qos_profile_sensor_data,
        )
        publisher = probe.create_publisher(Image, prefix + "/image", qos_profile_sensor_data)
        frame = cv2.imread(str(ASSETS / "bus.jpg"))
        assert frame is not None
        bridge = CvBridge()
        message = bridge.cv2_to_imgmsg(frame, encoding="bgr8")
        message.header.frame_id = "test_camera"
        message.header.stamp.sec = 123
        message.header.stamp.nanosec = 456
        executor.add_node(probe)
        executor.add_node(vision)
        timer = probe.create_timer(0.5, lambda: publisher.publish(message))
        deadline = monotonic() + 60
        while monotonic() < deadline and not (outputs and images and compressed):
            executor.spin_once(timeout_sec=0.1)
        probe.destroy_timer(timer)
        assert outputs and images and compressed
        assert outputs[0].header == message.header
        assert outputs[0].detections
        assert images[0].header == message.header
        assert compressed[0].header == message.header
        decoded = cv2.imdecode(np.frombuffer(compressed[0].data, np.uint8), cv2.IMREAD_COLOR)
        assert decoded is not None and decoded.shape == frame.shape
    finally:
        if vision is not None:
            vision.destroy_node()
        probe.destroy_node()
        executor.shutdown()
        context.shutdown()
