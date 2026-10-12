"""One sequential inference worker, with a single replaceable pending image."""

from threading import Event, Thread

import cv2
import rclpy
from cv_bridge import CvBridge, CvBridgeError
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.executors import ExternalShutdownException
from rclpy.logging import get_logger
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CompressedImage, Image
from vision_msgs.msg import Detection2DArray

from robotic_vision.annotation import FrameRenderer
from robotic_vision.config import PipelineConfig
from robotic_vision.latest import LatestFrameBuffer
from robotic_vision.pipeline import VisionPipeline
from robotic_vision_ros.messages import detection_array


def parse_classes(value: str) -> tuple[int, ...] | None:
    if not value.strip():
        return None
    try:
        classes = tuple(int(part.strip()) for part in value.split(","))
    except ValueError as error:
        raise ValueError("classes must be comma-separated class IDs, e.g. '0,2'") from error
    if any(class_id < 0 for class_id in classes):
        raise ValueError("Class IDs must be nonnegative")
    return classes


class VisionNode(Node):
    def __init__(self, **kwargs):
        super().__init__("robotic_vision", **kwargs)
        self._stop = Event()
        self._buffer: LatestFrameBuffer[Image] = LatestFrameBuffer()
        self._worker: Thread | None = None
        self._error: Exception | None = None
        try:
            self._configure()
        except BaseException:
            self._stop.set()
            self._buffer.close()
            super().destroy_node()
            raise

    def _configure(self) -> None:
        defaults = {
            "model_path": "models/yolo26n.pt",
            "device": "cpu",
            "tracker": "botsort.yaml",
            "image_size": 640,
            "confidence": 0.1,
            "iou": 0.7,
            "classes": "",
            "image_topic": "/camera/image_raw",
            "objects_topic": "/perception/objects",
            "annotated_image_topic": "/perception/image_annotated",
            "publish_annotated": True,
            "publish_compressed": True,
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value, ParameterDescriptor(read_only=True))
        values = {name: self.get_parameter(name).value for name in defaults}
        config = PipelineConfig(
            model_path=values["model_path"],
            device=values["device"],
            tracker=values["tracker"],
            image_size=values["image_size"],
            confidence=values["confidence"],
            iou=values["iou"],
            classes=parse_classes(values["classes"]),
        )
        self._pipeline = VisionPipeline(config)
        self._renderer = FrameRenderer()
        self._bridge = CvBridge()
        self._publish_annotated = values["publish_annotated"]
        self._publish_compressed = values["publish_compressed"]
        sensor_qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._subscription = self.create_subscription(
            Image, values["image_topic"], self._buffer.put, sensor_qos
        )
        self._objects_pub = self.create_publisher(Detection2DArray, values["objects_topic"], 10)
        self._annotated_pub = self.create_publisher(
            Image, values["annotated_image_topic"], sensor_qos
        )
        self._compressed_pub = self.create_publisher(
            CompressedImage, values["annotated_image_topic"] + "/compressed", sensor_qos
        )
        self._health_timer = self.create_timer(0.2, self._check_worker)
        self._worker = Thread(target=self._process_images, name="vision-inference", daemon=True)
        self._worker.start()
        self.get_logger().info(
            f"Ready: {values['image_topic']} -> {values['objects_topic']}; "
            f"tracker={config.tracker}, device={config.device}"
        )

    def _check_worker(self) -> None:
        if self._error is not None:
            raise RuntimeError(f"Inference worker failed: {self._error}") from self._error

    def _process_images(self) -> None:
        last_timestamp: float | None = None
        last_frame_id: str | None = None
        try:
            while not self._stop.is_set():
                message = self._buffer.get(timeout=0.2)
                if message is None:
                    continue
                try:
                    frame = self._bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
                except CvBridgeError as error:
                    self.get_logger().warning(f"Skipping invalid image: {error}")
                    continue
                timestamp = message.header.stamp.sec + message.header.stamp.nanosec / 1e9
                if last_timestamp is not None and (
                    timestamp < last_timestamp or message.header.frame_id != last_frame_id
                ):
                    self._pipeline.reset()
                    self._renderer.reset()
                    self.get_logger().info("Tracking reset after source change or timestamp rewind")
                result = self._pipeline.process(frame, timestamp)
                if self._stop.is_set():
                    break
                self._objects_pub.publish(detection_array(result, message.header))
                if self._publish_annotated or self._publish_compressed:
                    annotated = self._renderer.render(frame, result)
                    if self._publish_annotated:
                        raw = self._bridge.cv2_to_imgmsg(annotated, encoding="bgr8")
                        raw.header = message.header
                        self._annotated_pub.publish(raw)
                    if self._publish_compressed:
                        success, encoded = cv2.imencode(".jpg", annotated)
                        if not success:
                            raise RuntimeError("JPEG encoding failed")
                        compressed = CompressedImage()
                        compressed.header = message.header
                        compressed.format = "jpeg"
                        compressed.data = encoded.tobytes()
                        self._compressed_pub.publish(compressed)
                last_timestamp = timestamp
                last_frame_id = message.header.frame_id
        except Exception as error:
            self._error = error
            self._stop.set()
            self._buffer.close()

    def destroy_node(self):
        self._stop.set()
        self._buffer.close()
        if self._worker is not None:
            # Finish an in-flight inference before destroying any ROS publishers.
            self._worker.join()
        return super().destroy_node()


def main(args=None) -> int:
    rclpy.init(args=args)
    node = None
    code = 0
    try:
        node = VisionNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except Exception as error:
        get_logger("robotic_vision").error(str(error))
        code = 1
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return code
