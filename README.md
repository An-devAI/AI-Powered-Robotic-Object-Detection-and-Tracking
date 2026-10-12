# AI-Powered Robotic Object Detection and Tracking

Dự án phát hiện và theo dõi nhiều đối tượng với YOLO26, BoT-SORT/ByteTrack,
CLI Python và một gói ROS 2 Jazzy. Chạy video hoặc webcam trên CPU, xem ảnh
có bbox/ID/quỹ đạo, ghi MP4 và xuất JSONL; robot có thể nhận kết quả qua ROS.

Có tham khảo và chỉnh sửa phần chuyển đổi detection từ `yolo26_ros2-main`.
**Không import, build, chạy launch hay đọc tài nguyên từ thư mục tham khảo.**
Dự án mới có thể sử dụng riêng toàn bộ các thư mục được liệt kê bên dưới.
Thông báo bản quyền phần tái sử dụng nằm trong [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Cấu trúc

```text
src/robotic_vision/                 Lõi Python, CLI, nguồn ảnh và xuất kết quả
config/default.yaml               Cấu hình CLI
models/                           Trọng số tải riêng; không đưa vào Git/image Docker
ros2_ws/src/robotic_vision_ros/     Gói ROS 2, cấu hình và launch mới
scripts/                          Cài CPU và entrypoint Docker
tests/                            Unit, video, tracker và ROS smoke tests
Dockerfile                        ROS 2 Jazzy + Python inference trên CPU
docs/VALIDATION.md                 Kết quả kiểm tra trong môi trường phát triển
```

```mermaid
flowchart LR
    V[Video / webcam] --> CLI[CLI Python]
    I[Topic ảnh ROS] --> ROS[ROS adapter]
    CLI --> P[VisionPipeline: YOLO26 + tracker]
    ROS --> P
    P --> R[FrameResult: lớp, bbox, confidence, ID]
    R --> O[Preview / MP4 / JSONL]
    R --> M[Detection2DArray / ảnh ROS]
```

## Chạy trực tiếp trên Mint/Linux

Yêu cầu Python 3.10–3.12; máy hiện tại có Python 3.12. Cần Internet để
cài thư viện và tải trọng số lần đầu. Script chỉ tạo/cài trong `.venv` của
dự án, không cài ROS hoặc sửa driver GPU của hệ thống.

Chạy các lệnh tại thư mục gốc dự án:

```bash
bash scripts/install_cpu.sh
source .venv/bin/activate
mkdir -p .cache/ultralytics .cache/matplotlib
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
robotic-vision download-model
```

Script cài PyTorch/torchvision từ index CPU chính thức trước khi cài project.
Các dependency chính được cố định phiên bản trong `pyproject.toml`;
NumPy 1.26.4 được dùng để tương thích với thư viện ảnh ROS Jazzy.

Xử lý video và lưu kết quả:

```bash
robotic-vision run --source /duong/dan/video.mp4 \
  --config config/default.yaml \
  --output-video outputs/video_annotated.mp4 \
  --output-jsonl outputs/video_objects.jsonl
```

Webcam USB, chỉ theo dõi người (class COCO 0):

```bash
robotic-vision run --source 0 --classes 0 --show
```

Không truyền `--show` khi máy không có màn hình. Bấm `Q` hoặc `Escape` để
dừng bình thường (exit code 0), `Ctrl+C` để ngắt (exit code 130);
file đã ghi vẫn được đóng. Nếu webcam không mở được,
kiểm tra thiết bị `/dev/video*`
và quyền truy cập camera. Script cài đặt không thay đổi quyền thiết bị.

Ví dụ dùng ByteTrack, giới hạn 100 frame:

```bash
robotic-vision run --source /duong/dan/video.mp4 \
  --tracker bytetrack.yaml --image-size 320 --max-frames 100
```

`--device cpu` là mặc định. Với môi trường PyTorch có CUDA hoạt động,
có thể dùng `--device cuda:0` hoặc `--device auto`. `auto` chọn CPU nếu
CUDA không khả dụng; chỉ định GPU cụ thể mà không có GPU sẽ báo lỗi.
Bản cài qua `install_cpu.sh` và image Docker này dùng PyTorch CPU.

Xem toàn bộ tham số:

```bash
robotic-vision run --help
```

## Cấu hình và đầu ra

- Tham số CLI ghi đè giá trị trong YAML; bỏ qua tham số sẽ dùng YAML hoặc mặc định.
- `model_path` trong YAML được tính tương đối từ thư mục chứa YAML.
  Đường dẫn `--model` tính từ thư mục làm việc hiện tại.
- `classes: null` hoặc danh sách rỗng chọn tất cả các lớp của mô hình.
  CLI dùng ID số, ví dụ `--classes 0 2`.
- Mặc định: YOLO26n, CPU, `image_size=640`, `confidence=0.1`, `iou=0.7`,
  `tracker=botsort.yaml`. BoT-SORT dùng cấu hình đóng gói cùng Ultralytics
  đã cố định phiên bản: bù chuyển động camera, ReID tắt.
- Trọng số phải tồn tại trước khi chạy. Có thể dùng trọng số detection `.pt`
  riêng bằng `--model`; bản đầu không hỗ trợ segmentation/pose/OBB.
- Không ghi đè file đầu ra đã tồn tại. Chọn tên mới cho mỗi lần chạy.

Mỗi dòng JSONL là một frame đã xử lý:

```json
{"frame_index":0,"timestamp_s":0.0,"width":640,"height":480,"objects":[{"class_id":0,"label":"person","confidence":0.91,"bbox_xyxy":[10.0,20.0,100.0,200.0],"track_id":1}],"processing_ms":42.0}
```

BBox là `[x1,y1,x2,y2]` theo pixel của ảnh đầu vào, không phải ảnh resize
để suy luận. `track_id` là `null` khi tracker chưa cấp ID; frame không có
đối tượng vẫn có `objects: []`. Kết quả chỉ chứa đối tượng hiện có trong
đầu ra của tracker, không xuất vị trí dự đoán cho đối tượng đã mất.

Timestamp video là `frame_index / FPS`; nếu nguồn không cung cấp FPS hợp
lệ, dùng 30. Timestamp webcam là thời gian monotonic đã trôi qua từ lúc
bắt đầu capture. Timestamp ROS lấy từ header ảnh nguồn.

Video file được xử lý tuần tự, không bỏ frame. Webcam và ROS chỉ giữ một
frame chờ mới nhất để hạn chế trễ. MP4 dùng FPS nguồn hoặc `--output-fps`;
khi webcam bị bỏ frame, thời lượng MP4 có thể khác thời gian capture thực.
JSONL giữ timestamp của từng frame đã xử lý.

Mỗi lần chạy in số frame, throughput FPS, thời gian suy luận trung bình
và số frame webcam bị thay thế. Cần đo trên video/phần cứng thật; chưa có
cam kết mức FPS. Lần suy luận đầu có thể chậm hơn do warm-up.

## Tích hợp Python

```python
from pathlib import Path
from robotic_vision import PipelineConfig
from robotic_vision.pipeline import VisionPipeline

pipeline = VisionPipeline(PipelineConfig(model_path=Path("models/yolo26n.pt")))
# bgr_frame: numpy.ndarray uint8, shape (height, width, 3).
result = pipeline.process(bgr_frame, timestamp_s=0.0)
print(result.to_dict())
pipeline.reset()  # Trước khi đổi nguồn hoặc tua lại video.
```

Một pipeline xử lý tuần tự một nguồn ảnh. Dùng tiến trình/node riêng cho
mỗi camera. ID chỉ có ý nghĩa trong phiên theo dõi; có thể đổi sau khi
che khuất lâu, đối tượng rời ảnh hoặc reset. Mốc thời gian phải không giảm;
nếu tua lại nguồn, gọi `reset()` trước.

## ROS 2 qua Docker

Image dùng `ros:jazzy-ros-base-noble`, tức ROS 2 Jazzy trên Ubuntu 24.04.
Mint trên máy chủ vẫn giữ nguyên. Cần Docker daemon hoạt động và tài khoản
có quyền sử dụng Docker; kiểm tra bằng `docker info`. Nếu bị `permission denied`,
cần xử lý quyền Docker trên máy trước. Không cần liên hệ tác giả mã tham khảo.

Build image; quá trình build cũng chạy test không yêu cầu trọng số:

```bash
docker build -t robotic-vision:jazzy .
```

Nếu chưa tải trọng số trên máy chủ, có thể tải bằng container:

```bash
mkdir -p models
docker run --rm \
  --mount "type=bind,source=$PWD/models,target=/models" \
  robotic-vision:jazzy robotic-vision download-model --directory /models
```

Chạy node khi đã có camera/robot publish ảnh:

```bash
docker run --rm --network host \
  -e ROS_DOMAIN_ID=0 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy
```

Node không tự khởi động driver camera. Camera cần publish `sensor_msgs/Image`
vào `/camera/image_raw`; có thể đổi topic, bộ lọc lớp hoặc tracker:

```bash
docker run --rm --network host \
  -e ROS_DOMAIN_ID=0 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy ros2 launch robotic_vision_ros perception.launch.py \
  image_topic:=/robot/camera/image_raw classes:="0,2" tracker:=bytetrack.yaml
```

Robot/camera và node cần cùng ROS domain và mạng DDS phù hợp. Với nhiều
camera, chạy các container riêng và đặt topic đầu ra khác nhau bằng YAML.

| Topic mặc định | Kiểu | Nội dung |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | Ảnh đầu vào |
| `/perception/objects` | `vision_msgs/Detection2DArray` | Bbox, class ID, confidence, ID tracking |
| `/perception/image_annotated` | `sensor_msgs/Image` | Ảnh BGR có chú thích |
| `/perception/image_annotated/compressed` | `sensor_msgs/CompressedImage` | JPEG có chú thích |

`Detection2D.id` chứa ID dạng chuỗi hoặc chuỗi rỗng nếu chưa có ID.
`results[].hypothesis.class_id` là class ID dạng chuỗi số.
Mọi output giữ header ảnh nguồn. Ảnh input/output dùng best-effort, depth 1;
topic objects dùng reliable, depth 10. Khi không có đối tượng, node vẫn
publish array rỗng cho frame được xử lý. Khi không có ảnh, node không
publish kết quả cũ. Khi timestamp quay ngược hoặc `frame_id` đổi, tracker reset.

Cấu hình ROS nằm tại `ros2_ws/src/robotic_vision_ros/config/perception.yaml`.
`classes` của ROS là **chuỗi** ID phân cách bằng dấu phẩy, rỗng nghĩa là tất
cả các lớp. Các tham số chỉ đọc sau khi node khởi động; sửa YAML rồi restart.
Tắt `publish_annotated`/`publish_compressed` để giảm công việc vẽ/mã hóa ảnh.

Dùng file tham số riêng bằng mount và `params_file:=/config/perception.yaml`;
các launch argument được truyền rõ ràng sẽ ghi đè YAML, argument bỏ qua
sẽ giữ giá trị YAML. Ví dụ kiểm tra dữ liệu từ một terminal có ROS:

```bash
ros2 topic echo /perception/objects
```

## Kiểm thử

```bash
source .venv/bin/activate
python -m pytest -q -ra
ruff check src tests ros2_ws/src
ruff format --check src tests ros2_ws/src
```

Các test yêu cầu dependency chưa cài hoặc trọng số chưa có sẽ báo `SKIPPED`,
không được xem là đã kiểm chứng inference/ROS. Test tracker thật kiểm tra
ID, mất đối tượng ngắn hạn, hết buffer và reset mà không cần trọng số.

Smoke test CPU chạy mô hình thật trên sample đi kèm Ultralytics, tạo video,
chạy CLI, kiểm tra ID/bbox/JSONL và đọc lại MP4:

```bash
ROBOTIC_VISION_MODEL="$PWD/models/yolo26n.pt" python -m pytest -q -s -m smoke -ra
```

Smoke test ROS và CPU trong container, không cần camera vật lý:

```bash
docker run --rm \
  -e ROBOTIC_VISION_MODEL=/models/yolo26n.pt \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy python -m pytest -q -s -m smoke -ra
```

Test ROS tạo publisher ảnh và subscriber kết quả để kiểm tra node thật,
header, detection, ảnh raw và JPEG.

Kiểm chứng runtime đầy đủ, không chấp nhận test bắt buộc bị bỏ qua:

```bash
python scripts/verify_runtime.py --target cpu --model models/yolo26n.pt
```

Lệnh này kiểm tra thư viện/trọng số trước, sau đó chạy toàn bộ test CPU,
bao gồm tracker thật, video thật và YOLO26 thật. Thiếu dependency/trọng số
trả exit code 2; test thất bại hoặc bị bỏ qua trả mã khác 0.
Để kiểm chứng cả ROS trong image đã build:

```bash
docker run --rm \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy python scripts/verify_runtime.py \
  --target ros --model /models/yolo26n.pt
```

Nếu đã có Jazzy cài trực tiếp, tạo venv bằng Python của ROS với
`--system-site-packages`, cài core cùng extra inference, source ROS rồi
build **chỉ** gói mới. Dùng Python của venv để chạy colcon, bảo đảm executable
node dùng đúng môi trường chứa core:

```bash
source /opt/ros/jazzy/setup.bash
python /usr/bin/colcon --log-base ros2_ws/log build \
  --base-paths ros2_ws/src \
  --build-base ros2_ws/build --install-base ros2_ws/install
source ros2_ws/install/setup.bash
ros2 launch robotic_vision_ros perception.launch.py model_path:="$PWD/models/yolo26n.pt"
```

Không chạy `colcon build` quét toàn workspace gốc: thư mục tham khảo không
thuộc dự án mới và không cần được build.

## Giới hạn bản đầu và nguồn tài liệu

Bản đầu chưa huấn luyện mô hình, đọc RTSP, tính tọa độ 3D hoặc điều khiển
chuyển động robot. Dữ liệu là nhận thức 2D để hệ thống robot sử dụng tiếp.

Mã dự án dùng MIT; thư viện/trọng số bên ngoài giữ giấy phép riêng, xem
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- [YOLO26 và trọng số chính thức](https://docs.ultralytics.com/models/yolo26)
- [Tracking với BoT-SORT/ByteTrack](https://docs.ultralytics.com/modes/track)
- [ROS 2 Jazzy: cài đặt trên Ubuntu Noble](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html)
- [Định nghĩa Detection2D](https://github.com/ros-perception/vision_msgs/blob/ros2/vision_msgs/msg/Detection2D.msg)
