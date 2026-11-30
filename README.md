# AI-Powered Robotic Object Detection and Tracking

Phát hiện và theo dõi nhiều đối tượng trong video, webcam và luồng ảnh ROS 2 bằng YOLO26. Hiển thị tên lớp, độ tin cậy, bounding box, ID và quỹ đạo; lưu video có chú thích và dữ liệu JSONL để tích hợp vào hệ thống robot.

## Demo

![YOLO26 phát hiện và theo dõi người, xe buýt](assets/demo.gif)

[Tải video kết quả](assets/demo.mp4) · [Video đầu vào](assets/demo-input.mp4)

Demo dùng ảnh mẫu bus đi kèm Ultralytics, dịch chuyển nhẹ thành video 20 frame để minh họa detection, ID và quỹ đạo với BoT-SORT.

## Chức năng

- Phát hiện các lớp COCO bằng YOLO26, lọc theo lớp và ngưỡng confidence.
- Theo dõi nhiều đối tượng với BoT-SORT hoặc ByteTrack.
- Đọc video, webcam USB hoặc topic `sensor_msgs/Image` của ROS 2.
- Xem trực tiếp bbox, ID và quỹ đạo; xuất MP4 và JSONL.
- Publish detection và ảnh có chú thích qua ROS 2 Jazzy, gồm cả JPEG.
- Chạy trên CPU; hỗ trợ chọn GPU khi môi trường PyTorch có CUDA.

## Cài đặt

Yêu cầu Linux, Python 3.10–3.12 và Internet để cài thư viện, tải mô hình.
Chạy tại thư mục gốc dự án:

```bash
bash scripts/install_cpu.sh
source .venv/bin/activate
mkdir -p .cache/ultralytics .cache/matplotlib
export YOLO_CONFIG_DIR="$PWD/.cache/ultralytics"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
robotic-vision download-model
```

Script cài PyTorch CPU và các thư viện cần thiết trong `.venv`.

## Chạy thử

### Video demo

```bash
robotic-vision run --source assets/demo-input.mp4 \
  --image-size 320 \
  --output-video outputs/demo-annotated.mp4 \
  --output-jsonl outputs/demo-objects.jsonl
```

Thêm `--show` để mở cửa sổ xem trực tiếp. Kết quả được lưu trong `outputs/`.
Mỗi lần chạy cần chọn tên file đầu ra mới.

### Video của bạn

```bash
robotic-vision run --source /duong/dan/video.mp4 \
  --config config/default.yaml \
  --output-video outputs/video-annotated.mp4 \
  --output-jsonl outputs/video-objects.jsonl
```

### Webcam

```bash
robotic-vision run --source 0 --show
```

Theo dõi riêng người bằng ByteTrack:

```bash
robotic-vision run --source 0 --classes 0 \
  --tracker bytetrack.yaml --show
```

Bấm `Q` hoặc `Escape` để dừng cửa sổ xem, hoặc `Ctrl+C` trong terminal.

## Tham số thường dùng

| Tham số | Công dụng | Mặc định |
|---|---|---|
| `--source` | Đường dẫn video hoặc chỉ số webcam | Bắt buộc |
| `--model` | Đường dẫn trọng số detection `.pt` | `models/yolo26n.pt` |
| `--device` | `cpu`, `auto` hoặc `cuda:0` | `cpu` |
| `--tracker` | `botsort.yaml` hoặc `bytetrack.yaml` | `botsort.yaml` |
| `--classes` | ID lớp COCO, ví dụ `0 2` | Tất cả lớp |
| `--confidence` | Ngưỡng độ tin cậy | `0.1` |
| `--image-size` | Kích thước ảnh suy luận | `640` |
| `--show` | Hiển thị cửa sổ kết quả | Tắt |
| `--max-frames` | Giới hạn số frame xử lý | Toàn bộ nguồn |
| `--output-video` | File MP4 có chú thích | Tùy chọn |
| `--output-jsonl` | File dữ liệu từng frame | Tùy chọn |

Dùng `--config config/default.yaml` để đọc YAML; tham số CLI ghi đè giá trị trong YAML.
Đường dẫn mô hình trong YAML tính từ thư mục chứa file cấu hình.
Với GPU, cần cài bản PyTorch tương thích CUDA rồi chọn `--device cuda:0`.

```bash
robotic-vision run --help
```

## Dữ liệu đầu ra

Mỗi dòng JSONL chứa kết quả một frame:

```json
{"frame_index":0,"timestamp_s":0.0,"width":640,"height":480,"objects":[{"class_id":0,"label":"person","confidence":0.91,"bbox_xyxy":[10.0,20.0,100.0,200.0],"track_id":1}],"processing_ms":42.0}
```

`bbox_xyxy` là tọa độ pixel trên ảnh đầu vào. `track_id` là ID trong phiên theo dõi,
hoặc `null` khi chưa được cấp. Frame trống có `objects: []`.
Video được xử lý tuần tự; webcam và ROS giữ frame chờ mới nhất để giảm độ trễ.
ID có thể thay đổi sau khi đối tượng bị che khuất lâu hoặc rời khỏi ảnh.

## ROS 2 Jazzy

Build image Docker:

```bash
docker build -t robotic-vision:jazzy .
```

Khi camera hoặc robot đang publish ảnh vào `/camera/image_raw`, chạy node:

```bash
docker run --rm --network host \
  -e ROS_DOMAIN_ID=0 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy
```

Camera và node cần cùng ROS domain. Đổi topic đầu vào hoặc lọc lớp:

```bash
docker run --rm --network host \
  -e ROS_DOMAIN_ID=0 \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy ros2 launch robotic_vision_ros perception.launch.py \
  image_topic:=/robot/camera/image_raw classes:="0,2" tracker:=bytetrack.yaml
```

| Topic | Kiểu | Nội dung |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/Image` | Ảnh đầu vào |
| `/perception/objects` | `vision_msgs/Detection2DArray` | Bbox, class ID, confidence và ID tracking |
| `/perception/image_annotated` | `sensor_msgs/Image` | Ảnh có chú thích |
| `/perception/image_annotated/compressed` | `sensor_msgs/CompressedImage` | Ảnh JPEG |

Output giữ header ảnh nguồn. Cấu hình node nằm tại
`ros2_ws/src/robotic_vision_ros/config/perception.yaml`.

```bash
ros2 topic echo /perception/objects
```

## Kiểm thử

```bash
python scripts/verify_runtime.py --target cpu --model models/yolo26n.pt
```

Kiểm thử cả ROS trong container:

```bash
docker run --rm \
  --mount "type=bind,source=$PWD/models,target=/models,readonly" \
  robotic-vision:jazzy python scripts/verify_runtime.py \
  --target ros --model /models/yolo26n.pt
```

## Giấy phép

Mã nguồn: [MIT](LICENSE). Thư viện và trọng số mô hình giữ giấy phép riêng của nhà cung cấp.

## Demo Kaggle GPU

Notebook tối giản: [kaggle_demo.ipynb](notebooks/kaggle_demo.ipynb).
Hai phiên private so sánh BoT-SORT và ByteTrack trên MOT17-02 và MOT17-05,
chạy YOLO26n trên CPU và GPU, xuất video, JSONL, HOTA, IDF1, MOTA và lỗi đổi ID.

- [BoT-SORT](https://www.kaggle.com/code/truongan16/robotic-vision-botsort-demo)
- [ByteTrack](https://www.kaggle.com/code/truongan16/robotic-vision-bytetrack-demo)

Theo dõi và lấy kết quả bằng tài khoản Kaggle đã đăng nhập:

```bash
python scripts/kaggle_demo.py status
python scripts/kaggle_demo.py download
```

Kết quả tải về `outputs/kaggle/`. Dataset: [MOT17](https://motchallenge.net/data/MOT17/).
