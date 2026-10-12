# Kết quả kiểm tra — 2026-10-12

Môi trường máy chủ: Linux Mint 22.3 (nền Ubuntu Noble), Python 3.12.3,
Intel Core i5-11400H (6 core, 12 thread). Sau khi cấp Full access, network,
Docker và Git hoạt động; đã cài bộ inference CPU trong `.venv`.

Runtime đã dùng: NumPy 1.26.4, PyYAML 6.0.3, torch 2.8.0+cpu,
torchvision 0.23.0+cpu, OpenCV 4.11.0.86, Ultralytics 8.4.63,
SciPy 1.17.1 và lap 0.5.13. Trọng số `yolo26n.pt` tải từ release chính thức
`ultralytics/assets` v8.4.0, SHA-256:

```text
9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef
```

## Đã kiểm chứng

| Kiểm tra | Kết quả |
|---|---|
| `python scripts/verify_runtime.py --target cpu --model models/yolo26n.pt` | **70 passed, 4 deselected**, không skip |
| `python -m pip check` | Không có dependency lỗi |
| `ruff check src tests scripts ros2_ws/src` | Qua |
| `ruff format --check src tests scripts ros2_ws/src` | Qua; 32 file Python |
| `bash -n scripts/install_cpu.sh scripts/docker-entrypoint.sh` | Qua |
| Parse cú pháp Python, XML package và YAML | Qua |
| Cài editable core cùng extra inference/dev | Qua |
| Build wheel `robotic_vision-0.1.0-py3-none-any.whl` | Qua; có LICENSE/notices, không có mã tham khảo |
| Cài wheel vào venv mới, chạy CLI từ ngoài project | Qua |
| Kiểm thử source release ngoài workspace, dùng wheel trong venv riêng và dependency CPU đã cài | **70 passed, 4 deselected**, không skip |
| `docker build -t robotic-vision:jazzy .` | Qua; colcon build gói ROS, **70 passed, 4 deselected** trong build |
| `verify_runtime.py --target ros --model /models/yolo26n.pt` trong image chính thức | **74 passed**, không skip/deselect |
| `pip check` và `ros2 pkg executables` trong image | Qua; `vision_node` dùng `/opt/vision-venv/bin/python` |
| Webcam thật, nguồn `0`, CPU, 3 frame | Qua; dừng và giải phóng camera sạch |
| Demo 20 frame, MP4 + JSONL + đọc lại video | Qua; 5 ID xuất hiện ở cả frame đầu và cuối |

Các test đã chạy bao gồm validation/YAML, ghi đè cấu hình CLI, bbox/ID,
timestamp/reset, JSONL, buffer frame mới nhất, cleanup và tải trọng số atomic.
Test tracker thật kiểm tra ID qua che khuất ngắn, hết buffer và reset cho
cả BoT-SORT/ByteTrack. Test YOLO thật chạy CLI cho cả hai tracker, kiểm tra
bộ lọc person, bbox, ID, JSONL và đọc lại MP4 bằng OpenCV.

Bốn test ROS được loại bởi `--target cpu`; không bị tính là test CPU đã đạt.
Bộ kiểm chứng runtime sẽ không trả thành công nếu có test bắt buộc bị skip.
Source release chứa đủ scripts, tests/conftest, cấu hình và gói ROS mới;
wheel chỉ chứa Python core cùng license/notices.

Image dùng ROS 2 Jazzy trên Ubuntu Noble, Docker 29.7.2. Bộ kiểm chứng
74 test chạy trên image chính thức, chỉ mount trọng số; không mount source
hoặc thư mục tham khảo. Test ROS xác nhận mapping message, class filter,
publish Image → Detection2DArray/ảnh raw/JPEG với header được giữ nguyên.
Test launch gọi executable đã cài, dùng YAML tùy chỉnh và service parameter
để xác nhận launch argument ghi đè đúng, các giá trị YAML còn lại được giữ.
Đã sửa logger CLI để log vẫn truyền tới root logger khi ROS launch thay
lớp logger mặc định. Log kiểm chứng được lưu tại `outputs/validation/`.

Demo dùng ảnh bus đóng gói cùng Ultralytics, dịch chuyển nhẹ qua 20 frame,
480 × 640, `image_size=320`, CPU, BoT-SORT. Output tại `outputs/demo/`:
`input.mp4`, `annotated.mp4`, `objects.jsonl`, `preview.png`.
Lần chạy ghi nhận 6.56 FPS và inference trung bình 145.4 ms/frame.
Webcam 3 frame ghi nhận 2.42 FPS, inference 168.4 ms/frame, thay thế 13
frame chờ. Đây là số đo ngắn có warm-up, lúc Docker đang build, không phải
cam kết hiệu năng cho mọi video hoặc robot.

## Phạm vi kiểm chứng

ROS được kiểm chứng bằng publisher/subscriber và launch thật trong cùng
container; chưa nối với robot hoặc camera ROS bên ngoài qua mạng DDS.
Không cài ROS vào hệ điều hành máy chủ.
GPU được hệ thống nhận diện (RTX 3050 Ti Laptop, driver 595.84), nhưng
inference CUDA chưa kiểm thử vì bộ cài và image hiện dùng PyTorch CPU.

## Lịch sử Git trong workspace này

Trước khi cấp Full access, thư mục `.git` do môi trường cung cấp là rỗng
và chỉ đọc; `git status` báo không phải repository Git. Vì vậy các commit
ban đầu được lưu trong repository snapshot riêng.

Các thay đổi được lưu thành commit ngắn, chia theo subsystem. Đây là lịch
sử riêng của dự án mới; không phải commit vào repository gốc đang tồn tại.

Sau khi được cấp Full access ngày 2026-10-12, đã xác nhận `.git` vẫn rỗng,
khởi tạo repository tại workspace và nhập nguyên 18 commit từ bundle.
`git status` và `git log` hiện hoạt động trực tiếp tại thư mục gốc; các
commit tiếp theo được ghi vào repository này. Bundle tại
`artifacts/robotic-vision-history.bundle` được cập nhật để chứa toàn bộ lịch
sử tới bản nghiệm thu hiện tại.

Từ thư mục gốc workspace, có thể lấy repository đầy đủ vào một đường dẫn mới:

```bash
git clone artifacts/robotic-vision-history.bundle /tmp/robotic-vision-checkout
git -C /tmp/robotic-vision-checkout log --oneline
```

Bundle không chứa thư mục tham khảo, `.venv`, cache, output hoặc trọng số.
Không push hoặc cấu hình remote trong phiên này.
