# Kết quả kiểm tra — 2026-10-12

Môi trường: Linux Mint 22.3 (nền Ubuntu Noble), Python 3.12.3. Trong phiên
này không có ROS 2, OpenCV hoặc Ultralytics; không có trọng số mô hình.
NumPy 1.26.4, PyYAML 6.0.3, pytest và Ruff được cài từ cache cục bộ vào `.venv`.

## Đã kiểm chứng

| Kiểm tra | Kết quả |
|---|---|
| `python -m pytest -q -ra` | **65 passed, 7 skipped** |
| `ruff check src tests scripts ros2_ws/src` | Qua |
| `ruff format --check src tests scripts ros2_ws/src` | Qua; 32 file Python |
| `bash -n scripts/install_cpu.sh scripts/docker-entrypoint.sh` | Qua |
| Parse cú pháp Python, XML package và YAML | Qua |
| Build/cài editable core không cần tải dependency | Qua |
| Build wheel `robotic_vision-0.1.0-py3-none-any.whl` | Qua; có LICENSE/notices, không có mã tham khảo |
| Cài wheel vào venv mới, chạy CLI từ ngoài project | Qua |
| Kiểm thử trong bản source tách riêng, không chứa thư mục tham khảo | **65 passed, 7 skipped** |

Các test đã chạy bao gồm: validation/YAML lỗi, ghi đè cấu hình CLI, mapping
bbox/ID tùy chọn, giới hạn bbox, timestamp/reset, JSONL UTF-8, buffer giữ
frame mới nhất, báo lỗi nguồn ảnh/trọng số, cleanup khi lỗi và tải trọng số
atomic bằng HTTP fixture. Các test lifecycle webcam/video dùng capture
fixture; không đại diện cho kiểm thử camera vật lý hoặc decoder thật.

Đã thêm xử lý lỗi khởi tạo/giải phóng camera và Ctrl+C lúc khởi động.
Lệnh `python scripts/verify_runtime.py --target cpu` báo thiếu runtime và
trả exit code 2 trong môi trường này. Bộ kiểm chứng runtime sẽ không trả
thành công nếu có test bắt buộc bị bỏ qua.

## Chưa kiểm chứng

Bảy test được bỏ qua, không được tính là kết quả inference/ROS thành công:

- Hai test dùng BoT-SORT/ByteTrack thật: thiếu Ultralytics và dependency inference.
- Một test capture/annotation/MP4 dùng OpenCV thật: thiếu OpenCV.
- Một smoke test YOLO26 CPU + CLI/video: thiếu inference stack và trọng số.
- Hai test message/filter ROS: thiếu ROS 2 và cv_bridge.
- Một smoke test node ROS end-to-end: thiếu ROS 2, inference stack và trọng số.

`pip index versions ultralytics` và lệnh `robotic-vision download-model`
đã thử nhưng thất bại vì DNS/network trong phiên không truy cập được
PyPI/GitHub. Không tạo trọng số giả và không suy ra FPS từ các test fixture.

`docker build -t robotic-vision:jazzy .` đã thử nhưng thất bại với:

```text
permission denied while trying to connect to the docker API at unix:///var/run/docker.sock
```

Do đó Dockerfile, ROS package build và compatibility của toàn bộ inference
stack chưa được xác nhận bằng runtime trong phiên này. GPU cũng chưa được
kiểm thử; bản nghiệm thu hiện chỉ kiểm chứng core không có backend inference.

Để hoàn tất các kiểm tra runtime, dùng các lệnh cài CPU, tải mô hình và
smoke test trong [README](../README.md) ở môi trường có network và quyền Docker.

## Lịch sử Git trong workspace này

Trước khi cấp Full access, thư mục `.git` do môi trường cung cấp là rỗng
và chỉ đọc; `git status` báo không phải repository Git. Vì vậy các commit
ban đầu được lưu trong repository snapshot riêng.

Các thay đổi được lưu thành commit ngắn, chia theo subsystem. Lịch sử
18 commit ban đầu được xuất tại
`artifacts/robotic-vision-history.bundle`. Đây là lịch sử riêng của dự án
mới; không phải commit vào một repository gốc đang tồn tại.

Sau khi được cấp Full access ngày 2026-10-12, đã xác nhận `.git` vẫn rỗng,
khởi tạo repository tại workspace và nhập nguyên 18 commit từ bundle.
`git status` và `git log` hiện hoạt động trực tiếp tại thư mục gốc; các
commit tiếp theo được ghi vào repository này. Bundle giữ vai trò bản sao
của lịch sử ban đầu.

Từ thư mục gốc workspace, có thể lấy repository đầy đủ vào một đường dẫn mới:

```bash
git clone artifacts/robotic-vision-history.bundle /tmp/robotic-vision-checkout
git -C /tmp/robotic-vision-checkout log --oneline
```

Bundle không chứa thư mục tham khảo, `.venv`, cache, output hoặc trọng số.
Không push hoặc cấu hình remote trong phiên này.
