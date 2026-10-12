FROM ros:jazzy-ros-base-noble

SHELL ["/bin/bash", "-o", "pipefail", "-c"]
ENV DEBIAN_FRONTEND=noninteractive \
    VIRTUAL_ENV=/opt/vision-venv \
    PATH=/opt/vision-venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3-venv python3-pip python3-colcon-common-extensions \
      ros-jazzy-cv-bridge ros-jazzy-vision-msgs \
      libgl1 libglib2.0-0 libxcb-cursor0 \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv --system-site-packages /opt/vision-venv \
    && python -m pip install --no-cache-dir \
      torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src ./src
COPY config ./config
COPY ros2_ws/src ./ros2_ws/src
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install ".[inference,dev]" \
    && source /opt/ros/jazzy/setup.bash \
    && python /usr/bin/colcon --log-base ros2_ws/log build \
         --base-paths ros2_ws/src \
         --build-base ros2_ws/build --install-base ros2_ws/install

COPY tests ./tests
COPY scripts ./scripts
RUN mkdir -p "$YOLO_CONFIG_DIR" "$MPLCONFIGDIR" \
    && source /opt/ros/jazzy/setup.bash \
    && source ros2_ws/install/setup.bash \
    && python -m pytest -q -m "not smoke" \
    && chmod +x scripts/docker-entrypoint.sh

ENTRYPOINT ["/app/scripts/docker-entrypoint.sh"]
CMD ["ros2", "launch", "robotic_vision_ros", "perception.launch.py"]
